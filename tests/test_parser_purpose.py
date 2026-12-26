"""요청 목적(purpose) 해석과 병합 (3차). 규칙 파서·LLM 스키마·validate_merge. API 호출 없음, 합성 카탈로그만."""

import json

import pytest

from agent_fakes import RAINY_JSON
from hamo.agent.parser import PARSE_SCHEMA, ParseCheckError, _validate_json, check_parsed, rule_parse
from hamo.agent.settings import load_agent_settings
from hamo.agent.state import FIELD_STAGE, SessionState, Stage, validate_merge
from hamo.recommend.data import FixtureDataSource
from hamo.schemas import ParsedRequest

S = load_agent_settings()
CAT = FixtureDataSource().catalog()


@pytest.mark.parametrize("text,purpose", [
    ("새로운 노래 30분", "discovery"),
    ("처음 듣는 곡으로 채워줘", "discovery"),
    ("안 들어본 음악 발견하고 싶어", "discovery"),
    ("something new please", "discovery"),
    ("예전에 자주 듣던 노래 다시 듣고 싶어", "replay"),
    ("익숙한 곡으로 40분", "replay"),
    ("좋아했던 노래 틀어줘", "replay"),
    ("비 오는 퇴근길 30분", None),
    ("러닝 1시간 30분, 새 곡 70%, Neon Sprint 빼고", None),     # 새 곡 비율은 novelty 이지 목적 아님
    ("new 50% 로 30분", None),
    ("아무거나", None),
    ("아까 플레이리스트 다시 보여줘", None),
])
def test_rule_parse_detects_purpose(text, purpose):
    p = rule_parse(text, None, S)
    assert p.purpose == purpose
    assert ("purpose" in p.explicitly_set_fields) == (purpose is not None)
    assert p.seed_artist_names == []


@pytest.mark.parametrize("text,seeds", [
    ("Rain Static 위주로 30분", ["Rain Static"]),
    ("비 오는 퇴근길에 Paper Harbor 중심으로", ["Paper Harbor"]),
    ("Neon Sprint 같은 노래 틀어줘", ["Neon Sprint"]),
    ("Gray Avenue 말고 Lumen Choir 위주로", ["Lumen Choir"]),
])
def test_rule_parse_artist_focus_seeds(text, seeds):
    p = rule_parse(text, None, S)
    assert p.purpose == "artist_focus" and p.seed_artist_names == seeds
    assert {"purpose", "seed_artist_names"} <= set(p.explicitly_set_fields)


def test_mood_words_before_focus_cue_are_not_artist_names():
    assert rule_parse("잔잔한 노래 위주로", None, S).purpose is None
    assert rule_parse("신나는 곡 위주", None, S).purpose is None


def test_existing_fields_unchanged_by_purpose_detection():
    p = rule_parse("비 오는 퇴근길 30분", None, S)
    assert set(p.explicitly_set_fields) == {"context", "duration_min", "mood"}


def test_llm_schema_has_purpose_and_old_json_still_validates():
    assert {"purpose", "seed_artist_names"} <= set(PARSE_SCHEMA["required"])
    assert PARSE_SCHEMA["properties"]["purpose"]["anyOf"][0]["enum"] == ["everyday", "discovery", "replay", "artist_focus",
                                                                           "genre_focus"]
    assert "genre_names" in PARSE_SCHEMA["required"]
    old = _validate_json(json.dumps(RAINY_JSON))                     # 목적 필드가 없는 기존 형식
    assert old.purpose is None and old.seed_artist_names == []
    new = _validate_json(json.dumps(dict(RAINY_JSON, purpose="artist_focus", seed_artist_names=["Rain Static"])))
    assert new.purpose == "artist_focus"


def test_check_parsed_bounds_for_seeds():
    with pytest.raises(ParseCheckError):
        check_parsed(ParsedRequest(intent="recommend", purpose="discovery", seed_artist_names=["X"]))
    with pytest.raises(ParseCheckError):
        check_parsed(ParsedRequest(intent="recommend", purpose="artist_focus", seed_artist_names=[" "]))
    with pytest.raises(ParseCheckError):
        check_parsed(ParsedRequest(intent="recommend", purpose="artist_focus", seed_artist_names=["a"] * 11))
    check_parsed(ParsedRequest(intent="recommend", purpose="artist_focus", seed_artist_names=["Rain Static"]))


def _state():
    return SessionState("u", "2025-01-01", None, "fx", "cfg")


def test_merge_purpose_priority_and_rerun_stage():
    st = _state()
    m0 = validate_merge(ParsedRequest(intent="recommend"), st, CAT, 30, 0.3)
    assert m0.spec.purpose == "everyday" and m0.spec.seed_artist_keys == []
    first = validate_merge(ParsedRequest(intent="recommend", purpose="discovery"), st, CAT, 30, 0.3)
    st.spec, st.request_version, st.cache = first.spec, 1, {"ranked": object()}
    keep = validate_merge(ParsedRequest(intent="modify_playlist", duration_min=60), st, CAT, 30, 0.3)
    assert keep.spec.purpose == "discovery" and keep.rerun_from == Stage.PLAYLIST   # 이전 목적 유지
    change = validate_merge(ParsedRequest(intent="modify_playlist", purpose="replay"), st, CAT, 30, 0.3)
    assert change.changed_fields == ["purpose"] and change.rerun_from == Stage.CANDIDATES
    assert FIELD_STAGE["purpose"] == Stage.CANDIDATES == FIELD_STAGE["seed_artist_keys"]


def test_merge_resolves_seed_names_and_reports_unresolved():
    m = validate_merge(ParsedRequest(intent="recommend", purpose="artist_focus",
                                     seed_artist_names=["rain  STATIC", "없는 가수"]), _state(), CAT, 30, 0.3)
    assert m.spec.purpose == "artist_focus" and m.spec.seed_artist_keys == ["fx:a01"]
    assert m.unresolved_seeds == ["없는 가수"] and m.unresolved_exclusions == []


def test_merge_artist_focus_without_resolved_seed_falls_back_to_everyday():
    m = validate_merge(ParsedRequest(intent="recommend", purpose="artist_focus", seed_artist_names=["없는 가수"]),
                       _state(), CAT, 30, 0.3)
    assert m.spec.purpose == "everyday" and m.spec.seed_artist_keys == []
    assert m.unresolved_seeds == ["없는 가수"]
    assert any(f.startswith("purpose") for f in m.spec.defaulted_fields)


def test_merge_exclusion_beats_seed_and_seed_kept_on_modify():
    st = _state()
    m = validate_merge(ParsedRequest(intent="recommend", purpose="artist_focus",
                                     seed_artist_names=["Rain Static", "Gray Avenue"],
                                     exclude_artist_names=["Gray Avenue"]), st, CAT, 30, 0.3)
    assert m.spec.seed_artist_keys == ["fx:a01"]
    st.spec, st.request_version, st.cache = m.spec, 1, {"ranked": object()}
    m2 = validate_merge(ParsedRequest(intent="modify_playlist", duration_min=45), st, CAT, 30, 0.3)
    assert m2.spec.purpose == "artist_focus" and m2.spec.seed_artist_keys == ["fx:a01"]
    m3 = validate_merge(ParsedRequest(intent="modify_playlist", purpose="artist_focus",
                                      seed_artist_names=["Paper Harbor"]), st, CAT, 30, 0.3)
    assert m3.changed_fields == ["seed_artist_keys"] and m3.rerun_from == Stage.CANDIDATES


def test_summary_for_llm_includes_purpose_without_ids():
    st = _state()
    st.spec = validate_merge(ParsedRequest(intent="recommend", purpose="artist_focus", seed_artist_names=["Rain Static"]),
                             st, CAT, 30, 0.3).spec
    sp = st.summary_for_llm()["spec"]
    assert sp["purpose"] == "artist_focus" and sp["seed_artist_count"] == 1
    assert "fx:a01" not in json.dumps(sp)


def test_relative_duration_follow_up_chip():
    """후속 칩 '10분 더 길게' 는 10분짜리가 아니라 이전 길이 + 10분 (3.5차에서 발견한 기존 오류)."""
    from hamo.agent.parser import rule_parse
    from hamo.agent.settings import load_agent_settings
    s = load_agent_settings()
    prev = {"spec": {"duration_min": 30.0, "mood": {}, "context": None, "novelty": 0.3}}
    assert rule_parse("10분 더 길게", prev, s).duration_min == 40
    assert rule_parse("5분 줄여줘", prev, s).duration_min == 25
    assert rule_parse("10분 더 길게", prev, s).intent == "modify_playlist"
    assert rule_parse("20분 추천해줘", prev, s).duration_min == 20          # 절대 길이는 그대로
    assert rule_parse("10분 더 길게", None, s).duration_min == 10           # 이전 요청이 없으면 비교 대상 없음
