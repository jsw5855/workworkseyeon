"""멀티턴 조건 유지·상대 표현·곡 지시·피드백·상태 안전성 (4차 감사 작업 A). SYNTH: 합성 fixture, LLM 없음 (규칙 파서)."""

import json

import pytest
from agent_fakes import RAINY_JSON, make_agent, read_trace
from hamo.agent.parser import PARSE_SCHEMA, ParseCheckError, _validate_json, check_parsed, rule_parse
from hamo.agent.settings import load_agent_settings
from hamo.recommend.data import DataUnavailableError
from hamo.schemas import ParsedRequest

S = load_agent_settings()
PREV = {"spec": {"duration_min": 30.0, "mood": {"valence": None, "energy": 0.25, "acousticness": 0.8}, "context": None,
                 "novelty": 0.3, "purpose": "everyday", "genre_names": []}}


# ---------------------------------------------------------------- 파서 (규칙)
def test_relative_duration_without_number_uses_documented_step():
    assert rule_parse("더 길게", PREV, S).duration_min == 40
    assert rule_parse("더 짧게", PREV, S).duration_min == 20
    short = {"spec": dict(PREV["spec"], duration_min=8.0)}
    assert rule_parse("조금 더 짧게", short, S).duration_min == 5          # 최소 5분
    assert rule_parse("더 길게", None, S).duration_min is None               # 이전 요청 없으면 계산 안 함


def test_less_calm_moves_energy_up_not_down():
    p = rule_parse("덜 잔잔하게", PREV, S)
    assert p.intent == "modify_playlist" and p.mood.energy == 0.45
    assert rule_parse("조금 더 신나게", PREV, S).mood.energy == 0.45


def test_tempo_maps_to_energy_with_honest_note():
    from hamo.agent.parser import interpretation_notes
    prev = {"spec": dict(PREV["spec"], mood={"valence": 0.65, "energy": 0.85, "acousticness": None})}
    p = rule_parse("장르는 유지하고 템포만 낮게", prev, S)
    assert p.intent == "modify_playlist" and p.mood.energy == 0.65 and p.mood.valence is None
    assert any("템포" in n for n in interpretation_notes("템포만 낮게"))


def test_familiar_mix_lowers_novelty_from_discovery_policy():
    prev = {"spec": dict(PREV["spec"], purpose="discovery")}
    p = rule_parse("익숙한 곡도 조금 섞어줘", prev, S)
    assert p.intent == "modify_playlist" and p.purpose == "everyday" and p.novelty == 0.7
    p2 = rule_parse("새로운 곡도 섞어줘", {"spec": dict(PREV["spec"], purpose="replay")}, S)
    assert p2.purpose == "everyday" and p2.novelty == 0.3


@pytest.mark.parametrize("text,refs", [("첫 번째 곡 별로야", ["first"]), ("마지막 곡과 비슷하게", ["last"]),
                                       ("3번째 곡 말고", ["index:3"]), ("두번째 곡 좋아", ["index:2"]),
                                       ("이 노래 말고", ["current"])])
def test_track_refs_are_positions_only(text, refs):
    assert rule_parse(text, PREV, S).track_refs == refs


def test_clear_fields_and_no_bogus_artist_names():
    assert rule_parse("이전 조건 전부 취소", PREV, S).clear_fields == ["all"]
    p = rule_parse("장르 조건은 빼줘", PREV, S)
    assert p.clear_fields == ["genre"] and p.exclude_artist_names == []
    for t in ("이 아티스트는 빼줘", "방금 추천한 아티스트 빼줘"):
        p = rule_parse(t, PREV, S)
        assert p.exclude_artist_names == [] and p.feedback == "dislike" and p.feedback_scope == "artist"


def test_genre_exclusion_is_not_artist_or_genre_focus_and_contradiction_asks():
    p = rule_parse("재즈 빼고 30분", None, S)
    assert p.exclude_genre_names == ["jazz"] and p.genre_names == [] and p.exclude_artist_names == []
    assert p.purpose is None
    c = rule_parse("재즈 빼고 재즈 위주로 30분", None, S)
    assert c.requires_clarification and "재즈" in c.clarification_question
    assert rule_parse("아주 신나면서 아주 잔잔하게", None, S).requires_clarification


def test_single_track_dislike_never_becomes_genre_dislike():
    p = rule_parse("첫 번째 곡 별로야", PREV, S)
    assert p.feedback == "dislike" and p.feedback_scope == "track" and p.exclude_genre_names == []
    g = rule_parse("재즈 별로야", PREV, S)                          # 장르를 직접 말한 경우만 장르 제외
    assert g.feedback_scope == "genre" and g.exclude_genre_names == ["jazz"]


def test_fresh_vs_followup_intent():
    assert rule_parse("비 오는 퇴근길 20분 추천해줘", PREV, S).intent == "recommend"
    assert rule_parse("Velvet Hours 빼고", PREV, S).intent == "modify_playlist"
    assert rule_parse("저번에 추천해 준 음악 다시 틀어줘", None, S).intent == "modify_playlist"
    e = rule_parse("왜 이 곡들이야?", PREV, S)
    assert e.intent == "explain" and e.track_refs == [] and e.feedback is None


def test_llm_schema_accepts_new_fields_and_old_json_still_validates():
    for f in ("clear_fields", "track_refs", "feedback", "feedback_scope", "scope", "add_artist_names",
              "exclude_genre_names"):
        assert f in PARSE_SCHEMA["required"] and f in PARSE_SCHEMA["properties"]
    old = _validate_json(json.dumps(RAINY_JSON))
    assert old.track_refs == [] and old.feedback is None and old.clear_fields == []
    new = _validate_json(json.dumps(dict(RAINY_JSON, intent="modify_playlist", track_refs=["index:2"],
                                         feedback="dislike", feedback_scope="track", clear_fields=["genre"])))
    assert new.track_refs == ["index:2"]
    for bad in (dict(track_refs=["tr:fx011"]), dict(clear_fields=["everything"]), dict(feedback_scope="track"),
                dict(track_refs=["index:0"])):
        with pytest.raises(ParseCheckError):
            check_parsed(ParsedRequest(intent="modify_playlist", **bad))


# ---------------------------------------------------------------- 서비스 경로 (Agent.handle)
def _ids(r):
    return list(r.playlist.selected_ids)


def test_modify_keeps_conditions_and_fresh_request_drops_them(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    a = ag.handle("비 오는 퇴근길 30분", st)
    b = ag.handle("Velvet Hours 빼고", st)
    assert b.spec.intent == "modify_playlist" and b.spec.mood == a.spec.mood and b.spec.exclude_artist_keys == ["fx:a06"]
    c = ag.handle("10분 더 길게", st)
    assert c.rerun_from == "PLAYLIST" and c.spec.duration_sec == 2400
    assert c.spec.exclude_artist_keys == ["fx:a06"] and c.spec.mood == a.spec.mood
    d = ag.handle("잠들기 전 20분 추천해줘", st)                    # 새 추천은 이전 임시 조건을 물려받지 않음
    assert d.spec.exclude_artist_keys == [] and d.spec.duration_sec == 1200


def test_genre_kept_on_relative_change(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    ag.handle("재즈 30분 추천해줘", st)
    for text in ("이번에는 조금 더 밝게", "더 길게"):
        r = ag.handle(text, st)
        assert r.spec.purpose == "genre_focus" and r.spec.genre_names == ["재즈"]
    assert r.spec.duration_sec == 2400 and r.spec.mood.valence == 0.75


def test_replace_excludes_previous_tracks_and_is_session_chain_only(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    a = ag.handle("비 오는 퇴근길 30분", st)
    b = ag.handle("다른 곡으로 바꿔줘", st)
    assert not set(_ids(a)) & set(_ids(b)) and set(b.spec.exclude_track_keys) == set(_ids(a))
    assert b.spec.mood == a.spec.mood and b.notes
    assert st.feedback_log[-1]["feedback"] == "replace"
    stages = [x for x in read_trace(b.trace_path) if x["request_id"] == b.request_id and x["stage"] == "candidates"]
    assert stages                                                     # 후보 단계부터 다시 (excluded_track)
    c = ag.handle("비 오는 퇴근길 30분 추천해줘", st)                 # 새 추천: 교체 제외는 물려받지 않음
    assert c.spec.exclude_track_keys == []


def test_dislike_track_persists_in_conversation_but_not_genre(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    a = ag.handle("비 오는 퇴근길 30분", st)
    first = _ids(a)[0]
    b = ag.handle("첫 번째 곡 별로야", st)
    assert first not in _ids(b) and b.spec.exclude_track_keys == [first] and b.spec.exclude_tags == []
    assert b.spec.exclude_artist_keys == []                           # 곡 하나 → 아티스트·장르 싫어함으로 추정 안 함
    assert st.feedback_log[-1] | {"request_id": None} == {"request_id": None, "feedback": "dislike", "scope": "track",
                                                         "track_keys": [first], "artist_keys": [], "applies": "session",
                                                         "active": True}
    c = ag.handle("비 오는 퇴근길 30분 추천해줘", st)                 # 이번 대화 안에서는 새 요청에도 계속 제외
    assert first not in _ids(c)
    d = ag.handle("이전 조건 전부 취소", st)
    assert d.spec.exclude_track_keys == [] and st.feedback_log[0]["active"] is False


def test_like_records_without_hidden_change(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    a = ag.handle("비 오는 퇴근길 30분", st)
    spec_before, n_snap = st.spec, len(st.snapshots)
    b = ag.handle("첫 번째 곡 좋아", st)
    # 4.5차: 지금 목록은 그대로, 조건에는 좋아한 그 곡만 추가 (다음 재구성에서 유지). 아티스트·장르 선호로 넓히지 않음
    assert _ids(b) == _ids(a) and len(st.snapshots) == n_snap
    assert st.spec.model_copy(update={"prefer_track_keys": []}) == spec_before
    assert st.spec.prefer_track_keys == [_ids(a)[0]] and not st.spec.prefer_artist_keys and not st.spec.prefer_tags
    assert st.feedback_log[-1]["feedback"] == "like" and st.feedback_log[-1]["track_keys"] == [_ids(a)[0]]
    c = ag.handle("이 곡 좋아", st)                                   # 바로 앞에 지시한 곡이 '이 곡'
    assert c.status != "clarification" and st.feedback_log[-1]["track_keys"] == [_ids(a)[0]]
    st2 = ag.new_session("u_rich")
    ag.handle("비 오는 퇴근길 30분", st2)
    d = ag.handle("이 곡 좋아", st2)                                  # 어느 곡인지 몰라도 조건이 안 바뀌니 묻지 않고 기록만
    assert d.status != "clarification" and _ids(d) == _ids(a) and st2.feedback_log[-1]["track_keys"] == []


def test_like_last_track_seeds_its_artist_from_current_playlist(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    a = ag.handle("비 오는 퇴근길 30분", st)
    last_artist = a.tracks[-1].artist_key
    b = ag.handle("마지막 곡과 비슷하게", st)
    assert b.spec.purpose == "artist_focus" and b.spec.seed_artist_keys == [last_artist]
    assert b.spec.mood == a.spec.mood and b.spec.duration_sec == a.spec.duration_sec


def test_artist_ref_resolves_seed_or_asks(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    ag.handle("Velvet Hours 위주로 30분", st)
    r = ag.handle("방금 추천한 아티스트 빼줘", st)                    # 아티스트 중심 → 그 중심 아티스트
    assert "fx:a06" in r.spec.exclude_artist_keys and "fx:a06" not in {t.artist_key for t in r.tracks}
    st2 = ag.new_session("u_rich")
    ag.handle("비 오는 퇴근길 30분", st2)
    q = ag.handle("이 아티스트는 빼줘", st2)
    assert q.status == "clarification" and "아티스트" in q.clarification_question
    a3 = ag.handle("첫 번째 곡 아티스트 빼줘", st2)
    first_artist = st2.snapshots[0]["tracks"][0]["artist_key"]
    assert first_artist in a3.spec.exclude_artist_keys


@pytest.mark.parametrize("text", ["첫 번째 곡이랑 비슷하게", "저번에 추천해 준 음악 다시 틀어줘", "이 노래 말고", "별로야"])
def test_reference_without_playlist_asks_never_invents(tmp_path, text):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    r = ag.handle(text, st)
    assert r.status == "clarification" and r.tracks == [] and st.spec is None and st.feedback_log == []


def test_ambiguous_or_out_of_range_reference_asks_and_keeps_state(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    a = ag.handle("비 오는 퇴근길 30분", st)
    snap = (st.spec, dict(st.cache), len(st.snapshots))
    for text in ("이 노래 말고", "이 곡 별로야", "별로야", "20번째 곡 말고"):
        r = ag.handle(text, st)
        assert r.status == "clarification", text
        assert (st.spec, dict(st.cache), len(st.snapshots)) == snap and st.feedback_log == []
    assert "20번째" in r.clarification_question and str(len(a.tracks)) in r.clarification_question


def test_partial_cancel_and_clear_all(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    ag.handle("재즈 30분 신나게 추천해줘", st)
    b = ag.handle("장르 조건은 빼줘", st)
    assert b.spec.genre_tags == [] and b.spec.purpose == "everyday" and b.spec.mood.energy == 0.8
    assert b.spec.duration_sec == 1800 and b.notes
    ag.handle("Velvet Hours 빼고 40분", st)
    c = ag.handle("이전 조건 전부 취소", st)
    assert c.spec.exclude_artist_keys == [] and c.spec.mood.energy is None and c.spec.duration_sec == 1800


def test_clear_all_keeps_saved_long_term_settings(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich", saved_settings={"exclude_artist_names": ["Gray Avenue"]})
    ag.handle("비 오는 퇴근길 30분", st)
    ag.handle("Velvet Hours 빼고", st)
    r = ag.handle("이전 조건 전부 취소", st)
    assert r.spec.exclude_artist_keys == ["fx:a02"] and any("기억" in n for n in r.notes)


def test_retry_after_failure_applies_relative_change_once_per_success(tmp_path, monkeypatch):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    ag.handle("비 오는 퇴근길 30분", st)
    real = ag.curator.load
    calls = {"n": 0}

    def flaky(state):
        calls["n"] += 1
        if calls["n"] == 1:
            raise DataUnavailableError("일시 오류")
        return real(state)
    monkeypatch.setattr(ag.curator, "load", flaky)
    f = ag.handle("10분 더 길게", st)
    assert f.status == "failed" and st.spec.duration_sec == 1800       # 실패 턴은 state 를 바꾸지 않음
    ok = ag.handle("10분 더 길게", st)                                # 재시도 → 한 번만 적용
    assert ok.spec.duration_sec == 2400 and st.spec.duration_sec == 2400
    again = ag.handle("10분 더 길게", st)                             # 성공한 턴마다 한 번 (의도된 동작)
    assert again.spec.duration_sec == 3000


def test_clarification_turn_does_not_reset_conditions(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    ag.handle("재즈 30분 추천해줘", st)
    q = ag.handle("아주 신나면서 아주 잔잔하게", st)
    assert q.status == "clarification"
    r = ag.handle("10분 더 길게", st)
    assert r.spec.genre_names == ["재즈"] and r.spec.duration_sec == 2400


def test_session_exclusions_exhausted_is_unmet_with_reason(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    ag.handle("재즈 30분 추천해줘", st)
    last = None
    for _ in range(6):
        last = ag.handle("다른 곡으로 바꿔줘", st)
        if not last.tracks:
            break
    assert last.status == "unmet" and not last.tracks and any("뺀 곡" in e for e in last.errors)
    assert st.spec.genre_names == ["재즈"] and st.cache["tracks"]       # 직전 성공 상태 유지
    r = ag.handle("이전 조건 전부 취소", st)
    assert r.tracks and r.spec.exclude_track_keys == []


def test_new_session_and_user_switch_do_not_leak(tmp_path):
    ag = make_agent(tmp_path)
    s1 = ag.new_session("u_rich")
    ag.handle("비 오는 퇴근길 30분", s1)
    ag.handle("첫 번째 곡 별로야", s1)
    s2 = ag.new_session("u_sparse")
    r = ag.handle("더 길게", s2)                                     # 다른 사용자: 이전 플레이리스트 없음
    assert r.status == "clarification" and s2.feedback_log == [] and s2.spec is None
    s3 = ag.new_session("u_rich")                                    # 같은 사용자 새 대화: 임시 조건 없음
    r3 = ag.handle("비 오는 퇴근길 30분", s3)
    assert r3.spec.exclude_track_keys == [] and s3.feedback_log == [] and len(s1.feedback_log) == 1


def test_familiar_mix_through_service(tmp_path):
    ag = make_agent(tmp_path)
    st = ag.new_session("u_rich")
    ag.handle("새로운 음악 30분 추천해줘", st)
    r = ag.handle("익숙한 곡도 조금 섞어줘", st)
    assert r.spec.purpose == "everyday" and r.spec.novelty == 0.7 and any("70%" in n for n in r.notes)
