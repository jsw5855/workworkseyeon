"""세션 상태 병합 우선순위와 변경별 재실행 단계 (로드맵 §5.1, T05 수준)."""

from agent_fakes import make_agent, read_trace
from hamo.agent.state import SessionState, Stage, validate_merge
from hamo.recommend.data import FixtureDataSource
from hamo.schemas import Mood, ParsedRequest

CAT = FixtureDataSource().catalog()


def _state(**saved):
    return SessionState("u", "2025-01-01", None, "fx", "cfg", saved_settings=saved)


def test_priority_new_over_saved_over_default():
    st = _state(duration_min=45)
    m = validate_merge(ParsedRequest(intent="recommend"), st, CAT, 30, 0.3)
    assert m.spec.duration_sec == 45 * 60 and "duration_min" not in m.spec.defaulted_fields
    assert m.spec.novelty == 0.3 and "novelty" in m.spec.defaulted_fields
    m2 = validate_merge(ParsedRequest(intent="recommend", duration_min=20), st, CAT, 30, 0.3)
    assert m2.spec.duration_sec == 20 * 60


def test_modify_keeps_previous_and_picks_rerun_stage():
    st = _state()
    first = validate_merge(ParsedRequest(intent="recommend", duration_min=40, mood=Mood(energy=0.3),
                                         exclude_artist_names=["Gray Avenue"]), st, CAT, 30, 0.3)
    st.spec, st.request_version, st.cache = first.spec, 1, {"ranked": object()}
    brighter = validate_merge(ParsedRequest(intent="modify_playlist", mood=Mood(valence=0.7)), st, CAT, 30, 0.3)
    assert brighter.spec.duration_sec == 40 * 60                  # 이전 길이 유지
    assert brighter.spec.mood.energy == 0.3 and brighter.spec.mood.valence == 0.7
    assert brighter.spec.exclude_artist_keys == ["fx:a02"]        # 명시 제외 유지
    assert brighter.changed_fields == ["mood"] and brighter.rerun_from == Stage.CANDIDATES
    longer = validate_merge(ParsedRequest(intent="modify_playlist", duration_min=60), st, CAT, 30, 0.3)
    assert longer.changed_fields == ["duration_sec"] and longer.rerun_from == Stage.PLAYLIST
    why = validate_merge(ParsedRequest(intent="explain"), st, CAT, 30, 0.3)
    assert why.rerun_from == Stage.EXPLAIN
    assert longer.spec.versions.request_version == 2


def test_unresolved_exclusion_reported_not_guessed():
    m = validate_merge(ParsedRequest(intent="recommend", exclude_artist_names=["없는 가수", "rain  STATIC"]),
                       _state(), CAT, 30, 0.3)
    assert m.spec.exclude_artist_keys == ["fx:a01"]               # I01 정규화 일치만
    assert m.unresolved_exclusions == ["없는 가수"]


def test_session_modify_reuses_ranking_for_duration_change(tmp_path):
    agent = make_agent(tmp_path)
    st = agent.new_session("u_rich")
    a = agent.handle("비 오는 퇴근길 30분", st)
    b = agent.handle("이번엔 40분으로 늘려", st)
    assert b.rerun_from == "PLAYLIST"
    assert b.spec.mood == a.spec.mood and b.spec.duration_sec == 2400
    assert abs(b.playlist.duration_actual_sec - 2400) <= 120
    stages = [x["stage"] for x in read_trace(b.trace_path) if x["request_id"] == b.request_id]
    assert "reuse" in stages and "candidates" not in stages
    c = agent.handle("왜 이 곡들이야?", st)
    assert c.rerun_from == "EXPLAIN" and c.playlist.selected_ids == b.playlist.selected_ids
    assert len(st.snapshots) == 2                                  # 설명 요청은 새 결과를 만들지 않음
