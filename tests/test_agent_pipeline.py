"""에이전트 전체 흐름 (로드맵 §10.2 T01/T02/T04/T08/T11/T12). 합성 fixture + LLM 없음 — 실제 결과 아님."""

import pandas as pd

from agent_fakes import FakeLLM, RAINY_JSON, make_agent, read_trace
from hamo.recommend.data import FixtureDataSource, ParquetDataSource
from hamo.recommend.validator import validate_playlist
from hamo.schemas import ConstraintCheck, PlaylistResult, Status
from hamo.trace import FORBIDDEN_KEYS

REQ = "비 오는 퇴근길 30분"


def _assert_valid(r, data=None):
    cat = (data or FixtureDataSource()).catalog()
    assert r.validation.ok, r.validation.errors
    ids = r.playlist.selected_ids
    assert ids and set(ids) <= set(cat["track_key"])
    assert len(ids) == len(set(ids))
    artists = [t.artist_name for t in r.tracks]
    assert all(a != b for a, b in zip(artists, artists[1:]))


def test_t01_sparse_user_falls_back_to_global(tmp_path):
    agent = make_agent(tmp_path)
    r = agent.handle(REQ, agent.new_session("u_sparse"))
    assert r.status == "fallback"
    assert any(f.startswith("personal:no_profile") for f in r.fallbacks)
    assert any(f.startswith("parser:rule_fallback") for f in r.fallbacks)   # LLM 없음도 명시
    _assert_valid(r)
    assert all(t.w == 0 and t.P_norm is None for t in r.tracks)
    assert abs(r.playlist.duration_actual_sec - 1800) <= 120
    assert "폴백" in r.explanation.text


def test_t02_rich_user_uses_profile_and_changes_ranking(tmp_path):
    agent = make_agent(tmp_path)
    rich = agent.handle(REQ, agent.new_session("u_rich"))
    sparse = agent.handle(REQ, agent.new_session("u_sparse"))
    _assert_valid(rich)
    assert all(f.startswith("personal") is False for f in rich.fallbacks)
    assert any(t.w > 0 for t in rich.tracks)
    assert rich.playlist.selected_ids != sparse.playlist.selected_ids
    rank_logs = [x for x in read_trace(rich.trace_path) if x["stage"] == "rank" and x["request_id"] == rich.request_id]
    assert rank_logs[0]["w_user"] > 0 and rank_logs[0]["personal_status"] == "ok"
    assert rank_logs[0]["k"] == agent.settings["personal"]["k"]


def test_t04_long_request_reports_unmet_honestly(tmp_path):
    agent = make_agent(tmp_path)
    r = agent.handle("집중 300분", agent.new_session("u_rich"))
    assert r.status == "unmet"
    assert r.playlist.status == Status.UNMET
    dur = next(c for c in r.playlist.constraints if c.name == "duration_sec")
    assert not dur.passed and dur.actual < dur.target
    assert r.validation.ok          # 미충족을 정직하게 표시했으므로 무결성 오류는 아님
    assert "미충족" in r.explanation.text


def test_user_exclusion_is_never_relaxed(tmp_path):
    agent = make_agent(tmp_path)
    r = agent.handle("집중 300분 Rain Static 빼고", agent.new_session("u_rich"))
    assert r.spec.exclude_artist_keys == ["fx:a01"]
    assert "Rain Static" not in {t.artist_name for t in r.tracks}


def test_t08_missing_data_fails_without_fake_results(tmp_path):
    data = ParquetDataSource(tmp_path, {"processed_dir": "processed", "dataset": "listenbrainz",
                                        "catalog_file": "catalog.parquet", "prior_file": "artist_prior.parquet",
                                        "prior_version_prefix": "full_all_labeled_", "profiles_file": "profiles.parquet",
                                        "tag_dir": "w3", "tag_vectors_file": "t.parquet", "tag_vocab_file": "v.parquet",
                                        "known_items_file": "k.parquet"})
    agent = make_agent(tmp_path, data=data)
    r = agent.handle(REQ, agent.new_session("u1"))
    assert r.status == "failed" and r.playlist is None
    assert "catalog.parquet" in r.errors[0]


def test_t11_no_tag_profile_and_unobserved_prior(tmp_path):
    agent = make_agent(tmp_path)
    st = agent.new_session("u_notag")
    r = agent.handle(REQ, st)
    assert any(f.startswith("personal:no_profile_vector") for f in r.fallbacks)
    ranked = st.cache["ranked"].items
    assert all(x.P_raw is None and x.w == 0 for x in ranked)
    unobs = [x for x in ranked if x.artist_key == "fx:a11"]
    assert unobs and all(x.prior_support["status"] == "unobserved" and x.S_raw == FixtureDataSource().global_mu()
                         for x in unobs)
    low = [x for x in ranked if x.artist_key == "fx:a09"]
    assert all(x.prior_support["status"] == "low_support" for x in low)


def test_t12_duplicate_and_unclear_ids_excluded(tmp_path):
    data = FixtureDataSource(with_duplicate=True)
    agent = make_agent(tmp_path, data=data)
    r = agent.handle(REQ, agent.new_session("u_rich"))
    _assert_valid(r, data)
    assert "tr:fx011" not in r.playlist.selected_ids       # 중복 키 → 어느 쪽인지 모르므로 제외
    assert "tr:fx104" not in r.playlist.selected_ids       # 불명확 매칭
    cand = next(x for x in read_trace(r.trace_path) if x["stage"] == "candidates")
    assert cand["rejected_counts"]["duplicate_track_key"] == 2
    assert cand["rejected_counts"]["duration_missing"] == 1


def test_validator_catches_integrity_errors():
    cat = FixtureDataSource().catalog()
    from hamo.agent.state import SessionState, validate_merge
    from hamo.schemas import ParsedRequest
    st = SessionState("u", "2025-01-01", None, "fx", "cfg")
    spec = validate_merge(ParsedRequest(intent="recommend", duration_min=10, exclude_artist_names=["Gray Avenue"]),
                          st, cat, 30, 0.3).spec
    bad = PlaylistResult(status=Status.OK, selected_ids=["tr:fx011", "tr:fx012", "tr:fx021", "tr:fx021", "tr:nope"],
                         duration_target_sec=600, duration_actual_sec=1, novelty_target=0.3, novelty_actual=None,
                         novelty_unknown=5, constraints=[ConstraintCheck(name="x", target=0, actual=0, passed=True)],
                         trace_id="t")
    rep = validate_playlist(bad, spec, cat, 120)
    joined = " ".join(rep.errors)
    assert not rep.ok
    for needle in ("카탈로그에 없는 ID", "중복 곡", "동일 아티스트 연속", "제외 아티스트", "status=ok"):
        assert needle in joined, needle


def test_deterministic_and_trace_complete(tmp_path):
    agent = make_agent(tmp_path, llm=FakeLLM(parse=[RAINY_JSON, RAINY_JSON], explain=[]))
    a = agent.handle(REQ, agent.new_session("u_rich"))
    b = agent.handle(REQ, agent.new_session("u_rich"))
    assert a.parse_source == "llm"
    assert a.playlist.selected_ids == b.playlist.selected_ids
    recs = [x for x in read_trace(a.trace_path) if x["request_id"] == a.request_id]
    stages = [x["stage"] for x in recs]
    for s in ("input", "parse", "merge", "candidates", "rank", "playlist", "validate", "explain", "done"):
        assert s in stages
    assert not any(FORBIDDEN_KEYS & x.keys() for x in recs)
    assert a.playlist.trace_id == a.request_id


def test_dataframe_types_survive(tmp_path):
    # 카탈로그 tags 가 numpy 배열(parquet 왕복)이어도 동작
    data = FixtureDataSource()
    p = tmp_path / "c.parquet"
    data.catalog().to_parquet(p)
    data._catalog = pd.read_parquet(p)
    agent = make_agent(tmp_path, data=data)
    r = agent.handle(REQ, agent.new_session("u_rich"))
    _assert_valid(r, data)
