"""서비스 경로 평가 러너 (hamo.audit.service_eval) — FixtureDataSource(합성) 로 실제 서비스 함수를 끝까지 호출."""

import pytest

from hamo.agent.settings import load_agent_settings
from hamo.audit.service_eval import (ArtistTruth, PolicyCase, RequestCase, ServiceContext, TrackTruth, TruthLevelError,
                                     deep_merge, feature_report, records_frame, run_case)
from hamo.recommend.data import FixtureDataSource


@pytest.fixture(scope="module")
def ctx():
    return ServiceContext(FixtureDataSource(), load_agent_settings())


def test_legacy_run_structural_metrics(ctx):
    r = run_case(ctx, "u_rich", "u_rich", RequestCase("no_mood", duration_sec=1200), PolicyCase("legacy"))
    assert r["run_status"] == "ok", r.get("error")
    assert r["pool_size"] > 0 and r["playlist_tracks"] > 0 and r["validation_ok"] in (True, False)
    assert 0 <= r["pool_P_missing_share"] <= 1 and r["playlist_distinct_artists"] >= 1
    assert r["playlist_known_artist_share"] is not None and r["playlist_new_artist_ratio"] is not None
    assert r["sec_total"] > 0 and r["truth_level"] is None and "구조" in r["truth_eval"]
    # 고정 픽스처의 아티스트 S 미관측(fx:a11) 비율이 기록된다
    assert r["pool_S_unobserved_share"] > 0


def test_no_profile_and_notag_profile(ctx):
    r0 = run_case(ctx, None, "no_profile", RequestCase("no_mood", duration_sec=1200), PolicyCase("legacy"))
    r1 = run_case(ctx, "u_notag", "u_notag", RequestCase("no_mood", duration_sec=1200), PolicyCase("legacy"))
    assert r0["run_status"] == r1["run_status"] == "ok"
    assert r0["personal_status"] == "no_profile" and r0["playlist_known_artist_share"] is None
    assert r1["personal_status"] != "ok" and r1["w_user"] == 0


def test_track_truth_track_level_only(ctx):
    base = run_case(ctx, "u_rich", "u_rich", RequestCase("no_mood", duration_sec=1200), PolicyCase("legacy"))
    rd = records_frame([base])
    assert "_playlist_artists" not in rd.columns
    r = run_case(ctx, "u_rich", "u_rich", RequestCase("no_mood", duration_sec=1200), PolicyCase("legacy"),
                 truth=TrackTruth({"u_rich": {"tr:fx999"}}, name="syn"))
    assert r["truth_level"] == "track" and r["track_playlist_hits"] == 0 and "artist_playlist_hits" not in r
    a = run_case(ctx, "u_rich", "u_rich", RequestCase("no_mood", duration_sec=1200), PolicyCase("legacy"),
                 truth=ArtistTruth({"u_rich": set(base["_playlist_artists"][:1])}, name="syn"))
    assert a["truth_level"] == "artist" and a["artist_playlist_hit"] == 1.0 and "track_playlist_hits" not in a


def test_truth_mixing_and_unit_confusion_raise(ctx):
    req, pol = RequestCase("no_mood", duration_sec=1200), PolicyCase("legacy")
    with pytest.raises(TruthLevelError):
        run_case(ctx, "u_rich", "u_rich", req, pol, truth=(TrackTruth({"u_rich": {"tr:fx011"}}),
                                                           ArtistTruth({"u_rich": {"fx:a01"}})))
    with pytest.raises(TruthLevelError):       # 곡 정답 자리에 아티스트 키 → 단위 혼동
        run_case(ctx, "u_rich", "u_rich", req, pol, truth=TrackTruth({"u_rich": {"fx:a01", "fx:a02"}}))
    with pytest.raises(TruthLevelError):
        run_case(ctx, "u_rich", "u_rich", req, pol, truth=ArtistTruth({"u_rich": {"tr:fx011"}}))


def test_policies_and_purposes_run_or_report_unavailable(ctx):
    seed = ctx.top_known_artist("u_rich")
    cases = [(RequestCase("no_mood", duration_sec=1200), PolicyCase("interleave", {"ranking": {"missing_p_policy": "interleave"}})),
             (RequestCase("no_mood", duration_sec=1200), PolicyCase("cap", {"ranking": {"missing_p_policy": "cap_share"},
                                                                            "playlist": {"missing_cap": 0.2}})),
             (RequestCase("no_mood", duration_sec=1200), PolicyCase("pop_tie", {"ranking": {"tie_break": "popularity"}})),
             (RequestCase("disc", duration_sec=900, purpose="discovery"), PolicyCase("legacy")),
             (RequestCase("replay", duration_sec=600, purpose="replay"), PolicyCase("legacy")),
             (RequestCase("focus", duration_sec=900, purpose="artist_focus", seed_artist_keys=[seed]), PolicyCase("legacy"))]
    for req, pol in cases:
        r = run_case(ctx, "u_rich", "u_rich", req, pol)
        assert r["run_status"] in ("ok", "feature_unavailable"), (req.name, pol.name, r.get("error"))
        if r["run_status"] == "feature_unavailable":
            assert r["unavailable"]
    disc = run_case(ctx, "u_rich", "u_rich", cases[3][0], cases[3][1])
    if disc["run_status"] == "ok" and "purpose_cfg" in disc["kwargs_used"]:
        assert disc["pool_known_artist_share"] == 0.0           # discovery: 아는 아티스트 제외
    rep = run_case(ctx, "u_rich", "u_rich", cases[4][0], cases[4][1])
    if rep["run_status"] == "ok" and "purpose_cfg" in rep["kwargs_used"]:
        assert rep["pool_known_track_share"] == 1.0             # replay: 아는 곡만


def test_feature_report_flags_unknown_kwargs(ctx):
    base = ctx.base
    fake = {k: (False, "test") for k in ctx.checks}
    miss = feature_report(base, PolicyCase("x", {"ranking": {"missing_p_policy": "interleave"}}), None, fake)
    assert miss and "missing_p_policy" in miss[0]
    assert feature_report(base, PolicyCase("legacy", {"ranking": {"missing_p_policy": base["ranking"]["missing_p_policy"]}}),
                          None, fake) == []
    assert feature_report(base, PolicyCase("legacy"), RequestCase("d", purpose="discovery"), fake)
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
