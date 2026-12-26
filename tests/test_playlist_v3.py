"""플레이리스트 3차 옵션 — missing_cap 기본값=기존 결과, 상한 준수, 길이 목표 위해 완화·기록, 랭킹 단계 노출 제한 유지.

합성 fixture 만 쓴다 (실제 성능 아님)."""

import numpy as np
import pandas as pd
import pytest

from hamo.recommend.data import TagSpace, UserProfile
from hamo.recommend.playlist import build_playlist, is_p_missing, playlist_missing_share
from hamo.recommend.ranker import score_and_rank
from hamo.schemas import Candidate, CandidateSet, Mood, RankedCandidate, RankedCandidates, RequestSpec, SessionVersions, Status


def _spec(duration=1800, novelty=0.3):
    return RequestSpec(intent="recommend", mood=Mood(), context=None, duration_sec=duration, novelty=novelty,
                       exclude_artist_keys=[], defaulted_fields=[],
                       versions=SessionVersions(user_id="u", as_of="unspecified", profile_version=None, request_version=1,
                                                data_version="t", model_version=None, config_version="t"))


def _service(seed=0, n_art=60, notag=0.15):
    """태그 없는 아티스트의 S 를 높여 기존 규칙(A)에서 상위를 차지하게 만든 합성 서비스 입력."""
    rng = np.random.default_rng(seed)
    arts = [f"a{i:02d}" for i in range(n_art)]
    n_tag = int(n_art * (1 - notag))
    vecs = {a: rng.random(3).astype(np.float32) for a in arts[:n_tag]}
    tracks = [(f"t_{a}_{j}", a) for i, a in enumerate(arts) for j in range(1 + i % 3)]
    S = rng.random(n_art) * 0.2
    S[n_tag:] += 0.3
    prior = pd.DataFrame({"artist_key": arts, "S_a": S, "n_valid": 50, "k_sustained": 5, "prior_status": "observed",
                          "alpha": 100, "version": "t"})
    cat = pd.DataFrame({"track_key": [t for t, _ in tracks], "artist_key": [a for _, a in tracks], "tags": [["rock"]] * len(tracks)})
    cands = CandidateSet(status=Status.OK, candidates=[Candidate(track_key=t, artist_key=a, duration_sec=int(rng.integers(150, 300)),
                                                                 M_raw=None) for t, a in tracks])
    prof = UserProfile(user_id="u", as_of="2025-01-01", n_valid_artist_days=500, profile_vec=np.array([1, 0.3, 0], np.float32),
                       tag_vocab_version="v1", profile_version="t", known_track_keys={tracks[0][0]})
    return cands, cat, prior, prof, TagSpace(["rock", "pop", "jazz"], "v1", vecs)


def _ranked(policy="s_only", **kw):
    cands, cat, prior, prof, tags = _service(**kw)
    ranked, _ = score_and_rank(cands, cat, prior, 0.1, prof, tags, 257.0, "percentile_rank", "t", fixed_w=0.5,
                               policy={"missing_p_policy": policy})
    return ranked, {c.track_key: c.duration_sec for c in cands.candidates}


@pytest.mark.parametrize("mpa", [None, 2])
def test_default_missing_cap_is_legacy(mpa):
    ranked, dur = _ranked()
    a = build_playlist(ranked, _spec(), dur, 60, 0.15, "t", max_per_artist=mpa)
    b = build_playlist(ranked, _spec(), dur, 60, 0.15, "t", max_per_artist=mpa, missing_cap=None)
    assert a.model_dump() == b.model_dump()


def test_missing_cap_respected_at_every_prefix():
    ranked, dur = _ranked()
    base = build_playlist(ranked, _spec(), dur, 60, 0.15, "t", max_per_artist=2)
    assert playlist_missing_share(base, ranked)["share"] > 0.3           # fixture: 기존 규칙은 결측 곡이 몰림
    capped = build_playlist(ranked, _spec(), dur, 60, 0.15, "t", max_per_artist=2, missing_cap=0.2)
    by_id = {x.track_key: x for x in ranked.items}
    n_miss = 0
    for p, t in enumerate(capped.selected_ids, 1):
        n_miss += is_p_missing(by_id[t])
        assert n_miss <= 0.2 * p + 1e-9
    assert capped.status == Status.OK and not any(r.startswith("missing_cap") for r in capped.relaxations)
    assert playlist_missing_share(capped, ranked)["share"] <= 0.2


def test_missing_cap_relaxed_and_recorded_when_duration_unreachable():
    # 정상 후보 2곡(400초)뿐 → 상한 0 이면 600초를 못 채움 → 완화하고 기록
    items = [RankedCandidate(track_key=f"m{i}", artist_key=f"x{i}", S_raw=0.1, P_raw=None, M_raw=None, S_norm=0.9,
                             P_norm=None, w=0.0, R=0.9, prior_support={}, missing={"tag": "artist_tag_vector_missing"})
             for i in range(4)]
    items += [RankedCandidate(track_key=f"c{i}", artist_key=f"y{i}", S_raw=0.1, P_raw=0.5, M_raw=None, S_norm=0.5,
                              P_norm=0.5, w=0.5, R=0.5, prior_support={}) for i in range(2)]
    ranked = RankedCandidates(status=Status.OK, items=items, config_version="t")
    dur = {x.track_key: 200 for x in items}
    res = build_playlist(ranked, _spec(600, novelty=0.0), dur, 30, 0.15, "t", missing_cap=0.0)
    assert res.duration_actual_sec == 600 and res.status == Status.OK
    assert any(r.startswith("missing_cap_relaxed") for r in res.relaxations)
    assert res.selected_ids[:2] == ["c0", "c1"]                         # 상한 안에서 먼저 채운 뒤 완화
    with pytest.raises(ValueError):
        build_playlist(ranked, _spec(600), dur, 30, 0.15, "t", missing_cap=1.5)


def test_profile_missing_tracks_are_not_capped():
    cands, cat, prior, _, tags = _service()
    ranked, _ = score_and_rank(cands, cat, prior, 0.1, None, tags, 257.0, "percentile_rank", "t", fixed_w=0.5)
    dur = {c.track_key: c.duration_sec for c in cands.candidates}
    a = build_playlist(ranked, _spec(), dur, 60, 0.15, "t", max_per_artist=2)
    b = build_playlist(ranked, _spec(), dur, 60, 0.15, "t", max_per_artist=2, missing_cap=0.0)
    assert a.model_dump() == b.model_dump() and playlist_missing_share(b, ranked)["n_missing"] == 0


@pytest.mark.parametrize("policy", ["interleave", "cap_share"])
def test_ranking_level_exposure_limit_not_undone_by_playlist(policy):
    ranked_a, dur = _ranked("s_only")
    ranked_f, _ = _ranked(policy)
    pl_a = build_playlist(ranked_a, _spec(), dur, 60, 0.15, "t", max_per_artist=2)
    pl_f = build_playlist(ranked_f, _spec(), dur, 60, 0.15, "t", max_per_artist=2)
    sa, sf = playlist_missing_share(pl_a, ranked_a), playlist_missing_share(pl_f, ranked_f)
    assert sf["pool_share"] == sa["pool_share"]
    assert sf["share"] < sa["share"]
    # 플레이리스트는 랭킹 순서를 따라 고르므로, 결측 곡 수는 랭킹 앞부분의 상한을 크게 넘지 않는다
    by_id = {x.track_key: i for i, x in enumerate(ranked_f.items)}
    last = max(by_id[t] for t in pl_f.selected_ids) + 1
    prefix_miss = sum(is_p_missing(x) for x in ranked_f.items[:last])
    assert sf["n_missing"] <= prefix_miss <= round(sf["pool_share"] * last) + 1
    # 플레이리스트 상한을 같이 쓰면 비율이 상한 이하
    pl_c = build_playlist(ranked_f, _spec(), dur, 60, 0.15, "t", max_per_artist=2, missing_cap=sf["pool_share"])
    assert playlist_missing_share(pl_c, ranked_f)["share"] <= sf["pool_share"] + 1e-9 or pl_c.relaxations
