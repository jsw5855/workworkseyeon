"""서비스 랭커 3차 옵션 — 기본값=기존 결과, 결측 상태 구분, S 대체, 인기 tie-break, 아티스트 단위 정규화, 설명문.

합성 fixture 만 쓴다 (실제 성능 아님)."""

import numpy as np
import pandas as pd
import pytest

from hamo.recommend.data import TagSpace, UserProfile
from hamo.recommend.explain import build_evidence, template_text
from hamo.recommend.normalize import normalize
from hamo.recommend.ranker import DEFAULT_POLICY, first_track_popularity_share, score_and_rank
from hamo.schemas import (Candidate, CandidateSet, ConstraintCheck, Mood, PlaylistResult, RequestSpec,
                          SessionVersions, Status)

VOCAB = ["rock", "pop", "jazz", "folk"]


def _inputs(seed=0, n_art=30, notag=0.2, noprior=0.1, nan_prior=0, mood=False):
    rng = np.random.default_rng(seed)
    arts = [f"a{i:02d}" for i in range(n_art)]
    n_tag = int(n_art * (1 - notag))
    vecs = {a: rng.random(4).astype(np.float32) for a in arts[:n_tag]}
    tracks = [(f"t_{a}_{j}", a) for i, a in enumerate(arts) for j in range(1 + i % 4)]
    keep = arts[: n_art - int(n_art * noprior)]
    prior = pd.DataFrame({"artist_key": keep, "S_a": np.round(rng.random(len(keep)) * 0.2, 2), "n_valid": 50,
                          "k_sustained": 5, "prior_status": "observed", "alpha": 100, "version": "t"})
    if nan_prior:
        prior.loc[: nan_prior - 1, "S_a"] = np.nan
    cat = pd.DataFrame({"track_key": [t for t, _ in tracks], "artist_key": [a for _, a in tracks],
                        "title": [t for t, _ in tracks], "artist_name": [a for _, a in tracks],
                        "tags": [["rock"]] * len(tracks), "n_users": rng.integers(1, 500, len(tracks)).astype(float)})
    cands = CandidateSet(status=Status.OK, candidates=[
        Candidate(track_key=t, artist_key=a, duration_sec=200, M_raw=float(rng.random()) if mood else None)
        for t, a in tracks])
    prof = UserProfile(user_id="u", as_of="2025-01-01", n_valid_artist_days=500,
                       profile_vec=np.array([1, 0.5, 0, 0.2], np.float32), tag_vocab_version="v1", profile_version="t")
    return cands, cat, prior, prof, TagSpace(VOCAB, "v1", vecs)


def _rank(cands, cat, prior, prof, tags, norm="percentile_rank", **kw):
    kw.setdefault("fixed_w", 0.5)
    return score_and_rank(cands, cat, prior, 0.1, prof, tags, 257.0, norm, "t", **kw)


def _reference(cands, cat, prior, prof, tags, norm, w):
    """기존(3차 이전) 정의: S=S_a(없거나 손상이면 μ), P=cosine, 곡 단위 백분위, (-R, track_key)."""
    pidx = prior.set_index("artist_key")
    S, P = [], []
    for c in cands.candidates:
        s = pidx.S_a.get(c.artist_key, np.nan)
        S.append(float(s) if np.isfinite(s) else 0.1)
        v = tags.artist_vecs.get(c.artist_key) if prof is not None else None
        P.append(np.nan if v is None else float(np.dot(prof.profile_vec, v) / np.linalg.norm(prof.profile_vec) / np.linalg.norm(v)))
    S, P = np.array(S), np.array(P)
    if norm == "percentile_rank":
        S, P = normalize(S, norm), normalize(P, norm)
    R = np.where(np.isnan(P), S, w * np.nan_to_num(P) + (1 - w) * S)
    keys = [c.track_key for c in cands.candidates]
    order = sorted(range(len(R)), key=lambda i: (-R[i], keys[i]))
    return [keys[i] for i in order], R[order]


DEFAULT_LIKE = [None, {}, dict(DEFAULT_POLICY), {**DEFAULT_POLICY, "normalization": "percentile_rank"},
                {"missing_p_policy": None}]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("norm", ["percentile_rank", "raw"])
def test_default_policy_is_legacy_output(seed, norm):
    cands, cat, prior, prof, tags = _inputs(seed, nan_prior=2)
    ref_keys, ref_R = _reference(cands, cat, prior, prof, tags, norm, 0.5)
    dumps = []
    for pol in DEFAULT_LIKE:
        ranked, summ = _rank(cands, cat, prior, prof, tags, norm, policy=pol)
        assert [x.track_key for x in ranked.items] == ref_keys
        assert np.allclose([x.R for x in ranked.items], ref_R, atol=1e-12)
        assert summ["ranking_policy"] == DEFAULT_POLICY and not summ["missing_exposure"]["applied"]
        dumps.append([x.model_dump() for x in ranked.items])
    assert all(d == dumps[0] for d in dumps)                  # 기본값 표기 방식과 무관하게 바이트 단위로 같다
    # track_popularity 를 줘도 기본 정책이면 결과가 같다 (tie-break 에 쓰지 않음)
    r2, _ = _rank(cands, cat, prior, prof, tags, norm, track_popularity={c.track_key: 1 for c in cands.candidates})
    assert [x.model_dump() for x in r2.items] == dumps[0]


def test_default_policy_legacy_without_profile_and_without_n_users_column():
    cands, cat, prior, prof, tags = _inputs(4)
    cat = cat.drop(columns=["n_users"])
    ref_keys, _ = _reference(cands, cat, prior, None, tags, "percentile_rank", 0.0)
    ranked, summ = _rank(cands, cat, prior, None, tags)
    assert [x.track_key for x in ranked.items] == ref_keys and summ["personal_status"] == "no_profile"


def test_missing_states_are_distinct():
    cands, cat, prior, prof, tags = _inputs(1, nan_prior=1)
    tags.artist_vecs["a20"] = np.zeros(4, np.float32)                 # 영벡터 아티스트
    tags.artist_vecs["a21"] = np.array([np.nan, 1, 0, 0], np.float32)  # 손상 벡터
    tags.artist_vecs["a01"] = np.array([0, 0, 1, 0], np.float32)       # 프로필과 겹침 없음 → 실제 cosine 0.0
    ranked, summ = _rank(cands, cat, prior, prof, tags)
    by_a = {x.artist_key: x for x in ranked.items}
    assert by_a["a00"].missing.get("S") == "corrupt" and by_a["a00"].missing["corrupt"] == "S_nonfinite"
    assert by_a["a00"].S_source == "prior_mu" and by_a["a00"].prior_support["status"] == "unobserved"
    assert by_a["a29"].missing.get("S") == "unobserved" and by_a["a29"].S_source == "prior_mu"
    assert by_a["a02"].S_source == "observed" and "S" not in by_a["a02"].missing
    assert by_a["a25"].missing["tag"] == "artist_tag_vector_missing" and by_a["a25"].reason == "artist_tag_vector_missing"
    assert by_a["a20"].missing["tag"] == "artist_tag_vector_zero" and by_a["a20"].P_raw is None
    assert by_a["a21"].missing["corrupt"] == "P_nonfinite" and "tag" not in by_a["a21"].missing
    assert by_a["a01"].P_raw == 0.0 and by_a["a01"].P_norm is not None and "tag" not in by_a["a01"].missing
    assert all(x.missing["mood"] == "not_computed" for x in ranked.items)        # 무드 요청 없음
    assert summ["n_S_corrupt"] == 1 and summ["n_P_corrupt"] >= 1 and summ["n_P_tag_missing"] >= 2


@pytest.mark.parametrize("prof_kw,status", [({"profile_vec": None}, "no_profile_vector"),
                                            ({"tag_vocab_version": "other"}, "tag_vocab_mismatch"),
                                            ({"n_valid_artist_days": 0}, "n_zero")])
def test_profile_missing_recorded_per_candidate(prof_kw, status):
    cands, cat, prior, prof, tags = _inputs(2, mood=True)
    for k, v in prof_kw.items():
        setattr(prof, k, v)
    ranked, _ = _rank(cands, cat, prior, prof, tags)
    assert all(x.missing["profile"] == status and "tag" not in x.missing for x in ranked.items)
    assert all("mood" not in x.missing for x in ranked.items)
    r0, _ = _rank(cands, cat, prior, None, tags)
    assert all(x.missing["profile"] == "no_profile" for x in r0.items)


def test_pop_substitute_uses_request_popularity_percentile():
    cands, cat, prior, prof, tags = _inputs(3, noprior=0.2)
    ranked, summ = _rank(cands, cat, prior, prof, tags, policy={"unobserved_S_policy": "pop_substitute"})
    pop = cat.set_index("track_key").n_users
    pct = dict(zip(cat.track_key, normalize(cat.n_users.to_numpy(), "percentile_rank")))
    subs = [x for x in ranked.items if x.S_source == "substitute"]
    assert subs and summ["n_S_substitute"] == len(subs)
    assert all(x.S_norm == pytest.approx(pct[x.track_key]) and x.prior_support["status"] == "unobserved" for x in subs)
    assert all(x.S_raw == 0.1 for x in subs)                  # S_raw 는 측정값이 아니므로 μ 그대로 (대체값으로 바꾸지 않음)
    # 같은 아티스트라도 곡 인기가 다르면 S* 가 다르다
    assert len({x.S_norm for x in subs}) > 1
    assert sorted(x.track_key for x in ranked.items) == sorted(pop.index)
    # 인기 모르는 곡은 μ 그대로 (S_source=prior_mu)
    tp = {t: v for t, v in pop.items()}
    first_sub = subs[0].track_key
    tp[first_sub] = None
    r2, s2 = _rank(cands, cat, prior, prof, tags, policy={"unobserved_S_policy": "pop_substitute"}, track_popularity=tp)
    x = next(i for i in r2.items if i.track_key == first_sub)
    assert x.S_source == "prior_mu" and s2["n_S_substitute"] == len(subs) - 1


def test_pop_substitute_with_raw_normalization_raises():
    cands, cat, prior, prof, tags = _inputs(3)
    with pytest.raises(ValueError):
        _rank(cands, cat, prior, prof, tags, "raw", policy={"unobserved_S_policy": "pop_substitute"})


@pytest.mark.parametrize("bad", [{"missing_p_policy": "x"}, {"tie_break": "random"}, {"normalization_unit": "album"},
                                 {"unobserved_S_policy": "zero"}])
def test_invalid_policy_raises(bad):
    cands, cat, prior, prof, tags = _inputs(0)
    with pytest.raises(ValueError):
        _rank(cands, cat, prior, prof, tags, policy=bad)


def test_tie_break_popularity_only_reorders_within_equal_R():
    cands, cat, prior, prof, tags = _inputs(5)
    base, _ = _rank(cands, cat, prior, prof, tags)
    pop = dict(zip(cat.track_key, cat.n_users))
    pop[cat.track_key.iloc[-1]] = None                              # 인기 모르는 곡
    ranked, summ = _rank(cands, cat, prior, prof, tags, policy={"tie_break": "popularity"}, track_popularity=pop)
    assert [x.R for x in ranked.items] == [x.R for x in base.items]   # R 순서·값은 그대로
    assert summ["tie_break"] == {"mode": "popularity", "n_popularity_known": len(pop) - 1}
    for a, b in zip(ranked.items, ranked.items[1:]):
        if a.R == b.R:
            pa, pb = pop[a.track_key], pop[b.track_key]
            if pa is not None and pb is not None:
                assert pa > pb or (pa == pb and a.track_key < b.track_key)
            else:
                assert pb is None                                   # 모르는 곡은 아는 곡 뒤
    share_t = first_track_popularity_share(base.items, pop)
    share_p = first_track_popularity_share(ranked.items, pop)
    assert share_p["share_first_is_most_popular"] == 1.0
    assert share_t["artists_ge2"] == share_p["artists_ge2"] and share_t["chance_level"] == share_p["chance_level"]
    # 결정적
    again, _ = _rank(cands, cat, prior, prof, tags, policy={"tie_break": "popularity"}, track_popularity=pop)
    assert [x.track_key for x in again.items] == [x.track_key for x in ranked.items]


def test_tie_break_popularity_falls_back_to_catalog_n_users():
    cands, cat, prior, prof, tags = _inputs(6)
    r1, _ = _rank(cands, cat, prior, prof, tags, policy={"tie_break": "popularity"})
    r2, _ = _rank(cands, cat, prior, prof, tags, policy={"tie_break": "popularity"},
                  track_popularity=dict(zip(cat.track_key, cat.n_users)))
    assert [x.track_key for x in r1.items] == [x.track_key for x in r2.items]


def test_normalization_unit_artist_matches_grouped_normalize():
    cands, cat, prior, prof, tags = _inputs(7, nan_prior=1)
    ranked, summ = _rank(cands, cat, prior, prof, tags, policy={"normalization_unit": "artist"})
    items = sorted(ranked.items, key=lambda x: x.track_key)
    arts = [x.artist_key for x in items]
    S_ref = normalize([x.S_raw for x in items], "percentile_rank", arts)
    P_ref = normalize([np.nan if x.P_raw is None else x.P_raw for x in items], "percentile_rank", arts)
    assert np.allclose([x.S_norm for x in items], S_ref)
    assert np.allclose([np.nan if x.P_norm is None else x.P_norm for x in items], P_ref, equal_nan=True)
    info = summ["normalization_info"]
    assert info["unit"] == "artist" and info["n_candidates"] == len(items) and info["n_artists"] == len(set(arts))


def test_normalization_unit_artist_edge_cases():
    # 단일 후보, 모두 같은 값, 모두 결측, 동점 아티스트
    one = CandidateSet(status=Status.OK, candidates=[Candidate(track_key="t", artist_key="a", duration_sec=1, M_raw=None)])
    cat = pd.DataFrame({"track_key": ["t", "u1", "u2", "v"], "artist_key": ["a", "b", "b", "c"], "tags": [[]] * 4})
    prior = pd.DataFrame({"artist_key": ["a", "b", "c"], "S_a": [0.2, 0.2, 0.2], "n_valid": 5, "k_sustained": 1,
                          "prior_status": "observed", "alpha": 100, "version": "t"})
    tags = TagSpace(VOCAB, "v1", {})
    pol = {"normalization_unit": "artist"}
    r, _ = score_and_rank(one, cat, prior, 0.1, None, tags, 257.0, "percentile_rank", "t", policy=pol)
    assert r.items[0].S_norm == 0.5
    many = CandidateSet(status=Status.OK, candidates=[Candidate(track_key=t, artist_key=a, duration_sec=1, M_raw=None)
                                                      for t, a in zip(cat.track_key, cat.artist_key)])
    r, s = score_and_rank(many, cat, prior, 0.1, None, tags, 257.0, "percentile_rank", "t", policy=pol)
    assert all(x.S_norm == 0.5 and x.P_norm is None for x in r.items) and s["normalization_info"]["n_P_valid"] == 0
    prior2 = prior.assign(S_a=[0.1, 0.3, 0.3])
    r, _ = score_and_rank(many, cat, prior2, 0.1, None, tags, 257.0, "percentile_rank", "t", policy=pol)
    sn = {x.track_key: x.S_norm for x in r.items}
    assert sn == {"t": 0.0, "u1": 0.75, "u2": 0.75, "v": 0.75}       # 아티스트 3명 기준 midrank (곡 수 무관)
    r_t, _ = score_and_rank(many, cat, prior2, 0.1, None, tags, 257.0, "percentile_rank", "t")
    assert {x.track_key: x.S_norm for x in r_t.items} == {"t": 0.0, "u1": 2 / 3, "u2": 2 / 3, "v": 2 / 3}


def _spec():
    return RequestSpec(intent="recommend", mood=Mood(), context=None, duration_sec=600, novelty=0.3,
                       exclude_artist_keys=[], defaulted_fields=[],
                       versions=SessionVersions(user_id="u", as_of="unspecified", profile_version=None, request_version=1,
                                                data_version="t", model_version=None, config_version="t"))


def test_explain_reflects_substitute_and_tag_missing():
    cands, cat, prior, prof, tags = _inputs(3, notag=0.4, noprior=0.2)
    ranked, summ = _rank(cands, cat, prior, prof, tags, policy={"unobserved_S_policy": "pop_substitute"})
    sub = next(x for x in ranked.items if x.S_source == "substitute")          # a24~ 는 태그도 없음 (a18~ 태그 없음)
    mu_obs = next(x for x in ranked.items if x.S_source == "observed" and x.missing.get("tag"))
    ok = next(x for x in ranked.items if x.S_source == "observed" and not x.missing.get("tag"))
    ids = [sub.track_key, mu_obs.track_key, ok.track_key]
    res = PlaylistResult(status=Status.OK, selected_ids=ids, duration_target_sec=600, duration_actual_sec=600,
                         novelty_target=0.3, novelty_actual=None, novelty_unknown=3,
                         constraints=[ConstraintCheck(name="duration_sec", target=600, actual=600, passed=True)],
                         relaxations=[], trace_id="t")
    ev = build_evidence(res, ranked, _spec(), cat, 0.1, summ, [], 30, 5)
    text = template_text(ev).splitlines()
    line_sub = next(ln for ln in text if ln.startswith("1."))
    assert "기록이 없어" in line_sub and "많이 듣는 곡" in line_sub and "평균" not in line_sub and "비율" not in line_sub
    assert "비교하지 못했음" in next(ln for ln in text if ln.startswith("2."))
    assert "비교하지 못했음" not in next(ln for ln in text if ln.startswith("3."))
    assert ev["tracks"][0]["S_source"] == "substitute" and ev["tracks"][1]["taste_unavailable"]
    # 기본 정책(μ)에서는 기존 문구 그대로
    r0, s0 = _rank(cands, cat, prior, prof, tags)
    ev0 = build_evidence(res, r0, _spec(), cat, 0.1, s0, [], 30, 5)
    assert ev0["tracks"][0]["sustain"] == "지속 청취 근거 없음(전체 평균으로 계산)"
