"""P 결측 후보 정책 A~F (hamo.recommend.missing) — 2차 실험 정의 재현, 후보 보존, 결정성, 랭커 연결.

합성 배열 fixture 만 쓴다 (실제 성능 아님)."""

import math

import numpy as np
import pandas as pd
import pytest

from hamo.recommend import missing as mp
from hamo.recommend.data import TagSpace, UserProfile
from hamo.recommend.ranker import score_and_rank
from hamo.schemas import Candidate, CandidateSet, Status


def _arrays(seed=0, n=200, share=0.15, w=0.5):
    rng = np.random.default_rng(seed)
    S = np.round(rng.random(n), 2)              # 반올림 → 동점이 생기게
    P = np.round(rng.random(n), 2)
    miss = rng.random(n) < share
    P[miss] = np.nan
    R = np.where(miss, S, w * np.nan_to_num(P) + (1 - w) * S)
    pop = rng.random(n)
    tie = [(f"t{i:04d}",) for i in range(n)]
    return R, S, P, miss, pop, tie


def _phase2_reference(R, S, P, miss, pop, w, tkeys):
    """artifacts/pipeline_audit/phase2/run_phase2.py::demo_missing_service 의 정의를 그대로 옮긴 것 (입력은 기존 순서)."""
    RA = R
    var = {"s_only": RA}
    var["neutral"] = np.where(miss, w * 0.5 + (1 - w) * S, RA)
    C = RA.copy(); sd = S[miss].std()
    C[miss] = (S[miss] - S[miss].mean()) / (sd if sd > 0 else 1) * RA[~miss].std() + RA[~miss].mean()
    var["rescale"] = C
    D = np.empty_like(RA)
    D[~miss] = -(pd.Series(RA[~miss]).rank(ascending=False, method="first").to_numpy() - 0.5) / (~miss).sum()
    D[miss] = -(pd.Series(S[miss]).rank(ascending=False, method="first").to_numpy() - 0.5) / miss.sum()
    var["interleave"] = D
    X = np.column_stack([np.ones((~miss).sum()), S[~miss], pop[~miss]])
    beta, *_ = np.linalg.lstsq(X, P[~miss], rcond=None)
    E = RA.copy()
    E[miss] = w * np.clip(np.column_stack([np.ones(miss.sum()), S[miss], pop[miss]]) @ beta, 0, 1) + (1 - w) * S[miss]
    var["impute"] = E
    share = miss.mean(); order = np.argsort(-RA, kind="stable")
    cl = [j for j in order if not miss[j]]; ml = [j for j in order if miss[j]]
    res, a, bb, taken = [], 0, 0, 0
    for p in range(1, len(order) + 1):
        allow = math.floor(share * p + 0.5)
        nm = ml[bb] if bb < len(ml) else None; nc_ = cl[a] if a < len(cl) else None
        if nm is not None and (nc_ is None or (RA[nm] > RA[nc_] and taken < allow)):
            res.append(nm); bb += 1; taken += 1
        else:
            res.append(nc_); a += 1
    F = np.empty_like(RA); F[res] = -np.arange(len(res), dtype=float)
    var["cap_share"] = F
    return {k: list(np.lexsort((tkeys, -v))) for k, v in var.items()}


def _legacy_sorted(R, S, P, miss, pop, tie):
    """2차 러너는 이미 (-R, track_key) 로 정렬된 목록에 정책을 적용했다 → 같은 입력을 만든다."""
    o = mp.sort_order(R, tie)
    return R[o], S[o], P[o], miss[o], pop[o], [tie[i] for i in o]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("policy", mp.POLICIES)
def test_reproduces_phase2_definitions(seed, policy):
    R, S, P, miss, pop, tie = _legacy_sorted(*_arrays(seed))
    ref = _phase2_reference(R, S, P, miss, pop, 0.5, np.array([t[0] for t in tie]))[policy]
    order, _, info = mp.apply_missing_policy(policy, R, S, P, miss, 0.5, tie, pop)
    assert order == [int(j) for j in ref]
    assert info["applied"] == (policy != "s_only")


@pytest.mark.parametrize("policy", mp.POLICIES)
@pytest.mark.parametrize("share", [0.0, 0.02, 0.15, 0.6, 0.97, 1.0])
def test_every_policy_keeps_all_candidates_and_is_deterministic(policy, share):
    R, S, P, miss, pop, tie = _arrays(5, n=120, share=share)
    o1, s1, _ = mp.apply_missing_policy(policy, R, S, P, miss, 0.5, tie, pop)
    o2, s2, _ = mp.apply_missing_policy(policy, R, S, P, miss, 0.5, tie, pop)
    assert sorted(o1) == list(range(len(R))) and o1 == o2 and np.array_equal(s1, s2)
    assert np.all(np.isfinite(s1))


@pytest.mark.parametrize("policy", mp.POLICIES)
def test_inactive_cases_equal_s_only(policy):
    R, S, P, miss, pop, tie = _arrays(7, n=60)
    base = mp.sort_order(R, tie)
    for m, w in [(np.zeros(60, bool), 0.5), (np.ones(60, bool), 0.5), (miss, 0.0)]:
        o, sc, info = mp.apply_missing_policy(policy, R, S, P, m, w, tie, pop)
        assert o == base and np.array_equal(sc, R) and not info["applied"]


def test_cap_share_prefix_rule_and_group_orders_preserved():
    R, S, P, miss, pop, tie = _arrays(11, n=300, share=0.2)
    # 결측 후보 점수를 높여 상한이 실제로 걸리게 한다
    R = np.where(miss, R + 0.5, R)
    order, sc, _ = mp.apply_missing_policy("cap_share", R, S, P, miss, 0.5, tie, pop)
    share = miss.mean()
    taken = 0
    for p, j in enumerate(order, 1):
        taken += miss[j]
        assert taken <= math.floor(share * p + 0.5) or all(miss[k] for k in order[p - 1:])
    base = mp.sort_order(R, tie)
    assert [j for j in order if miss[j]] == [j for j in base if miss[j]]          # 결측끼리 순서 유지
    assert [j for j in order if not miss[j]] == [j for j in base if not miss[j]]  # 정상끼리 순서 유지
    assert np.array_equal(sc, R)                                                  # D·F 는 점수를 바꾸지 않는다
    assert mp.exposure(order, miss)["top50_ratio"] <= 1.25


def test_cap_share_conflict_fills_with_remaining_group():
    # 결측 후보가 상한보다 많고 점수도 모두 높음 → 정상 후보가 바닥나면 남은 결측으로 채운다
    n = 10
    miss = np.array([True] * 8 + [False] * 2)
    R = np.array([0.9] * 8 + [0.1, 0.05])
    S = R.copy(); P = np.where(miss, np.nan, 0.2)
    tie = [(f"t{i}",) for i in range(n)]
    order, _, _ = mp.apply_missing_policy("cap_share", R, S, P, miss, 0.5, tie)
    assert sorted(order) == list(range(n))
    assert order[0] == 0          # share 0.8 → 첫 자리 허용
    # 정상 후보만 남았는데 결측 점수가 낮은 경우
    miss2 = np.array([True, False, False, False])
    R2 = np.array([0.01, 0.9, 0.8, 0.7])
    o2, _, _ = mp.apply_missing_policy("cap_share", R2, R2, np.where(miss2, np.nan, .5), miss2, 0.5,
                                       [(f"t{i}",) for i in range(4)])
    assert o2 == [1, 2, 3, 0]


def test_interleave_matches_candidate_share():
    R, S, P, miss, pop, tie = _arrays(13, n=400, share=0.1)
    R = np.where(miss, R + 1.0, R)        # A 라면 결측이 맨 위를 독차지
    a, _, _ = mp.apply_missing_policy("s_only", R, S, P, miss, 0.5, tie)
    d, _, _ = mp.apply_missing_policy("interleave", R, S, P, miss, 0.5, tie)
    ea, ed = mp.exposure(a, miss), mp.exposure(d, miss)
    assert ea["top50_share"] >= 0.8
    assert abs(ed["top50_share"] - ed["pool_share"]) <= 0.03


def test_score_policies_formulas():
    R, S, P, miss, pop, tie = _arrays(17, n=150)
    b, _ = mp.policy_scores("neutral", R, S, P, miss, 0.4, pop)
    assert np.allclose(b[miss], 0.4 * 0.5 + 0.6 * S[miss]) and np.array_equal(b[~miss], R[~miss])
    c, _ = mp.policy_scores("rescale", R, S, P, miss, 0.4, pop)
    assert np.isclose(c[miss].mean(), R[~miss].mean()) and np.isclose(c[miss].std(), R[~miss].std())
    e, info = mp.policy_scores("impute", R, S, P, miss, 0.4, pop)
    ph = (e[miss] - 0.6 * S[miss]) / 0.4
    assert np.all(ph >= -1e-12) and np.all(ph <= 1 + 1e-12) and info["impute_features"] == ["S", "popularity"]
    pop2 = pop.copy(); pop2[0] = np.nan
    _, info2 = mp.policy_scores("impute", R, S, P, miss, 0.4, pop2)
    assert info2["impute_features"] == ["S"]          # 인기 모르는 후보가 있으면 값을 지어내지 않는다
    _, info3 = mp.policy_scores("impute", R, S, P, miss, 0.4, None)
    assert info3["impute_features"] == ["S"]


def test_rescale_constant_missing_S_is_finite():
    R, S, P, miss, pop, tie = _arrays(19, n=50)
    S = np.where(miss, 0.3, S)
    c, _ = mp.policy_scores("rescale", R, S, P, miss, 0.5)
    assert np.all(np.isfinite(c)) and np.allclose(c[miss], R[~miss].mean())


def test_exposure_values():
    miss = np.array([True, False, False, True])
    e = mp.exposure([0, 3, 1, 2], miss, ks=(1, 2, 10))
    assert e["pool_share"] == 0.5 and e["top1_share"] == 1.0 and e["top2_ratio"] == 2.0 and e["top10_share"] == 0.5
    assert mp.exposure([0, 1], np.array([False, False]))["top10_ratio"] is None


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        mp.apply_missing_policy("magic", [1.0], [1.0], [np.nan], [True], 0.5, [("a",)])


# ---------------------------------------------------------------- 랭커 연결
def _service_inputs(seed=3, n_art=40):
    rng = np.random.default_rng(seed)
    vocab = ["rock", "pop", "jazz", "folk"]
    arts = [f"a{i:02d}" for i in range(n_art)]
    vecs = {a: rng.random(4).astype(np.float32) for a in arts[: int(n_art * 0.8)]}
    tracks = [(f"t_{a}_{j}", a) for i, a in enumerate(arts) for j in range(1 + i % 3)]
    prior = pd.DataFrame({"artist_key": arts, "S_a": np.round(rng.random(n_art) * 0.2, 3), "n_valid": 50,
                          "k_sustained": 5, "prior_status": "observed", "alpha": 100, "version": "t"})
    # 태그 없는 아티스트(뒤 20%)의 S 를 높여 A 에서 과대 노출되게 한다
    prior.loc[prior.artist_key.isin(arts[int(n_art * 0.8):]), "S_a"] += 0.3
    cat = pd.DataFrame({"track_key": [t for t, _ in tracks], "artist_key": [a for _, a in tracks],
                        "tags": [["rock"]] * len(tracks), "n_users": rng.integers(1, 1000, len(tracks))})
    cands = CandidateSet(status=Status.OK, candidates=[Candidate(track_key=t, artist_key=a, duration_sec=200, M_raw=None)
                                                       for t, a in tracks])
    prof = UserProfile(user_id="u", as_of="2025-01-01", n_valid_artist_days=500,
                       profile_vec=np.array([1, 0.5, 0, 0.2], np.float32), tag_vocab_version="v1", profile_version="t")
    return cands, cat, prior, prof, TagSpace(vocab, "v1", vecs)


@pytest.mark.parametrize("policy", mp.POLICIES)
def test_score_and_rank_policies_keep_set_and_record_exposure(policy):
    cands, cat, prior, prof, tags = _service_inputs()
    ranked, summ = score_and_rank(cands, cat, prior, 0.1, prof, tags, 257.0, "percentile_rank", "t", fixed_w=0.5,
                                  policy={"missing_p_policy": policy})
    assert sorted(x.track_key for x in ranked.items) == sorted(c.track_key for c in cands.candidates)
    ex = summ["missing_exposure"]
    assert ex["policy"] == policy and set(ex["before"]) >= {"pool_share", "top10_share", "top50_share", "top10_ratio"}
    assert ex["before"]["top10_share"] > ex["before"]["pool_share"]       # 이 fixture 에서 A 는 과대 노출
    if policy in ("interleave", "cap_share"):
        assert ex["after"]["top10_share"] <= ex["before"]["top10_share"]
        assert abs(ex["after"]["top50_share"] - ex["after"]["pool_share"]) < 0.05
    if policy == "s_only":
        assert ex["after"] == ex["before"] and not ex["applied"]
