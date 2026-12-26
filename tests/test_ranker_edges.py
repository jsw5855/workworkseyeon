"""서비스 랭커 경계 조건 — 프로필 없음, 태그 없는 후보, NaN S_a, 근거 없음, 가중치 범위 (pipeline audit E06/E10)."""

import numpy as np
import pandas as pd
import pytest

from hamo.recommend.data import TagSpace, UserProfile
from hamo.recommend.ranker import personal_weight, score_and_rank
from hamo.schemas import Candidate, CandidateSet, Status

VOCAB = ["rock", "pop", "jazz"]
VECS = {"a0": np.array([1, 0, 0], np.float32), "a1": np.array([0, 1, 0], np.float32),
        "a2": np.array([0, 0, 1], np.float32), "a3": np.array([0.7, 0.3, 0], np.float32)}
ARTS = ["a0", "a1", "a2", "a3", "x_notag"]


def _inputs(S_a=(0.10, 0.12, 0.15, 0.08, 0.30)):
    prior = pd.DataFrame({"artist_key": ARTS, "S_a": list(S_a), "n_valid": 50, "k_sustained": 5,
                          "prior_status": "observed", "alpha": 100, "version": "t"})
    cat = pd.DataFrame({"track_key": [f"t_{a}" for a in ARTS], "artist_key": ARTS, "tags": [["rock"]] * len(ARTS)})
    cands = CandidateSet(status=Status.OK, candidates=[Candidate(track_key=f"t_{a}", artist_key=a, duration_sec=200, M_raw=None)
                                                       for a in ARTS])
    return prior, cat, cands


def _profile(vec=(1, 0, 0), version="v1", n=500):
    return UserProfile(user_id="u", as_of="2025-01-01", n_valid_artist_days=n,
                       profile_vec=None if vec is None else np.array(vec, np.float32), tag_vocab_version=version,
                       profile_version="t")


def _rank(prior, cat, cands, prof, tags=None, fixed_w=0.5, k=257.0):
    return score_and_rank(cands, cat, prior, 0.1, prof, tags or TagSpace(VOCAB, "v1", VECS), k, "percentile_rank", "t",
                          fixed_w=fixed_w)


def test_tag_missing_candidate_uses_S_only_and_is_flagged():
    prior, cat, cands = _inputs()
    ranked, summ = _rank(prior, cat, cands, _profile())
    x = next(i for i in ranked.items if i.artist_key == "x_notag")
    assert x.P_raw is None and x.P_norm is None and x.w == 0.0 and x.reason == "artist_tag_vector_missing"
    assert x.R == x.S_norm
    assert summ["n_P_null"] == 1
    # 현재 정책의 알려진 성질(감사 E06): S* 가 가장 높은 태그 없는 후보는 P 가 있는 후보보다 위로 갈 수 있다
    assert ranked.items[0].artist_key == "x_notag"


def test_no_profile_falls_back_to_S():
    prior, cat, cands = _inputs()
    ranked, summ = _rank(prior, cat, cands, None)
    assert ranked.status == Status.FALLBACK and summ["personal_status"] == "no_profile"
    assert all(i.w == 0 and i.R == i.S_norm and i.P_norm is None for i in ranked.items)


@pytest.mark.parametrize("prof,status", [(_profile(vec=None), "no_profile_vector"), (_profile(vec=(0, 0, 0)), "no_profile_vector"),
                                         (_profile(version="other"), "tag_vocab_mismatch"), (_profile(n=0), "n_zero")])
def test_profile_contract_fallbacks_preserved(prof, status):
    prior, cat, cands = _inputs()
    ranked, summ = _rank(prior, cat, cands, prof)
    assert summ["personal_status"] == status and ranked.status == Status.FALLBACK
    assert all(i.w == 0 for i in ranked.items)


def test_nan_S_a_row_is_unobserved_and_never_nan():
    prior, cat, cands = _inputs(S_a=(0.10, 0.12, np.nan, 0.08, np.inf))
    ranked, summ = _rank(prior, cat, cands, _profile())
    assert all(np.isfinite(i.R) and np.isfinite(i.S_norm) for i in ranked.items)
    bad = {i.artist_key: i for i in ranked.items if i.artist_key in ("a2", "x_notag")}
    assert all(b.prior_support["status"] == "unobserved" and b.S_raw == 0.1 for b in bad.values())
    assert summ["n_prior_unobserved"] == 2


def test_no_evidence_at_all_is_deterministic():
    prior, cat, cands = _inputs()
    ranked, summ = _rank(prior.iloc[0:0], cat, cands, _profile(), tags=TagSpace(VOCAB, "v1", {}))
    assert summ["n_prior_unobserved"] == len(ARTS) and summ["n_P_null"] == len(ARTS)
    assert all(i.R == 0.5 for i in ranked.items)
    assert [i.track_key for i in ranked.items] == sorted(i.track_key for i in ranked.items)
    again, _ = _rank(prior.iloc[0:0], cat, cands, _profile(), tags=TagSpace(VOCAB, "v1", {}))
    assert [i.track_key for i in again.items] == [i.track_key for i in ranked.items]


def test_weight_range_validation():
    with pytest.raises(ValueError):
        personal_weight(_profile(), TagSpace(VOCAB, "v1", VECS), 257.0, fixed_w=1.5)
    with pytest.raises(ValueError):
        personal_weight(_profile(), TagSpace(VOCAB, "v1", VECS), 257.0, fixed_w=-0.1)
    with pytest.raises(ValueError):
        personal_weight(_profile(), TagSpace(VOCAB, "v1", VECS), 0.0, fixed_w=None)
    for w in (0.0, 0.5, 1.0):
        assert personal_weight(_profile(), TagSpace(VOCAB, "v1", VECS), 257.0, fixed_w=w)[0] == w
    w, n, st = personal_weight(_profile(n=257), TagSpace(VOCAB, "v1", VECS), 257.0)
    assert st == "ok" and w == 0.5 and 0 <= w <= 1


def test_fixed_w_one_ranks_by_taste_for_tagged():
    prior, cat, cands = _inputs()
    ranked, _ = _rank(prior, cat, cands, _profile(), fixed_w=1.0)
    tagged = [i for i in ranked.items if i.P_norm is not None]
    assert [i.artist_key for i in sorted(tagged, key=lambda i: -i.R)][0] == "a0"     # 프로필 = rock


NONFINITE = (float("nan"), float("inf"), -float("inf"))


@pytest.mark.parametrize("fw", NONFINITE)
def test_fixed_w_nonfinite_rejected(fw):
    with pytest.raises(ValueError):
        personal_weight(_profile(), TagSpace(VOCAB, "v1", VECS), 257.0, fixed_w=fw)


@pytest.mark.parametrize("k", NONFINITE + (0.0, -5.0))
def test_variable_k_invalid_rejected_but_ignored_in_fixed_mode(k):
    with pytest.raises(ValueError):
        personal_weight(_profile(), TagSpace(VOCAB, "v1", VECS), k, fixed_w=None)
    assert personal_weight(_profile(), TagSpace(VOCAB, "v1", VECS), k, fixed_w=0.5)[0] == 0.5   # 고정 모드는 k 미사용


@pytest.mark.parametrize("mu", NONFINITE)
@pytest.mark.parametrize("norm", ("percentile_rank", "raw"))
def test_global_mu_nonfinite_rejected(mu, norm):
    prior, cat, cands = _inputs()
    with pytest.raises(ValueError):
        score_and_rank(cands, cat, prior, mu, _profile(), TagSpace(VOCAB, "v1", VECS), 257.0, norm, "t", fixed_w=0.5)


@pytest.mark.parametrize("norm", ("percentile_rank", "raw"))
def test_nan_tag_vector_is_P_missing_not_nan(norm):
    vecs = dict(VECS, a1=np.array([np.nan, 1, 0], np.float32))
    prior, cat, cands = _inputs()
    ranked, summ = score_and_rank(cands, cat, prior, 0.1, _profile(), TagSpace(VOCAB, "v1", vecs), 257.0, norm, "t",
                                  fixed_w=0.5)
    a1 = next(i for i in ranked.items if i.artist_key == "a1")
    assert a1.P_raw is None and a1.P_norm is None and a1.w == 0.0 and a1.reason == "artist_tag_vector_missing"
    assert all(np.isfinite(i.R) for i in ranked.items) and summ["n_P_null"] == 2
    assert [i.R for i in ranked.items] == sorted((i.R for i in ranked.items), reverse=True)


@pytest.mark.parametrize("norm", ("percentile_rank", "raw"))
def test_nan_S_a_row_is_unobserved_in_both_normalizations(norm):
    prior, cat, cands = _inputs(S_a=(0.10, np.nan, 0.15, 0.08, 0.30))
    ranked, _ = score_and_rank(cands, cat, prior, 0.1, _profile(), TagSpace(VOCAB, "v1", VECS), 257.0, norm, "t",
                               fixed_w=0.5)
    a1 = next(i for i in ranked.items if i.artist_key == "a1")
    assert a1.prior_support["status"] == "unobserved" and a1.S_raw == 0.1
    assert all(np.isfinite(i.R) for i in ranked.items)
