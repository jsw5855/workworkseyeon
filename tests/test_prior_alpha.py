"""E3 prior 축소식·입력 계약·α 진입점 테스트. 합성 fixture만 사용 — 실제 데이터 결과 아님."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hamo.models import prior as P

ROOT = Path(__file__).resolve().parents[1]


def _run_w2():
    spec = importlib.util.spec_from_file_location("run_w2_for_test", ROOT / "scripts" / "run_w2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def pairs():
    rng = np.random.default_rng(0)
    users = [f"u{i}" for i in range(30)]
    # u0 은 쌍이 매우 많은 사용자 → I08 상한에 걸림
    rows = [("u0", f"a{rng.integers(0, 15)}") for _ in range(400)]
    rows += [(u, f"a{rng.integers(0, 15)}") for u in users[1:] for _ in range(rng.integers(3, 20))]
    df = pd.DataFrame(rows, columns=["user_id", "artist_key"])
    df["y"] = rng.binomial(1, 0.2, len(df))
    return df


def test_shrink_equals_run_w2_compute_prior_with_cap(pairs):
    w2 = _run_w2()
    normal = set(pairs.user_id) - {"u0"}
    w, c = w2.cap_weights(pairs["user_id"], normal, 0.9)
    assert w.min() < 1.0  # 상한이 실제로 걸림
    for a in (5, 100, 2000):
        pri, mu = w2.compute_prior(pairs, a, w)
        np.testing.assert_array_equal(P.shrink(pri.k_eff, pri.n_eff, mu, a), pri.S_a.to_numpy())
        # 다른 α 의 S 를 같은 (k_eff, n_eff, mu) 로 재계산 가능 (mu 는 α 무관)
        pri2, mu2 = w2.compute_prior(pairs, 50, w)
        assert mu2 == mu
        np.testing.assert_allclose(P.shrink(pri2.k_eff, pri2.n_eff, mu2, a), pri.S_a.to_numpy(), rtol=0, atol=1e-15)


def test_shrink_matches_loo_prior(pairs):
    w2 = _run_w2()
    w, _ = w2.cap_weights(pairs["user_id"], None, 0.99)
    s, pri, mu = w2.loo_prior(pairs, w, 100)
    m = pairs[["artist_key"]].merge(pri, on="artist_key", how="left")
    exp = P.shrink(m.k_eff - w * pairs.y, m.n_eff - w, mu, 100)
    np.testing.assert_allclose(s, exp, rtol=0, atol=1e-15)


def _prior(version="eval_train_users_cap0.99"):
    return pd.DataFrame({"artist_key": ["a", "b", "c"], "n_eff": [10.0, 50.0, 200.0], "k_eff": [1.0, 10.0, 20.0],
                         "global_mu": 0.1, "alpha": 100, "S_a": P.shrink([1, 10, 20], [10, 50, 200], 0.1, 100),
                         "version": version, "as_of": pd.Timestamp("2025-01-01")})


def test_contract_accepts_eval_and_rejects_full():
    assert P.validate_prior_contract(_prior())["ok"]
    rep = P.validate_prior_contract(_prior("full_all_labeled_cap0.99"))
    assert not rep["ok"] and any("full_all_labeled" in e for e in rep["errors"])
    assert P.validate_prior_contract(_prior("full_all_labeled_cap0.99"), purpose="demo")["ok"]
    with pytest.raises(P.PriorContractError):
        P.require_prior_contract(_prior("something_else"))


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d.assign(artist_key=["a", "a", "c"]), "중복"),
    (lambda d: d.assign(k_eff=[1.0, 60.0, 20.0]), "n_eff < k_eff"),
    (lambda d: d.assign(k_eff=[-1.0, 1.0, 1.0]), "k_eff < 0"),
    (lambda d: d.assign(n_eff=[np.nan, 1.0, 1.0]), "NaN"),
    (lambda d: d.assign(global_mu=[0.1, 0.2, 0.1]), "global_mu"),
    (lambda d: d.drop(columns=["n_eff"]), "필수 열"),
    (lambda d: pd.concat([d, d.assign(version="eval_train_users_cap0.5")]), "version 이 하나가 아님"),
])
def test_contract_errors(mutate, needle):
    rep = P.validate_prior_contract(mutate(_prior()))
    assert not rep["ok"] and any(needle in e for e in rep["errors"]), rep["errors"]


def test_structural_and_tables():
    pr = _prior()
    tab = P.s_tables(pr)
    assert [c for c in tab.columns if c.startswith("S_a")] == [f"S_a{a}" for a in P.ALPHA_GRID_AUDIT]
    st = P.structural_stability(pr, ref_alpha=100, min_support=0, top_n=2)
    assert st["file_recompute_max_abs_diff"] == 0.0
    by = {r["alpha"]: r for r in st["by_alpha"]}
    assert by[100]["spearman_vs_alpha100_support0"] == pytest.approx(1.0)
    assert by[2000]["prior_dominant_share"] == 1.0 and by[5]["prior_dominant_share"] == 0.0
    assert by[2000]["S_p10_p90_width"] < by[5]["S_p10_p90_width"]  # 큰 α 일수록 S 가 μ 로 수축


def test_w2_probability_entry_and_full_rejected():
    lab = pd.DataFrame({"artist_key": ["a", "b", "c", "zz"] * 25, "y": ([0, 1, 0, 0] * 25)})
    res = P.evaluate_w2_probability(_prior(), lab, alphas=(50, 500))
    assert [r["alpha"] for r in res] == [50, 500] and all("ece" in r and "brier" in r for r in res)
    assert res[0]["coverage_observed"] == 0.75
    with pytest.raises(P.PriorContractError):
        P.evaluate_w2_probability(_prior("full_all_labeled_cap0.99"), lab)


def test_w4_s_vector_alignment():
    cands = pd.DataFrame({"col": [2, 0, 1], "artist_key": ["zz", "b", "a"]})
    s, st = P.w4_s_vector(_prior(), cands, 100)
    np.testing.assert_allclose(s, [P.shrink(10, 50, 0.1, 100), P.shrink(1, 10, 0.1, 100), 0.1])
    assert list(st) == ["observed", "observed", "unobserved"]
    with pytest.raises(P.PriorContractError):
        P.w4_s_vector(_prior("full_all_labeled_cap0.99"), cands, 100)
