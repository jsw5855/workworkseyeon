"""오프라인 감사 지표 (hamo.audit.metrics) — top-K 결측 제외, 짧은 목록, 동점, 사용자 제외, bootstrap."""

import numpy as np
import pytest

from hamo.audit.metrics import paired_bootstrap, per_user_metrics, summarize
from hamo.models.taste import ranking_metrics


def test_matches_legacy_taste_ranking_metrics():
    rng = np.random.default_rng(0)
    scores = rng.random((30, 200))
    scores[rng.random((30, 200)) < 0.1] = np.nan
    rel = [set(rng.choice(200, size=rng.integers(0, 6), replace=False).tolist()) for _ in range(30)]
    old = ranking_metrics(scores, rel, 50)
    new = summarize(per_user_metrics(scores, rel, (50,), "legacy"))
    assert old["users"] == new["users"]
    for m in ("ndcg@50", "recall@50", "hit@50"):
        assert old[m] == round(new[m], 4)


def test_excluded_users_without_relevant():
    pu = per_user_metrics(np.ones((3, 10)), [set(), {1}, set()], (5,))
    assert pu["excluded_no_relevant"] == 2 and list(pu["rows"]) == [1]


def test_stable_never_returns_masked_candidates_and_handles_short_lists():
    s = np.full((1, 10), np.nan)
    s[0, [2, 7]] = [0.2, 0.9]                       # 유효 후보 2개 < K
    s[0, 5] = np.inf                                # inf 도 후보 아님
    pu = per_user_metrics(s, [{5, 7}], (5,), "stable")
    assert pu["short_lists"] == 1 and pu["n_valid_candidates"][0] == 2
    assert pu["recall@5"][0] == 0.5                 # 7 만 맞힘, 5(inf) 는 top 에 없음
    d = 1 / np.log2(np.arange(2, 4))
    assert np.isclose(pu["ndcg@5"][0], d[0] / d.sum())


def test_stable_tie_break_is_column_order():
    s = np.array([[0.5, 0.5, 0.5, 0.1]])
    a = per_user_metrics(s, [{0}], (1,), "stable")
    b = per_user_metrics(s, [{2}], (1,), "stable")
    assert a["hit@1"][0] == 1.0 and b["hit@1"][0] == 0.0


def test_deterministic_and_k_monotone():
    rng = np.random.default_rng(1)
    s = rng.random((20, 100))
    rel = [set(rng.choice(100, 3, replace=False).tolist()) for _ in range(20)]
    a = per_user_metrics(s, rel, (10, 20, 50), "stable")
    b = per_user_metrics(s.copy(), rel, (10, 20, 50), "stable")
    for k in a:
        if "@" in k:
            assert np.array_equal(a[k], b[k])
    assert np.all(a["recall@10"] <= a["recall@20"]) and np.all(a["recall@20"] <= a["recall@50"])


def test_paired_bootstrap():
    a = np.array([0.2, 0.3, 0.1, 0.5, 0.0])
    r = paired_bootstrap(a, a, 1000, 42)
    assert r["mean_diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["share_same"] == 1
    b = a - 0.1
    r2 = paired_bootstrap(a, b, 1000, 42)
    assert np.isclose(r2["mean_diff"], 0.1) and r2["ci_low"] > 0 and not r2["ci_includes_zero"]
    assert paired_bootstrap(a, b, 1000, 42) == r2          # seed 고정 → 같은 결과
    with pytest.raises(ValueError):
        paired_bootstrap(a, a[:3])
