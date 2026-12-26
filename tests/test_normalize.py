"""공통 정규화 함수 (hamo.recommend.normalize) — pipeline audit E02/E10."""

import numpy as np
import pandas as pd
import pytest

from hamo.models.taste import percentile_rows
from hamo.recommend.normalize import METHODS, normalize, normalize_list, normalize_rows
from hamo.recommend.ranker import percentile_rank


def _old_service_percentile_rank(values):
    """변경 전 ranker.percentile_rank 구현 그대로 (회귀 기준)."""
    idx = [i for i, v in enumerate(values) if v is not None]
    out = [None] * len(values)
    if not idx:
        return out
    s = pd.Series([values[i] for i in idx], dtype=float)
    if len(idx) == 1 or s.nunique() == 1:
        for i in idx:
            out[i] = 0.5
        return out
    ranks = s.rank(method="average")
    pct = (ranks - 1) / (len(idx) - 1)
    for i, p in zip(idx, pct):
        out[i] = float(p)
    return out


@pytest.mark.parametrize("seed", range(5))
def test_service_percentile_rank_unchanged(seed):
    rng = np.random.default_rng(seed)
    vals = [None if rng.random() < 0.2 else float(rng.integers(0, 6)) for _ in range(40)]
    assert percentile_rank(vals) == _old_service_percentile_rank(vals)


def test_offline_pct_n_matches_taste_percentile_rows():
    rng = np.random.default_rng(0)
    x = rng.random((4, 30)).astype(np.float32)
    x[x < 0.2] = np.nan
    x[1, :5] = 0.5                                   # 동점 포함
    a = percentile_rows(x)
    b = normalize_rows(x, "pct_n").astype(np.float32)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-7)


def test_definitions_and_ranges():
    v = [3.0, 1.0, 2.0, 2.0]                         # midrank: 4, 1, 2.5, 2.5
    assert np.allclose(normalize(v, "percentile_rank"), [1.0, 0.0, 0.5, 0.5])
    assert np.allclose(normalize(v, "pct_n"), [1.0, 0.25, 0.625, 0.625])
    assert np.allclose(normalize(v, "midrank"), [0.875, 0.125, 0.5, 0.5])
    assert np.allclose(normalize(v, "minmax"), [1.0, 0.0, 0.5, 0.5])
    z = normalize(v, "zscore")
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12
    assert np.allclose(normalize(v, "raw"), v)


@pytest.mark.parametrize("method", METHODS)
def test_single_and_constant(method):
    expect = {"raw": 7.0, "zscore": 0.0}.get(method, 0.5)
    assert normalize([7.0], method)[0] == expect
    out = normalize([7.0, 7.0, 7.0], method)
    assert np.all(out == expect)


@pytest.mark.parametrize("method", METHODS)
def test_nan_inf_none_are_missing_not_zero(method):
    out = normalize([1.0, np.nan, np.inf, -np.inf, None, 2.0, 0.0], method)
    assert np.isnan(out[[1, 2, 3, 4]]).all()
    assert np.isfinite(out[[0, 5, 6]]).all()
    assert normalize_list([None, None], method) == [None, None]


@pytest.mark.parametrize("method", ("percentile_rank", "pct_n", "midrank"))
def test_rank_methods_are_monotone_equivalent(method):
    """세 순위형은 같은 유효 집합에서 서로 1차 증가 변환 → 결합 점수도 1차 변환 (순위 동치).
    단 부동소수점 반올림 때문에 '정확한 동점'은 방식에 따라 갈릴 수 있다(감사 E02 에서 지표 영향 확인)."""
    rng = np.random.default_rng(1)
    s, p = rng.random(50), rng.random(50)
    base = 0.3 * normalize(p, "percentile_rank") + 0.7 * normalize(s, "percentile_rank")
    other = 0.3 * normalize(p, method) + 0.7 * normalize(s, method)
    a, b = np.polyfit(base, other, 1)
    assert a > 0 and np.allclose(other, a * base + b, atol=1e-12)


def test_artist_unit_invariant_to_duplicate_tracks():
    """아티스트 단위 정규화는 한 아티스트의 곡 수가 바뀌어도 아티스트 점수가 같다. 곡 단위는 달라진다."""
    S = {"A": 0.3, "B": 0.1, "C": 0.2, "D": 0.4}
    one = ["A", "B", "C", "D"]
    many = ["A"] * 8 + ["B", "C", "D"]
    a1 = normalize([S[a] for a in one], "percentile_rank", one)
    a2 = normalize([S[a] for a in many], "percentile_rank", many)
    for k in S:
        assert a1[one.index(k)] == a2[many.index(k)]
    t1 = normalize([S[a] for a in one], "percentile_rank")
    t2 = normalize([S[a] for a in many], "percentile_rank")
    assert t1[one.index("D")] == t2[many.index("D")] == 1.0
    assert t1[one.index("B")] != t2[many.index("B")] or t1[one.index("A")] != t2[many.index("A")]


def test_group_value_conflict_raises():
    with pytest.raises(ValueError):
        normalize([0.1, 0.2], "percentile_rank", ["A", "A"])


def test_group_missing_values_stay_missing():
    out = normalize([0.1, np.nan, 0.3], "percentile_rank", ["A", "A", "B"])
    assert out[0] == 0.0 and np.isnan(out[1]) and out[2] == 1.0


def test_unknown_method():
    with pytest.raises(ValueError):
        normalize([1.0], "rank")


def test_deterministic():
    rng = np.random.default_rng(3)
    x = rng.random(100)
    for m in METHODS:
        assert np.array_equal(normalize(x, m), normalize(x.copy(), m))
