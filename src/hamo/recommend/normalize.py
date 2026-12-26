"""점수 정규화 공통 함수 (오프라인 실험·서비스 랭커 공용, 결정 R02 / pipeline audit E02).

모든 함수는 1차원 배열을 받아 같은 길이의 float64 배열을 돌려준다.
- 결측: NaN·±inf·None 은 '값 없음'으로 보고 결과도 NaN. 0 으로 바꾸지 않는다(0 은 실제 유사도일 수 있음).
- 유효 값이 1개뿐이거나 모두 같으면 순위형·min-max 는 0.5, z-score 는 0 (정보 없음 = 가운데).
- groups 를 주면 '고유 그룹(예: artist_key) 단위'로 정규화한 뒤 각 원소에 그 그룹 값을 돌려준다.
  곡 후보에 한 아티스트의 곡이 여러 개 있어도 아티스트 점수의 분포가 바뀌지 않게 하려는 용도다.
  같은 그룹 안에서 원래 값이 다르면 ValueError (아티스트 단위 점수라는 전제가 깨진 것).

방법(method):
- percentile_rank : (midrank - 1) / (N - 1)  → [0, 1].  서비스 랭커(ranker.percentile_rank)의 기존 정의.
- pct_n           : midrank / N              → (0, 1].  오프라인 W4(taste.percentile_rows, kit_lib)의 기존 정의.
- midrank         : (midrank - 0.5) / N      → (0, 1).  양 끝이 대칭인 공통 후보(Hazen).
- raw             : 값 그대로.
- minmax          : (x - min) / (max - min).
- zscore          : (x - mean) / std (모집단 표준편차).
세 순위형은 유효 값 집합이 같으면 서로 증가하는 1차 변환이라, S 와 P 의 유효 집합이 같을 때 결합 순위가 같다.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

METHODS = ("percentile_rank", "pct_n", "midrank", "raw", "minmax", "zscore")
RANK_METHODS = ("percentile_rank", "pct_n", "midrank")


def _as_float(values) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype.kind == "f":
        x = values.astype(np.float64, copy=True)
    else:
        x = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
    x[~np.isfinite(x)] = np.nan
    return x


def _normalize_valid(v: np.ndarray, method: str) -> np.ndarray:
    n = len(v)
    if method == "raw":
        return v.copy()
    if method in RANK_METHODS:
        if n == 1 or np.all(v == v[0]):
            return np.full(n, 0.5)
        r = pd.Series(v).rank(method="average").to_numpy()
        if method == "percentile_rank":
            return (r - 1) / (n - 1)
        if method == "pct_n":
            return r / n
        return (r - 0.5) / n
    if method == "minmax":
        lo, hi = v.min(), v.max()
        return np.full(n, 0.5) if hi == lo else (v - lo) / (hi - lo)
    if method == "zscore":
        sd = v.std()
        return np.zeros(n) if sd == 0 else (v - v.mean()) / sd
    raise ValueError(f"알 수 없는 정규화 방법: {method} (가능: {METHODS})")


def normalize(values, method: str = "percentile_rank", groups: Sequence | None = None) -> np.ndarray:
    """1차원 점수 정규화. 결측(NaN/inf/None)은 NaN 으로 남는다. groups 가 있으면 그룹 단위로 정규화."""
    if method not in METHODS:
        raise ValueError(f"알 수 없는 정규화 방법: {method} (가능: {METHODS})")
    x = _as_float(values)
    out = np.full(len(x), np.nan)
    if groups is None:
        ok = ~np.isnan(x)
        if ok.any():
            out[ok] = _normalize_valid(x[ok], method)
        return out
    if len(groups) != len(x):
        raise ValueError("groups 길이가 values 와 다릅니다")
    codes, uniq = pd.factorize(pd.Series(list(groups), dtype=object), use_na_sentinel=False)
    gval = np.full(len(uniq), np.nan)
    seen = np.zeros(len(uniq), dtype=bool)
    for i, c in enumerate(codes):
        if np.isnan(x[i]):
            continue
        if seen[c] and gval[c] != x[i]:
            raise ValueError(f"그룹 {uniq[c]!r} 안의 값이 서로 다릅니다 ({gval[c]} vs {x[i]})")
        gval[c], seen[c] = x[i], True
    gnorm = normalize(gval, method)
    out = gnorm[codes]
    out[np.isnan(x)] = np.nan
    return out


def normalize_list(values: Sequence[float | None], method: str = "percentile_rank",
                   groups: Sequence | None = None) -> list[float | None]:
    """list 입·출력 버전 (결측은 None). 서비스 랭커용."""
    arr = normalize(values, method, groups)
    return [None if np.isnan(v) else float(v) for v in arr]


def normalize_rows(x: np.ndarray, method: str) -> np.ndarray:
    """2차원(사용자 x 후보) 행별 정규화. NaN 은 후보 아님/결측."""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = normalize(x[i], method)
    return out
