"""신뢰도 기반 개인 취향 가중치 w (personal.mode: confidence, 3차 옵션 — 검증 데이터 없음, 기본 비활성).

w 는 '이 사용자의 취향 프로필을 얼마나 믿을지'를 점수 결합 비중으로 바꾼 것이다. 정확도 개선은 확인되지 않았다
(1차 E04-D: w_max=0.5 상한 +0.0011, CI 0 포함 / coverage 반영 방식은 키트에 coverage 가 없어 BLOCKED).

source (cfg["source"]):
- n            : base = n_valid / (n_valid + k)
- coverage     : base = coverage
- n_x_coverage : base = n_valid / (n_valid + k) × coverage
그 다음 w = min(base, w_max). coverage 가 coverage_floor 미만이면 w = 0 (status "coverage_below_floor").
coverage 가 필요한데 None 이면 값을 지어내지 않고 n 기반 w 로 돌아간다 (status "coverage_unavailable").
n_valid / n_total 로 coverage 를 계산해 채우지도 않는다 — coverage 는 프로필 생성 단계의 값만 쓴다.

계약 위반(유한하지 않음, n_valid < 0, n_valid > n_total, coverage 가 [0,1] 밖, 설정값 범위 밖)은 ValueError.
"""

from __future__ import annotations

import math

import numpy as np

SOURCES = ("n", "coverage", "n_x_coverage")
DEFAULT_CFG = {"source": "n_x_coverage", "k": 257, "coverage_floor": 0.0, "w_max": 0.5}


def _cfg(cfg: dict | None) -> dict:
    c = {**DEFAULT_CFG, **(cfg or {})}
    if c["source"] not in SOURCES:
        raise ValueError(f"confidence.source 는 {'|'.join(SOURCES)} 중 하나여야 합니다: {c['source']}")
    k, floor, wmax = float(c["k"]), float(c["coverage_floor"]), float(c["w_max"])
    if not (math.isfinite(k) and k > 0):
        raise ValueError(f"confidence.k 는 0 보다 큰 유한값이어야 합니다: {c['k']}")
    if not (math.isfinite(floor) and 0.0 <= floor <= 1.0):
        raise ValueError(f"confidence.coverage_floor 는 0~1 이어야 합니다: {c['coverage_floor']}")
    if not (math.isfinite(wmax) and 0.0 <= wmax <= 1.0):
        raise ValueError(f"confidence.w_max 는 0~1 이어야 합니다: {c['w_max']}")
    return {"source": c["source"], "k": k, "coverage_floor": floor, "w_max": wmax}


def confidence_weight(n_valid, n_total=None, coverage=None, cfg: dict | None = None) -> tuple[float, str, dict]:
    """반환: (w, status, detail). status: ok | coverage_unavailable | coverage_below_floor | n_zero."""
    c = _cfg(cfg)
    try:
        n = float(n_valid)
    except (TypeError, ValueError):
        raise ValueError(f"n_valid 는 수여야 합니다: {n_valid!r}") from None
    if not math.isfinite(n) or n < 0:
        raise ValueError(f"n_valid 는 0 이상의 유한값이어야 합니다: {n_valid}")
    if n_total is not None:
        t = float(n_total)
        if not math.isfinite(t) or t < 0:
            raise ValueError(f"n_total 은 0 이상의 유한값이어야 합니다: {n_total}")
        if n > t:
            raise ValueError(f"n_valid({n_valid}) 가 n_total({n_total}) 보다 큽니다")
    if coverage is not None:
        cv = float(coverage)
        if not (math.isfinite(cv) and 0.0 <= cv <= 1.0):
            raise ValueError(f"coverage 는 0~1 의 유한값이어야 합니다: {coverage}")
    else:
        cv = None
    detail = {"source": c["source"], "k": c["k"], "w_max": c["w_max"], "coverage_floor": c["coverage_floor"],
              "n_valid": n, "n_total": None if n_total is None else float(n_total), "coverage": cv}
    w_n = n / (n + c["k"])
    status = "ok"
    if c["source"] == "n":
        base = w_n
    elif cv is None:
        base, status = w_n, "coverage_unavailable"
    else:
        base = cv if c["source"] == "coverage" else w_n * cv
    detail["base"] = base
    if cv is not None and c["source"] != "n" and cv < c["coverage_floor"]:
        detail["w"] = 0.0
        return 0.0, "coverage_below_floor", detail
    if n == 0 and status == "ok":
        status = "n_zero"
    w = min(base, c["w_max"])
    detail["w"] = w
    return w, status, detail


def confidence_weight_array(n_valid, n_total=None, coverage=None, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """오프라인 키트용 벡터 버전. 반환: (w 배열, status 배열(str)).
    coverage 배열의 NaN 은 '없음' → 그 행만 n 기반 (coverage_unavailable). 그 밖의 계약 위반은 ValueError."""
    c = _cfg(cfg)
    n = np.asarray(n_valid, dtype=np.float64)
    if not np.all(np.isfinite(n)) or np.any(n < 0):
        raise ValueError("n_valid 에 음수 또는 유한하지 않은 값이 있습니다")
    if n_total is not None:
        t = np.asarray(n_total, dtype=np.float64)
        if t.shape != n.shape:
            raise ValueError("n_total 길이가 n_valid 와 다릅니다")
        if not np.all(np.isfinite(t)) or np.any(n > t):
            raise ValueError("n_total 이 유한하지 않거나 n_valid > n_total 인 행이 있습니다")
    if coverage is None:
        cv = np.full(n.shape, np.nan)
    else:
        cv = np.asarray(coverage, dtype=np.float64)
        if cv.shape != n.shape:
            raise ValueError("coverage 길이가 n_valid 와 다릅니다")
        if np.any(np.isinf(cv)) or np.any((cv < 0) | (cv > 1)):
            raise ValueError("coverage 는 0~1 이어야 합니다 (없음은 NaN)")
    w_n = n / (n + c["k"])
    has = ~np.isnan(cv)
    status = np.full(n.shape, "ok", dtype=object)
    if c["source"] == "n":
        base = w_n
    else:
        base = np.where(has, cv if c["source"] == "coverage" else w_n * np.nan_to_num(cv), w_n)
        status[~has] = "coverage_unavailable"
    w = np.minimum(base, c["w_max"])
    status[(status == "ok") & (n == 0)] = "n_zero"
    if c["source"] != "n":
        below = has & (np.nan_to_num(cv) < c["coverage_floor"])
        w = np.where(below, 0.0, w)
        status[below] = "coverage_below_floor"
    return w, status.astype(str)
