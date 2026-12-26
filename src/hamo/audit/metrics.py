"""오프라인 랭킹 지표 (사용자별 값 보존) 와 paired bootstrap.

정의는 W4(taste.ranking_metrics, kit_lib.ranking_metrics)와 같다.
- Recall@K = |topK ∩ rel| / |rel|,  Hit@K = 1[|topK ∩ rel| > 0],
  NDCG@K = Σ_{rank r ≤ K} 1[item ∈ rel] / log2(r+1)  ÷  Σ_{r ≤ min(|rel|, K)} 1/log2(r+1).
- 정답이 없는 사용자는 평균에서 뺀다(users 에 남은 수, excluded 에 뺀 수).
- 점수 NaN/-inf 는 후보 아님.

동점 처리(tie):
- "legacy": 기존 구현 그대로 — argpartition(-s, K) 후 argsort(-s[top]) (numpy 기본 정렬, 동점 순서는 구현 의존).
  유효 후보가 K 보다 적으면 -inf(후보 아님) 항목이 topK 에 섞일 수 있다(지표에는 영향 없음: 후보 아님은 정답이 아님).
- "stable": 점수 내림차순, 동점은 후보 열 번호 오름차순(결정적). 후보 아님은 topK 에서 뺀다.
"""

from __future__ import annotations

import numpy as np

KS_DEFAULT = (10, 20, 50)


def _disc(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, k + 2))


def topk_legacy(s: np.ndarray, k: int) -> np.ndarray:
    """기존 구현(kit_lib/taste.ranking_metrics)과 같은 top-K 열 번호. s 는 NaN 을 -inf 로 바꾼 배열."""
    top = np.argpartition(-s, k)[:k] if len(s) > k else np.arange(len(s))
    return top[np.argsort(-s[top])]


def topk_stable(s: np.ndarray, k: int) -> np.ndarray:
    """점수 내림차순, 동점은 열 번호 오름차순. 유한한 점수만."""
    ok = np.flatnonzero(np.isfinite(s))
    order = ok[np.lexsort((ok, -s[ok]))]
    return order[:k]


def per_user_metrics(scores: np.ndarray, relevant: list[set[int]], ks=KS_DEFAULT, tie: str = "legacy") -> dict:
    """사용자별 지표 배열. 반환: {"rows": 평가된 사용자 행 번호, "excluded_no_relevant": 수,
    "ndcg@K"/"recall@K"/"hit@K": 배열, "n_valid_candidates": 배열, "short_lists": K 보다 유효 후보가 적은 사용자 수}."""
    if tie not in ("legacy", "stable"):
        raise ValueError(tie)
    ks = tuple(sorted(ks))
    rows, nvalid = [], []
    vals = {f"{m}@{k}": [] for k in ks for m in ("ndcg", "recall", "hit")}
    for i, rel in enumerate(relevant):
        if not rel:
            continue
        s = np.where(np.isfinite(scores[i]), scores[i], -np.inf).astype(np.float64)
        nv = int(np.isfinite(scores[i]).sum())
        rows.append(i)
        nvalid.append(nv)
        if tie == "stable":
            full = topk_stable(s, max(ks))
        for k in ks:
            top = topk_legacy(s, k) if tie == "legacy" else full[:k]
            gains = np.fromiter((1.0 if j in rel else 0.0 for j in top), float, len(top))   # stable 은 유한 후보만 top 에 있음
            d = _disc(k)[:len(top)]
            hits = gains.sum()
            vals[f"recall@{k}"].append(hits / len(rel))
            vals[f"hit@{k}"].append(float(hits > 0))
            vals[f"ndcg@{k}"].append(float((gains * d).sum() / _disc(k)[:min(len(rel), k)].sum()))
    out = {key: np.asarray(v, dtype=np.float64) for key, v in vals.items()}
    out["rows"] = np.asarray(rows, dtype=np.int64)
    out["n_valid_candidates"] = np.asarray(nvalid, dtype=np.int64)
    out["excluded_no_relevant"] = int(len(relevant) - len(rows))
    out["short_lists"] = int(sum(n < max(ks) for n in nvalid))
    return out


def summarize(pu: dict, rows_subset: np.ndarray | None = None) -> dict:
    """사용자별 배열 → 평균(반올림 없음). rows_subset 이 있으면 그 사용자 행만."""
    sel = np.ones(len(pu["rows"]), dtype=bool) if rows_subset is None else np.isin(pu["rows"], rows_subset)
    out = {"users": int(sel.sum())}
    for key, v in pu.items():
        if "@" in key:
            out[key] = float(v[sel].mean()) if sel.any() else None
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42, ci: float = 0.95) -> dict:
    """같은 사용자 순서의 지표 배열 a(비교 모델), b(기준). 차이 = a - b 의 평균에 대한 사용자 재표본 신뢰구간."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap 은 같은 사용자 집합이 필요합니다")
    d = a - b
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(n_boot)
    for s in range(0, n_boot, 500):                    # 메모리 제한: 500회씩
        m = min(500, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        means[s:s + m] = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"n_users": int(n), "n_boot": int(n_boot), "seed": int(seed),
            "mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(d.mean()),
            "median_diff": float(np.median(d)), "median_a_minus_median_b": float(np.median(a) - np.median(b)),
            "ci_low": float(lo), "ci_high": float(hi), "ci_includes_zero": bool(lo <= 0 <= hi),
            "share_better": float((d > 0).mean()), "share_same": float((d == 0).mean()), "share_worse": float((d < 0).mean())}


# ---------------------------------------------------------------- 3차 추가 (기존 함수 동작은 바꾸지 않음)
# - 임의 K / 사용자별 K(예: 플레이리스트 길이) 지표, 단일 목록 지표
# - 다양성(서로 다른 아티스트 수, 최다 아티스트 비중, 노출 Gini), 결측 노출률, 새 아티스트 비율
# - 시간·메모리 측정 도우미

def ranked_list_metrics(ranked: list, relevant: set, k: int | None = None) -> dict | None:
    """정렬된 목록 하나(곡 ID 또는 아티스트 ID)의 지표. k=None 이면 목록 길이(예: 플레이리스트 길이)를 K 로 쓴다.
    NDCG 분모는 min(|rel|, K) 개의 이상적 순위. 정답이 없으면 None (평균에서 빼야 함)."""
    if not relevant:
        return None
    K = len(ranked) if k is None else int(k)
    if K <= 0:
        return {"k": 0, "hits": 0, "recall": 0.0, "hit": 0.0, "ndcg": 0.0, "precision": None}
    top = list(ranked[:K])
    gains = np.fromiter((1.0 if x in relevant else 0.0 for x in top), float, len(top))
    d = _disc(K)
    hits = float(gains.sum())
    return {"k": K, "hits": int(hits), "recall": hits / len(relevant), "hit": float(hits > 0),
            "ndcg": float((gains * d[:len(top)]).sum() / d[:min(len(relevant), K)].sum()),
            "precision": hits / len(top) if top else None}


def per_user_metrics_at(scores: np.ndarray, relevant: list[set[int]], k_per_user, tie: str = "stable") -> dict:
    """사용자별 K(정수 하나 또는 사용자 수 길이의 배열, 예: 플레이리스트 길이) 지표 배열.
    K<=0 인 사용자는 제외(excluded_k_zero). 정의는 per_user_metrics 와 같다(같은 K 면 같은 값)."""
    if tie not in ("legacy", "stable"):
        raise ValueError(tie)
    nu = scores.shape[0]
    kv = np.broadcast_to(np.asarray(k_per_user, dtype=np.int64), (nu,))
    rows, ks, out = [], [], {"ndcg": [], "recall": [], "hit": []}
    excluded_k = 0
    for i, rel in enumerate(relevant):
        if not rel:
            continue
        k = int(kv[i])
        if k <= 0:
            excluded_k += 1
            continue
        s = np.where(np.isfinite(scores[i]), scores[i], -np.inf).astype(np.float64)
        top = topk_legacy(s, k) if tie == "legacy" else topk_stable(s, k)
        m = ranked_list_metrics(top.tolist(), rel, k)
        rows.append(i)
        ks.append(k)
        for key in out:
            out[key].append(m[key])
    res = {f"{key}@K": np.asarray(v, dtype=np.float64) for key, v in out.items()}
    res["rows"] = np.asarray(rows, dtype=np.int64)
    res["k"] = np.asarray(ks, dtype=np.int64)
    res["excluded_no_relevant"] = int(sum(not r for r in relevant))
    res["excluded_k_zero"] = int(excluded_k)
    return res


def gini(counts) -> float | None:
    """노출 횟수의 Gini 계수 (0 = 균등, 1 에 가까울수록 소수 집중). 값이 없거나 합이 0 이면 None."""
    x = np.sort(np.asarray(list(counts), dtype=np.float64))
    if x.size == 0 or x.sum() <= 0:
        return None
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def artist_diversity(artists: list) -> dict:
    """목록 하나(곡마다 아티스트 키)의 다양성: 서로 다른 아티스트 수, 최다 아티스트 비중, 아티스트 노출 Gini."""
    n = len(artists)
    if n == 0:
        return {"n_items": 0, "distinct_artists": 0, "distinct_share": None, "max_artist_share": None, "gini_exposure": None}
    vals, cnt = np.unique(np.asarray(artists, dtype=object).astype(str), return_counts=True)
    return {"n_items": n, "distinct_artists": int(len(vals)), "distinct_share": len(vals) / n,
            "max_artist_share": float(cnt.max() / n), "gini_exposure": gini(cnt)}


def exposure_gini(lists: list[list]) -> float | None:
    """여러 목록(사용자·요청별)을 합친 아티스트 노출 집중도 (전체 노출 횟수의 Gini). 노출된 아티스트만 센다."""
    from collections import Counter
    c = Counter(a for lst in lists for a in lst)
    return gini(c.values())


def missing_exposure(top_missing, pool_missing) -> dict:
    """결측(예: P 없음) 노출률. top_missing: 상위 k(또는 플레이리스트) 항목의 결측 여부, pool_missing: 후보 전체.
    ratio = top 결측 비율 / 후보 결측 비율 (1 = 후보 비율만큼 노출, <1 과소, >1 과대). 후보 결측 0 이면 ratio None."""
    t = np.asarray(top_missing, dtype=bool)
    p = np.asarray(pool_missing, dtype=bool)
    ts = float(t.mean()) if t.size else None
    ps = float(p.mean()) if p.size else None
    return {"top_n": int(t.size), "pool_n": int(p.size), "top_share": ts, "pool_share": ps,
            "ratio": (ts / ps) if (ts is not None and ps) else None}


def new_artist_ratio(artists: list, known_artists: set | None) -> float | None:
    """목록 곡 중 사용자가 이전에 듣지 않은 아티스트 곡의 비율. 들은 아티스트 정보가 없으면 None (새것으로 단정 금지)."""
    if known_artists is None or not artists:
        return None
    return float(np.mean([a not in known_artists for a in artists]))


def known_share(keys: list, known: set | None) -> float | None:
    """목록 항목 중 known 에 있는 비율. known 정보가 없으면 None."""
    if known is None or not keys:
        return None
    return float(np.mean([k in known for k in keys]))


def peak_memory_mb() -> float | None:
    """프로세스 최대 작업 집합(MB, 단조 증가). Windows 는 K32GetProcessMemoryInfo, 그 밖은 resource. 실패 시 None."""
    try:
        import ctypes
        import sys
        if sys.platform == "win32":
            class PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = ctypes.c_void_p
            f = k.K32GetProcessMemoryInfo
            f.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
            f(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return round(c.PeakWorkingSetSize / 2**20, 1)
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


class Timer:
    """단계별 경과 시간(초)과 tracemalloc 최대 할당(MB, 선택)을 잰다.

        with Timer(trace_memory=True) as t:
            ...
        t.sec, t.peak_mb
    tracemalloc 는 이미 켜져 있으면 건드리지 않고 peak 만 다시 잰다(중첩 사용 시 바깥 값은 근사)."""

    def __init__(self, trace_memory: bool = False):
        self.trace_memory = trace_memory
        self.sec: float | None = None
        self.peak_mb: float | None = None
        self.laps: dict[str, float] = {}

    def __enter__(self):
        import time
        import tracemalloc
        self._started_tm = False
        if self.trace_memory:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self._started_tm = True
            tracemalloc.reset_peak()
        self._t0 = self._last = time.perf_counter()
        return self

    def lap(self, name: str) -> float:
        import time
        t = time.perf_counter()
        self.laps[name] = t - self._last
        self._last = t
        return self.laps[name]

    def __exit__(self, *exc):
        import time
        import tracemalloc
        self.sec = time.perf_counter() - self._t0
        if self.trace_memory and tracemalloc.is_tracing():
            self.peak_mb = round(tracemalloc.get_traced_memory()[1] / 2**20, 3)
            if self._started_tm:
                tracemalloc.stop()
        return False
