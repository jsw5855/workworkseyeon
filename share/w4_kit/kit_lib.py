"""HAMO W4 가중치 실험 키트 — 로더·점수 결합·평가 함수 (numpy, pandas 만 필요).

    import kit_lib as kl
    g = kl.load("valid")                       # 또는 "test"
    R = kl.combine(g, w=0.5)                   # R = w·P* + (1−w)·S*
    kl.evaluate(R, g)                          # NDCG@50, Recall@50, Hit@50

원 실험(scripts/run_w4.py evaluate)과 같은 정의를 쓴다. 이 함수로 fixed_w0.5 를 돌리면
docs/w4_results.md 표 값이 그대로 나와야 한다(README 의 검증 표 참고).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
K_TOP = 50


class Group(dict):
    """한 사용자 그룹(valid/test)의 실험 재료. 속성으로도 접근 가능."""

    __getattr__ = dict.__getitem__


def _csr_to_sets(indptr: np.ndarray, indices: np.ndarray) -> list[set[int]]:
    return [set(indices[indptr[i]:indptr[i + 1]].tolist()) for i in range(len(indptr) - 1)]


def load(group: str = "valid", root: Path | str = HERE) -> Group:
    """group: 'valid'(설정 비교·선택용) 또는 'test'(최종 한 번 보고용)."""
    root = Path(root)
    z = dict(np.load(root / f"{group}.npz"))
    parts = sorted(root.glob(f"{group}_P*.npz"))      # P 는 업로드 한도 때문에 행 기준으로 나눠 저장
    if not parts:
        raise FileNotFoundError(f"{group}_P1.npz 등 P 파일이 없습니다: {root}")
    z["P"] = np.concatenate([np.load(p)["P"] for p in parts], axis=0)
    users = pd.read_parquet(root / "users.parquet")
    users = users[users.group == group].sort_values("row").reset_index(drop=True)
    cands = pd.read_parquet(root / "candidates.parquet").sort_values("col").reset_index(drop=True)
    known = _csr_to_sets(z["known_indptr"], z["known_indices"])
    mask = np.zeros(z["P"].shape, dtype=bool)
    for i, s in enumerate(known):
        if s:
            mask[i, list(s)] = True
    return Group(
        name=group,
        users=users,                       # user(가명), n_valid_artist_days, has_profile
        candidates=cands,                  # col, artist_key, artist_name, S_a, pop_users
        P=z["P"],                          # users x 후보, 취향 코사인 (프로필 없으면 NaN)
        S=z["S"],                          # 후보별 S_a (모든 사용자 공통)
        POP=z["POP"],                      # 후보별 기준 시점 전 청취자 수
        mask=mask,                         # True = 기준 시점 전에 이미 들은 아티스트 → 후보 아님
        n=users.n_valid_artist_days.to_numpy(float),
        has_p=users.has_profile.to_numpy(bool),
        rel_sustained=_csr_to_sets(z["sus_indptr"], z["sus_indices"]),     # 새로 발견 + 31~120일에도 들음 (y=1)
        rel_discovered=_csr_to_sets(z["disc_indptr"], z["disc_indices"]),  # 새로 발견한 모든 아티스트
    )


def percentile_rows(x: np.ndarray) -> np.ndarray:
    """행별 백분위 순위(0~1, 큰 값이 1). NaN 은 NaN 유지."""
    out = np.full(x.shape, np.nan, dtype=np.float32)
    for i in range(x.shape[0]):
        row = x[i]
        ok = ~np.isnan(row)
        out[i, ok] = pd.Series(row[ok]).rank(pct=True, method="average").to_numpy()
    return out


def matrices(g: Group, norm: str = "pct") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """마스크를 적용한 (S, P, POP) 행렬. norm='pct' 면 사용자별 백분위, 'raw' 면 원값."""
    key = f"_cache_{norm}"
    if key not in g:
        nu = len(g.users)
        S = np.tile(g.S.astype(np.float32), (nu, 1))
        P = g.P.astype(np.float32).copy()
        POP = np.tile(g.POP.astype(np.float32), (nu, 1))
        for M in (S, P, POP):
            M[g.mask] = np.nan
        if norm == "pct":
            S, P, POP = percentile_rows(S), percentile_rows(P), percentile_rows(POP)
        g[key] = (S, P, POP)
    return g[key]


def combine(g: Group, w: float | np.ndarray | None = None, k: float | None = None, norm: str = "pct") -> np.ndarray:
    """R = w·P + (1−w)·S. w 를 직접 주거나(고정), k 를 주면 사용자별 w = n/(n+k)(가변).
    w 는 사용자 수 길이의 배열도 된다. 프로필 없는 사용자는 w=0 (S 만)."""
    S, P, _ = matrices(g, norm)
    if w is None and k is None:
        raise ValueError("w 또는 k 중 하나를 주세요")
    wv = np.broadcast_to(np.asarray(w, float), (len(g.users),)).copy() if w is not None else g.n / (g.n + k)
    wv = np.where(g.has_p, wv, 0.0)[:, None]
    R = wv * np.nan_to_num(P, nan=0.0) + (1 - wv) * S
    R[np.isnan(S)] = np.nan
    return R


def baseline(g: Group, kind: str, norm: str = "pct") -> np.ndarray:
    """kind: 'popularity' | 'S_only' | 'P_only' (프로필 없으면 S 로 대체)."""
    S, P, POP = matrices(g, norm)
    return {"popularity": POP, "S_only": S, "P_only": np.where(np.isnan(P), S, P)}[kind]


def ranking_metrics(scores: np.ndarray, relevant: list[set[int]], k: int = K_TOP) -> dict:
    """scores: users x 후보 (NaN = 후보 아님). relevant: 사용자별 정답 열 인덱스."""
    rec, ndcg, hit = [], [], []
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    for i, rel in enumerate(relevant):
        if not rel:
            continue
        s = np.where(np.isnan(scores[i]), -np.inf, scores[i])
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top])]
        gains = np.array([1.0 if j in rel else 0.0 for j in top])
        rec.append(gains.sum() / len(rel))
        hit.append(float(gains.sum() > 0))
        ndcg.append(float((gains * disc).sum() / disc[:min(len(rel), k)].sum()))
    return {"users": len(rec), f"recall@{k}": round(float(np.mean(rec)), 4),
            f"ndcg@{k}": round(float(np.mean(ndcg)), 4), f"hit@{k}": round(float(np.mean(hit)), 4)}


def evaluate(R: np.ndarray, g: Group, k: int = K_TOP) -> dict:
    """지속 발견(주 지표)과 전체 발견 두 기준으로 평가."""
    return {"sustained": ranking_metrics(R, g.rel_sustained, k), "discovered": ranking_metrics(R, g.rel_discovered, k)}


def table(results: dict[str, dict], k: int = K_TOP) -> pd.DataFrame:
    """{이름: evaluate 결과} → 비교표."""
    rows = []
    for name, r in results.items():
        rows.append({"설정": name, f"지속 NDCG@{k}": r["sustained"][f"ndcg@{k}"], f"지속 Recall@{k}": r["sustained"][f"recall@{k}"],
                     f"발견 NDCG@{k}": r["discovered"][f"ndcg@{k}"]})
    return pd.DataFrame(rows).set_index("설정")
