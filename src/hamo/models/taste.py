"""W4: 사용자 취향 프로필(P), 들은 곡 목록, 가변 가중치 w 실험.

- 프로필 벡터 = Σ_a log1p(사용자가 a 를 들은 날 수) · v_a  (v_a: W3 TF-IDF 아티스트 벡터, L2=1), 다시 L2 정규화.
  기준 시점(as_of) **이전** 청취만 쓴다(누수 방지). 비정상 사용자 상한은 P 에 적용하지 않는다(I08 c).
- n_valid_artist_days (W01) = 태그 벡터가 있는 아티스트의 (아티스트, 날) 수. coverage = 그 비율.
- P(u, a) = cos(profile_u, v_a). 프로필이 없거나 영벡터면 null.
- w = n / (n + k). k 후보는 n 분포의 25/50/75% 분위수 (W02).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse


def user_artist_days(con: duckdb.DuckDBPyConnection, events: Path, as_of: str) -> pd.DataFrame:
    """as_of(미포함) 이전 (user, artist) 별 청취 날 수."""
    return con.execute(f"""
        SELECT user_id, artist_key, count(DISTINCT day_utc)::INT AS days
        FROM read_parquet('{events.as_posix()}')
        WHERE day_utc < DATE '{as_of}'
        GROUP BY ALL
    """).df()


def artist_matrix(vectors: pd.DataFrame, vocab: list[str]) -> tuple[sparse.csr_matrix, dict[str, int]]:
    pos = {t: i for i, t in enumerate(vocab)}
    v = vectors[vectors.tag.isin(pos)]
    akeys = sorted(v.artist_key.unique())
    arow = {a: i for i, a in enumerate(akeys)}
    m = sparse.csr_matrix((v.weight.to_numpy(np.float32), (v.artist_key.map(arow).to_numpy(), v.tag.map(pos).to_numpy())),
                          shape=(len(akeys), len(vocab)))
    return m, arow


def build_profiles(uad: pd.DataFrame, amat: sparse.csr_matrix, arow: dict[str, int]) -> tuple[list[str], np.ndarray, pd.DataFrame]:
    """반환: users, U(len(users) x V, L2 정규화, 프로필 없는 행은 0), stats(user_id, n_valid_artist_days, coverage, n_artist_days)."""
    uad = uad.copy()
    tot = uad.groupby("user_id").days.sum().rename("n_artist_days")
    has = uad[uad.artist_key.isin(arow)].copy()
    users = sorted(uad.user_id.unique())
    urow = {u: i for i, u in enumerate(users)}
    w = sparse.csr_matrix((np.log1p(has.days.to_numpy(np.float32)),
                           (has.user_id.map(urow).to_numpy(), has.artist_key.map(arow).to_numpy())),
                          shape=(len(users), amat.shape[0]))
    U = np.asarray((w @ amat).todense(), dtype=np.float32)
    norm = np.linalg.norm(U, axis=1, keepdims=True)
    U = np.divide(U, norm, out=np.zeros_like(U), where=norm > 0)
    nvalid = has.groupby("user_id").days.sum().rename("n_valid_artist_days")
    st = pd.DataFrame({"user_id": users}).merge(nvalid, on="user_id", how="left").merge(tot, on="user_id", how="left")
    st["n_valid_artist_days"] = st["n_valid_artist_days"].fillna(0).astype(int)
    st["coverage"] = st["n_valid_artist_days"] / st["n_artist_days"]
    return users, U, st


def percentile_rows(x: np.ndarray) -> np.ndarray:
    """행별 백분위 순위 (0~1, 큰 값이 1). NaN 은 NaN 유지."""
    out = np.full(x.shape, np.nan, dtype=np.float32)
    for i in range(x.shape[0]):
        row = x[i]
        ok = ~np.isnan(row)
        r = pd.Series(row[ok]).rank(pct=True, method="average").to_numpy()
        out[i, ok] = r
    return out


def ranking_metrics(scores: np.ndarray, relevant: list[set[int]], k: int) -> dict:
    """scores: users x items (NaN/-inf = 후보 아님). relevant: 각 사용자 정답 열 인덱스."""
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
        ideal = disc[:min(len(rel), k)].sum()
        ndcg.append(float((gains * disc).sum() / ideal))
    return {"users": len(rec), f"recall@{k}": round(float(np.mean(rec)), 4), f"ndcg@{k}": round(float(np.mean(ndcg)), 4),
            f"hit@{k}": round(float(np.mean(hit)), 4)}
