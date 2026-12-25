"""전체 아티스트 지속률 S_a (로드맵 §4.2) + 사용자별 기여 상한 (decision_log I08).

S_a = (k_eff + alpha * mu) / (n_eff + alpha)
  n_eff = Σ w_u (해당 아티스트 유효 라벨 쌍), k_eff = Σ w_u * y
  w_u = min(1, C / m_u), m_u = 사용자 u 의 유효 라벨 쌍 수, C = 일반 사용자 m_u 의 분위수
  mu = Σ w y / Σ w (같은 학습 쌍)
원래 n_raw, k_raw 도 보존한다. S_a 는 아티스트 수준 근거이며 곡별 확률·인기도·품질이 아니다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cap_weights(user_ids: pd.Series, normal_users: set[str] | None, quantile: float) -> tuple[pd.Series, float]:
    """쌍 단위 가중치(같은 사용자 쌍은 같은 값)와 C 를 반환."""
    m = user_ids.value_counts()
    base = m[m.index.isin(normal_users)] if normal_users is not None else m
    if base.empty:
        base = m
    c = float(np.quantile(base.to_numpy(), quantile))
    w_user = np.minimum(1.0, c / m.astype(float))
    return user_ids.map(w_user).astype(float), c


def compute_prior(df: pd.DataFrame, alpha: float, weight: pd.Series | None = None) -> tuple[pd.DataFrame, float]:
    """df: artist_key, y (0/1) 인 유효 라벨 쌍. 반환: (artist 별 prior, mu)."""
    w = weight if weight is not None else pd.Series(1.0, index=df.index)
    tmp = pd.DataFrame({"artist_key": df["artist_key"].to_numpy(), "y": df["y"].to_numpy(float),
                        "w": w.to_numpy(float)})
    tmp["wy"] = tmp["w"] * tmp["y"]
    mu = float(tmp["wy"].sum() / tmp["w"].sum())
    g = tmp.groupby("artist_key", sort=False).agg(n_raw=("y", "size"), k_raw=("y", "sum"),
                                                  n_eff=("w", "sum"), k_eff=("wy", "sum")).reset_index()
    g["k_raw"] = g["k_raw"].astype(int)
    g["S_a"] = (g["k_eff"] + alpha * mu) / (g["n_eff"] + alpha)
    return g, mu


def lookup(prior: pd.DataFrame, artists: pd.Series, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """아티스트별 S_a. 학습에 없는 아티스트는 mu 와 status 'unobserved'."""
    s = prior.set_index("artist_key")["S_a"]
    vals = artists.map(s)
    status = np.where(vals.isna(), "unobserved", "observed")
    return vals.fillna(mu).to_numpy(float), status
