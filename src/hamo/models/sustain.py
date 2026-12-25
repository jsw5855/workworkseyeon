"""개별 발견 지속성 예측 p_sustain (로드맵 §4.1, F06) 과 평가 지표.

피처는 모두 초기 관찰(t0+0~6) 종료 시점 이전 정보다. 식별자(user_id, artist_key)는 입력하지 않는다.
계수는 연관성이며 인과효과가 아니다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = {
    "log_init_listens": lambda d: np.log1p(d["init_listens"]),
    "init_days": lambda d: d["init_days"].astype(float),
    "log_day0_listens": lambda d: np.log1p(d["day0_listens"]),
    "log_prior_active_180": lambda d: np.log1p(d["prior_active_180"]),
    "log_prior_new_90": lambda d: np.log1p(d["prior_new_90"]),
    "log_asof_pop": lambda d: np.log1p(d["asof_pop"]),
}

MODELS = {
    "B1_init_listens": ["log_init_listens"],
    "B2_init_days": ["init_days"],
    "B3_asof_pop": ["log_asof_pop"],
    "M1_logit": list(FEATURES),
}


def make_x(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.column_stack([FEATURES[c](df).to_numpy(float) for c in cols])


def fit_logit(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(x, y, logisticregression__sample_weight=w)
    return model


def coefficients(model, cols: list[str]) -> dict[str, float]:
    lr = model.named_steps["logisticregression"]
    out = {c: round(float(v), 4) for c, v in zip(cols, lr.coef_[0])}
    out["(intercept)"] = round(float(lr.intercept_[0]), 4)
    return out


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n = len(y)
    pos = float(y.mean()) if n else float("nan")
    order = np.argsort(-p, kind="stable")
    top = order[: max(1, n // 10)]
    out = {
        "n": int(n),
        "positive_rate": round(pos, 4),
        "mean_pred": round(float(p.mean()), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "top_decile_lift": round(float(y[top].mean() / pos), 3) if pos > 0 else None,
    }
    if 0 < y.sum() < n:
        out["auc"] = round(float(roc_auc_score(y, p)), 4)
        out["ap"] = round(float(average_precision_score(y, p)), 4)
    return out


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """예측값 분위 구간별 평균 예측 vs 실제 양성률."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    g = df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), pos_rate=("y", "mean")).reset_index()
    return [{k: (round(float(v), 4) if k != "bin" and k != "n" else int(v)) for k, v in r.items()}
            for r in g.to_dict("records")]


def user_bootstrap_auc(y: np.ndarray, p: np.ndarray, users: np.ndarray, reps: int = 200, seed: int = 0) -> list[float]:
    """사용자 단위 군집 부트스트랩 95% 구간 (같은 사용자 쌍의 의존성 반영)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(users)
    idx_by_user = pd.Series(np.arange(len(y))).groupby(codes).apply(np.asarray).to_list()
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_user[i] for i in pick])
        yy = y[idx]
        if 0 < yy.sum() < len(yy):
            vals.append(roc_auc_score(yy, p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]
