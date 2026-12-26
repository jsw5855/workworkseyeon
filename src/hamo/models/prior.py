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


# =====================================================================================
# 3차 감사(E3) 추가: 축소식 단일 정의, 평가용 prior 입력 계약, α 격자 S 표, 구조 안정성,
# W2 확률 평가 / W4 랭킹 입력 진입점. 위의 compute_prior·cap_weights·lookup 은 그대로 둔다
# (scripts/run_w2.py 가 직접 import).
# =====================================================================================

# 기존 격자(configs/default.yaml prior.alpha_grid: 5, 20, 50, 100) + 확장 후보 (P01: LB 는 격자 끝 α=100 선택)
ALPHA_GRID_AUDIT: tuple[int, ...] = (5, 20, 50, 100, 200, 500, 1000, 2000)
EVAL_VERSION_PREFIX = "eval_train_users"
FULL_VERSION_PREFIX = "full_all_labeled"
PRIOR_REQUIRED = ("artist_key", "n_eff", "k_eff", "global_mu")


class PriorContractError(ValueError):
    """평가용 prior 입력 계약 위반."""


def shrink(k_eff, n_eff, mu: float, alpha: float) -> np.ndarray:
    """S_a = (k_eff + α·μ) / (n_eff + α). compute_prior 의 S_a 식과 같은 계산 순서다.

    k_eff, n_eff 는 I08 기여 상한 가중치가 이미 반영된 합(Σw·y, Σw). μ 는 α 와 무관하므로
    같은 (k_eff, n_eff, μ) 로 어떤 α 의 S_a 든 다시 만들 수 있다.
    """
    if alpha < 0:
        raise ValueError("alpha 는 0 이상이어야 함")
    k = np.asarray(k_eff, float)
    n = np.asarray(n_eff, float)
    return (k + alpha * mu) / (n + alpha)


def validate_prior_contract(prior: pd.DataFrame, *, purpose: str = "eval") -> dict:
    """prior 파일 입력 계약 검사. purpose='eval' 은 평가(W2 확률·W4 랭킹)용, 'demo' 는 구조 확인용.

    오류(errors): 필수 열 누락, version 여러 개, artist_key 중복·결측, n_eff·k_eff 비유한값,
    n_eff ≥ k_eff ≥ 0 위반, n_eff ≤ 0, global_mu 가 하나가 아님 또는 [0,1] 밖,
    purpose='eval' 인데 version 이 eval_train_users_* 가 아님 (full_all_labeled_* 는 전체 기간·
    평가 사용자 라벨을 포함하므로 평가에 쓰면 미래·자기 정보 누수).
    반환: {"ok", "errors", "warnings", "version", "as_of", "n_artists", "global_mu", "alpha_file"}
    """
    if purpose not in ("eval", "demo"):
        raise ValueError("purpose 는 'eval' 또는 'demo'")
    errors: list[str] = []
    warnings: list[str] = []
    rep: dict = {"purpose": purpose, "n_rows": int(len(prior))}
    missing = [c for c in PRIOR_REQUIRED if c not in prior.columns]
    if missing:
        errors.append(f"필수 열 누락: {missing} (n_eff·k_eff 없이는 다른 α 의 S_a 를 만들 수 없음)")
    versions = sorted(map(str, prior["version"].dropna().unique())) if "version" in prior.columns else []
    rep["version"] = versions[0] if len(versions) == 1 else versions
    if "version" not in prior.columns:
        errors.append("version 열 없음 (평가판/전체판 구분 불가)")
    elif len(versions) != 1:
        errors.append(f"version 이 하나가 아님: {versions} (한 version 으로 먼저 걸러야 함)")
    elif purpose == "eval":
        v = versions[0]
        if v.startswith(FULL_VERSION_PREFIX):
            errors.append(f"version={v}: 전체 기간·모든 라벨 prior 는 평가에 사용 금지 (eval_train_users_* 필요)")
        elif not v.startswith(EVAL_VERSION_PREFIX + "_"):
            errors.append(f"version={v}: 평가용 접두어 {EVAL_VERSION_PREFIX}_* 아님")
    if "as_of" in prior.columns:
        a = pd.to_datetime(prior["as_of"]).dropna().unique()
        rep["as_of"] = [str(pd.Timestamp(x).date()) for x in a] if len(a) != 1 else str(pd.Timestamp(a[0]).date())
    else:
        rep["as_of"] = None
        warnings.append("as_of 열 없음 (시점 검사는 version 으로만 가능)")
    if "artist_key" in prior.columns:
        if prior["artist_key"].isna().any():
            errors.append("artist_key 결측")
        dup = int(prior["artist_key"].duplicated().sum())
        if dup:
            errors.append(f"artist_key 중복 {dup}건")
    rep["n_artists"] = int(prior["artist_key"].nunique()) if "artist_key" in prior.columns else 0
    if not missing:
        n = prior["n_eff"].to_numpy(float)
        k = prior["k_eff"].to_numpy(float)
        if not (np.isfinite(n).all() and np.isfinite(k).all()):
            errors.append("n_eff/k_eff 에 NaN·inf")
        else:
            tol = 1e-9
            if (k < -tol).any():
                errors.append(f"k_eff < 0: {int((k < -tol).sum())}건")
            if (n + tol < k).any():
                errors.append(f"n_eff < k_eff: {int((n + tol < k).sum())}건")
            if (n <= 0).any():
                errors.append(f"n_eff <= 0: {int((n <= 0).sum())}건")
        mus = pd.unique(prior["global_mu"].to_numpy(float))
        if len(mus) != 1 or not np.isfinite(mus[0]) or not (0 <= mus[0] <= 1):
            errors.append(f"global_mu 가 유한한 단일 값([0,1])이 아님: {list(mus[:5])}")
        else:
            rep["global_mu"] = float(mus[0])
    if "alpha" in prior.columns:
        al = pd.unique(prior["alpha"].to_numpy(float))
        rep["alpha_file"] = float(al[0]) if len(al) == 1 else [float(x) for x in al]
        if len(al) != 1:
            errors.append(f"alpha 가 하나가 아님: {list(al)}")
    rep["errors"], rep["warnings"], rep["ok"] = errors, warnings, not errors
    return rep


def require_prior_contract(prior: pd.DataFrame, *, purpose: str = "eval") -> dict:
    rep = validate_prior_contract(prior, purpose=purpose)
    if not rep["ok"]:
        raise PriorContractError("; ".join(rep["errors"]))
    return rep


def s_tables(prior: pd.DataFrame, alphas=ALPHA_GRID_AUDIT) -> pd.DataFrame:
    """artist_key × α 의 S_a 표 (열 이름 S_a50 등). μ 는 파일의 global_mu (α 와 무관)."""
    mu = float(pd.unique(prior["global_mu"].to_numpy(float))[0])
    out = pd.DataFrame({"artist_key": prior["artist_key"].to_numpy(),
                        "n_eff": prior["n_eff"].to_numpy(float), "k_eff": prior["k_eff"].to_numpy(float)})
    for a in alphas:
        out[f"S_a{a:g}"] = shrink(out["k_eff"], out["n_eff"], mu, a)
    return out


def structural_stability(prior: pd.DataFrame, alphas=ALPHA_GRID_AUDIT, *, ref_alpha: float = 100,
                         top_n: int = 100, min_support: float = 20) -> dict:
    """라벨 없이 계산 가능한 α 별 구조 지표 (성능 아님).

    - prior_dominant_share: n_eff < α 인 아티스트 비율 (축소식에서 μ 쪽 비중이 더 큼)
    - S 분위(p10/p50/p90)·폭, 근사 사후 표준편차 중앙값 sqrt(S(1−S)/(n_eff+α+1)) (Beta 근사)
    - ref_alpha 대비 Spearman(관측 n_eff ≥ min_support 아티스트), 상위 top_n 겹침
    - file_recompute_max_abs_diff: 파일 alpha 로 다시 계산한 S_a 와 파일 S_a 의 최대 차이
    """
    from scipy.stats import spearmanr

    tab = s_tables(prior, tuple(dict.fromkeys(list(alphas) + [ref_alpha])))
    mu = float(pd.unique(prior["global_mu"].to_numpy(float))[0])
    sup = tab["n_eff"].to_numpy() >= min_support
    ref = tab[f"S_a{ref_alpha:g}"].to_numpy()
    ref_top = set(tab.loc[sup].nlargest(top_n, f"S_a{ref_alpha:g}")["artist_key"])
    rows = []
    for a in alphas:
        s = tab[f"S_a{a:g}"].to_numpy()
        q10, q50, q90 = np.quantile(s, [0.1, 0.5, 0.9])
        sd = np.sqrt(s * (1 - s) / (tab["n_eff"].to_numpy() + a + 1))
        top = set(tab.loc[sup].nlargest(top_n, f"S_a{a:g}")["artist_key"])
        rows.append({
            "alpha": a,
            "prior_dominant_share": round(float((tab["n_eff"].to_numpy() < a).mean()), 4),
            "S_p10": round(float(q10), 5), "S_p50": round(float(q50), 5), "S_p90": round(float(q90), 5),
            "S_p10_p90_width": round(float(q90 - q10), 5),
            "approx_post_sd_median": round(float(np.median(sd)), 5),
            "width_over_post_sd": round(float((q90 - q10) / np.median(sd)), 3),
            f"spearman_vs_alpha{ref_alpha:g}_support{min_support:g}":
                round(float(spearmanr(s[sup], ref[sup]).statistic), 4) if sup.sum() > 2 else None,
            f"top{top_n}_overlap_vs_alpha{ref_alpha:g}": len(top & ref_top),
        })
    out: dict = {"global_mu": mu, "n_artists": int(len(tab)), "n_support": int(sup.sum()),
                 "min_support": min_support, "ref_alpha": ref_alpha, "by_alpha": rows}
    if "S_a" in prior.columns and "alpha" in prior.columns:
        a_file = float(pd.unique(prior["alpha"].to_numpy(float))[0])
        re = shrink(prior["k_eff"], prior["n_eff"], mu, a_file)
        out["file_alpha"] = a_file
        out["file_recompute_max_abs_diff"] = float(np.max(np.abs(re - prior["S_a"].to_numpy(float))))
    return out


def ece(y, p, bins: int = 10) -> float:
    """예측값 분위 구간(sustain.calibration 과 같은 qcut 방식)별 |평균 예측 − 실제 양성률| 의 표본 가중 평균."""
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    nb = min(bins, len(df))
    df["bin"] = pd.qcut(df["p"].rank(method="first"), nb, labels=False)
    g = df.groupby("bin").agg(n=("y", "size"), mp=("p", "mean"), pr=("y", "mean"))
    return float((g["n"] * (g["mp"] - g["pr"]).abs()).sum() / g["n"].sum())


def evaluate_w2_probability(prior: pd.DataFrame, labeled: pd.DataFrame, alphas=ALPHA_GRID_AUDIT,
                            *, bins: int = 10, purpose: str = "eval") -> list[dict]:
    """(a) W2 확률 평가 진입점. prior: 평가판(train 사용자·cutoff 이전 라벨) prior,
    labeled: valid(또는 최종 1회 test) 쌍의 artist_key, y. prior 에 없는 아티스트는 μ ('unobserved').
    반환: α 별 Brier·AUC·ECE 등. 선택은 valid 로만 한다."""
    from hamo.models import sustain

    require_prior_contract(prior, purpose=purpose)
    mu = float(pd.unique(prior["global_mu"].to_numpy(float))[0])
    m = labeled[["artist_key"]].merge(prior[["artist_key", "n_eff", "k_eff"]], on="artist_key", how="left")
    obs = m["n_eff"].notna().to_numpy()
    y = labeled["y"].to_numpy(int)
    out = []
    for a in alphas:
        s = np.full(len(m), mu)
        s[obs] = shrink(m.loc[obs, "k_eff"], m.loc[obs, "n_eff"], mu, a)
        r = sustain.metrics(y, s)
        r.update({"alpha": a, "ece": round(ece(y, s, bins), 5), "coverage_observed": round(float(obs.mean()), 4)})
        out.append(r)
    return out


def w4_s_vector(prior: pd.DataFrame, candidates: pd.DataFrame, alpha: float,
                *, purpose: str = "eval") -> tuple[np.ndarray, np.ndarray]:
    """(b) W4 랭킹 입력 진입점: 키트 후보(col, artist_key)에 열 번호 순으로 맞춘 S 벡터와 상태.
    prior 에 없는 후보는 μ, status 'unobserved'. 순위 평가는 kit_lib/audit.metrics 쪽에서 한다."""
    require_prior_contract(prior, purpose=purpose)
    if candidates["artist_key"].duplicated().any():
        raise PriorContractError("candidates artist_key 중복")
    c = candidates.sort_values("col") if "col" in candidates.columns else candidates
    mu = float(pd.unique(prior["global_mu"].to_numpy(float))[0])
    m = c[["artist_key"]].merge(prior[["artist_key", "n_eff", "k_eff"]], on="artist_key", how="left")
    obs = m["n_eff"].notna().to_numpy()
    s = np.full(len(m), mu)
    s[obs] = shrink(m.loc[obs, "k_eff"], m.loc[obs, "n_eff"], mu, alpha)
    return s, np.where(obs, "observed", "unobserved")
