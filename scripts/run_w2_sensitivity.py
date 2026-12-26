"""W2 정제·모델 민감도 러너 (3차 감사 E19·E21). valid 로만 비교한다 — test 는 보지 않는다.

    .venv/Scripts/python.exe -B scripts/run_w2_sensitivity.py [--dataset listenbrainz] [--out DIR]

비교 축
1. 비정상 사용자 정책(I06): flag_only(표시만, 가중치 없음) / cap(I08 기여 상한, 현재 기본) / exclude(학습에서 제외)
   × 기여 상한 on/off  → S_a 단독, M1 로지스틱의 valid Brier·AUC·ECE (전체 / 비정상 제외 valid)
2. 우세 MBID 병합 임계값 0.8 / 0.9 / 0.95 / 병합 안 함 → 매핑 통계 (events 필요). 임계값별 pairs 재생성은
   W1→W2 전체 재실행이 필요해 이 러너 범위 밖(NOT_RUN 으로 기록).
3. 초기 관찰 창 3 / 7 / 14 일: 초기 피처(init_listens, init_days)를 t0+0 ~ t0+w−1 일만으로 다시 계산
   (events 필요). 창 밖 날을 쓰지 않았음을 assert 한다. 창 w 모델은 t0+w 일에야 쓸 수 있어
   **첫 추천 시점(t0, 처음 들은 날)에는 7일 모델을 쓸 수 없다** (3일 모델도 t0+3 부터).
4. LR vs LightGBM: LightGBM 은 선택 의존성(pyproject extra 'gbm'). 없으면 설치하지 않고
   "dependency_missing: lightgbm (extra 'gbm', install needs approval)" 로 기록.

입력: data/processed/<ds>/{pairs,splits,user_stats,events}.parquet. pairs·splits 가 없으면 BLOCKED 상태 JSON 을
쓰고 종료 코드 2 로 끝난다. 결과: artifacts/pipeline_audit/phase3/data_quality/w2_sensitivity*.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hamo.config import load_config  # noqa: E402
from hamo.models import sustain  # noqa: E402
from hamo.models.prior import cap_weights, compute_prior, ece, lookup  # noqa: E402

OUT_DEFAULT = ROOT / "artifacts" / "pipeline_audit" / "phase3" / "data_quality"
LGBM_MISSING = "dependency_missing: lightgbm (extra 'gbm', install needs approval)"
POLICIES = (("flag_only", False), ("cap", True), ("exclude", False), ("exclude", True))
WINDOWS = (3, 7, 14)
M1 = list(sustain.MODELS["M1_logit"])
PAIR_COLS = ["user_id", "artist_key", "y", "flag_abnormal", "t0", "init_listens", "init_days", "day0_listens",
             "prior_active_180", "prior_new_90", "asof_pop"]


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = sustain.metrics(y, p)
    m["ece"] = round(ece(y, p), 5)
    return m


# ---------------------------------------------------------------- 1. 비정상 사용자 정책 × 기여 상한

def train_variant(tr: pd.DataFrame, policy: str, cap: bool, cap_quantile: float) -> tuple[pd.DataFrame, pd.Series | None, dict]:
    if policy not in ("flag_only", "cap", "exclude"):
        raise ValueError(policy)
    if policy == "cap" and not cap:
        raise ValueError("policy='cap' 은 기여 상한 on 과 같다")
    t = tr[~tr["flag_abnormal"]].reset_index(drop=True) if policy == "exclude" else tr.reset_index(drop=True)
    info = {"train_pairs": int(len(t)), "train_users": int(t["user_id"].nunique()),
            "excluded_abnormal_pairs": int(len(tr) - len(t))}
    if not cap:
        return t, None, info
    normal = set(t.loc[~t["flag_abnormal"], "user_id"])
    w, c = cap_weights(t["user_id"], normal, cap_quantile)
    info.update({"C": round(c, 2), "weight_share_of_raw": round(float(w.sum() / len(w)), 4)})
    return t, w, info


def policy_grid(tr: pd.DataFrame, va: pd.DataFrame, alpha: float, cap_quantile: float) -> list[dict]:
    out = []
    nm = ~va["flag_abnormal"].to_numpy(bool)
    y = va["y"].to_numpy(int)
    for policy, cap in POLICIES:
        t, w, info = train_variant(tr, policy, cap, cap_quantile)
        pri, mu = compute_prior(t, alpha, w)
        s, st = lookup(pri, va["artist_key"], mu)
        mdl = sustain.fit_logit(sustain.make_x(t, M1), t["y"].to_numpy(), None if w is None else w.to_numpy())
        p = mdl.predict_proba(sustain.make_x(va, M1))[:, 1]
        r = {"abnormal_policy": policy, "contribution_cap": cap, "alpha": alpha, "mu": round(mu, 5), **info,
             "valid_coverage_observed": round(float((st == "observed").mean()), 4),
             "S_a_only": _metrics(y, s), "M1_logit": _metrics(y, p)}
        if nm.sum() and (~nm).sum():
            r["S_a_only__valid_excl_abnormal"] = _metrics(y[nm], s[nm])
            r["M1_logit__valid_excl_abnormal"] = _metrics(y[nm], p[nm])
        out.append(r)
    return out


# ---------------------------------------------------------------- 3. 초기 관찰 창

def window_features(ud: pd.DataFrame, pairs: pd.DataFrame, w: int, predict_start: int = 31) -> pd.DataFrame:
    """ud: user_id, artist_key, d(일 정수 또는 날짜), n(그날 청취 수). pairs: user_id, artist_key, t0.
    t0+0 ~ t0+w−1 일만 써서 init_listens·init_days 를 만든다. day0_listens 는 창과 무관."""
    if w < 1:
        raise ValueError("w >= 1")
    if w - 1 >= predict_start:
        raise ValueError(f"관찰 창 마지막 날 t0+{w - 1} 이 예측창 시작 t0+{predict_start} 와 겹침")
    p = pairs[["user_id", "artist_key", "t0"]].copy()
    u = ud.merge(p, on=["user_id", "artist_key"], how="inner")
    off = (pd.to_datetime(u["d"]) - pd.to_datetime(u["t0"])).dt.days.to_numpy()
    keep = (off >= 0) & (off <= w - 1)
    uu = u.loc[keep].assign(off=off[keep])
    assert (uu["off"] <= w - 1).all() and (uu["off"] >= 0).all(), "관찰 창 밖 날이 피처에 쓰임"
    g = uu.groupby(["user_id", "artist_key"]).agg(init_listens=("n", "sum"), init_days=("off", "nunique"),
                                                  max_offset_used=("off", "max"))
    d0 = uu[uu["off"] == 0].groupby(["user_id", "artist_key"])["n"].sum().rename("day0_listens")
    f = p.merge(g, on=["user_id", "artist_key"], how="left").merge(d0, on=["user_id", "artist_key"], how="left")
    for c in ("init_listens", "init_days", "day0_listens"):
        f[c] = f[c].fillna(0).astype(int)
    f["max_offset_used"] = f["max_offset_used"].fillna(-1).astype(int)
    if (f["max_offset_used"] > w - 1).any():
        raise AssertionError("관찰 창 밖 날 사용")
    return f


def window_compare(tr: pd.DataFrame, va: pd.DataFrame, ud: pd.DataFrame, windows=WINDOWS,
                   predict_start: int = 31, weight: pd.Series | None = None) -> list[dict]:
    out = []
    y = va["y"].to_numpy(int)
    for w in windows:
        ftr, fva = window_features(ud, tr, w, predict_start), window_features(ud, va, w, predict_start)
        t, v = tr.copy(), va.copy()
        for c in ("init_listens", "init_days", "day0_listens"):
            t[c], v[c] = ftr[c].to_numpy(), fva[c].to_numpy()
        mdl = sustain.fit_logit(sustain.make_x(t, M1), t["y"].to_numpy(), None if weight is None else weight.to_numpy())
        p = mdl.predict_proba(sustain.make_x(v, M1))[:, 1]
        out.append({"window_days": w, "observation_offsets": [0, w - 1],
                    "max_offset_used": int(max(ftr["max_offset_used"].max(), fva["max_offset_used"].max())),
                    "usable_from": f"t0+{w}",
                    "usable_at_first_recommendation_t0": False,
                    "M1_logit": _metrics(y, p)})
    return out


# ---------------------------------------------------------------- 4. LR vs LightGBM

def lgbm_available() -> tuple[bool, str | None]:
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False, LGBM_MISSING
    return True, None


def model_compare(tr: pd.DataFrame, va: pd.DataFrame, weight: pd.Series | None = None, seed: int = 42) -> dict:
    y = va["y"].to_numpy(int)
    xtr, xva = sustain.make_x(tr, M1), sustain.make_x(va, M1)
    w = None if weight is None else weight.to_numpy()
    lr = sustain.fit_logit(xtr, tr["y"].to_numpy(), w)
    res: dict = {"LR_M1": {"status": "DONE", **_metrics(y, lr.predict_proba(xva)[:, 1])}}
    ok, why = lgbm_available()
    if not ok:
        res["LightGBM_M1"] = {"status": "BLOCKED", "reason": why}
        return res
    import lightgbm as lgb

    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=1.0, random_state=seed, verbose=-1)
    m.fit(xtr, tr["y"].to_numpy(), sample_weight=w)
    res["LightGBM_M1"] = {"status": "DONE", "params": m.get_params(), **_metrics(y, m.predict_proba(xva)[:, 1])}
    return res


# ---------------------------------------------------------------- 입력

def inputs(ds: str) -> dict[str, Path]:
    proc = ROOT / "data" / "processed" / ds
    return {k: proc / f"{k}.parquet" for k in ("pairs", "splits", "user_stats", "events")}


def load_labeled(paths: dict[str, Path]) -> pd.DataFrame:
    import duckdb

    df = duckdb.sql(f"""
        SELECT {', '.join('p.' + c for c in PAIR_COLS)}, s.split
        FROM read_parquet('{paths['pairs'].as_posix()}') p
        JOIN read_parquet('{paths['splits'].as_posix()}') s USING (user_id, artist_key)
        WHERE p.status = 'LABELED' AND s.split IN ('train', 'valid')
    """).df()
    df["y"] = df["y"].astype(int)
    return df


def load_ud(events: Path, pairs: pd.DataFrame, max_window: int) -> pd.DataFrame:
    """events 에서 라벨 쌍의 t0 ~ t0+max_window−1 일 (user, artist, day) 청취 수."""
    import duckdb

    con = duckdb.connect()
    con.register("pp", pairs[["user_id", "artist_key", "t0"]])
    return con.execute(f"""
        SELECT e.user_id, e.artist_key, e.day_utc AS d, count(*)::INT AS n
        FROM read_parquet('{events.as_posix()}') e JOIN pp USING (user_id, artist_key)
        WHERE e.day_utc >= pp.t0 AND e.day_utc < pp.t0 + INTERVAL {int(max_window)} DAY
        GROUP BY ALL
    """).df()


def mapping_threshold_stats(events: Path) -> dict:
    """events 의 (user, 정규화 이름, 유효 MBID) 청취 수로 임계값별 병합 통계 (mapping_audit.merge_sensitivity)."""
    from hamo.catalog.mapping_audit import merge_sensitivity
    from hamo.data.events import connect

    con = connect(ROOT / "data" / "interim" / "duckdb_tmp")
    ev = con.execute(f"""
        SELECT user_id, norm_name(artist_name_orig) AS artist_name_norm, valid_mbid(artist_mbid_orig) AS artist_mbid,
               count(*) AS n
        FROM read_parquet('{events.as_posix()}') GROUP BY ALL
    """).df()
    return merge_sensitivity(ev)


def selected_alpha(ds: str) -> float:
    p = ROOT / "docs" / "results" / "w2_results.json"
    try:
        return float(json.loads(p.read_text(encoding="utf-8"))["datasets"][ds]["prior_selected"]["alpha"])
    except (OSError, KeyError, ValueError):
        return 100.0


def run(ds: str, out_dir: Path, paths: dict[str, Path] | None = None) -> dict:
    cfg = load_config()
    paths = paths or inputs(ds)
    lgbm_ok, lgbm_why = lgbm_available()
    status: dict = {"dataset": ds, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "eval_split": "valid only (test 미사용)",
                    "inputs": {k: {"path": str(v), "exists": v.exists()} for k, v in paths.items()},
                    "lightgbm": "available" if lgbm_ok else lgbm_why, "items": {}}
    it = status["items"]
    missing = [k for k in ("pairs", "splits") if not paths[k].exists()]
    if missing:
        status["status"] = "BLOCKED"
        status["reason"] = f"입력 없음: {missing}. W2 pairs·splits 는 events 로 scripts/run_w2.py build 에서 생성(로컬에 없음)"
        for k in ("abnormal_policy_x_cap", "mapping_threshold", "observation_windows", "lr_vs_lightgbm"):
            it[k] = {"status": "BLOCKED", "reason": "pairs/splits 없음"}
        if not lgbm_ok:
            it["lr_vs_lightgbm"]["reason"] += f"; {lgbm_why}"
        it["mapping_threshold"]["reason"] += ("; events.parquet 없음" if not paths["events"].exists() else "")
        it["observation_windows"]["reason"] += ("; events.parquet 없음 (3/14일 피처 재계산)"
                                                if not paths["events"].exists() else "")
        status["data_needed"] = [
            f"data/processed/{ds}/pairs.parquet + splits.parquet (W2 build 산출물; 가명 user_id 가능)",
            f"data/processed/{ds}/events.parquet (또는 라벨 쌍의 t0~t0+13일 (user, artist, day, n) 집계 = DATA_REQUEST R7)",
            "임계값 민감도: events 의 (정규화 이름, 유효 MBID, 청취 수) 집계 또는 artist_mapping.parquet (R6)",
            "LightGBM: uv sync --extra gbm (환경 변경, 팀 승인 필요, R8)",
        ]
        return status

    t = time.time()
    df = load_labeled(paths)
    tr, va = (df[df.split == k].reset_index(drop=True) for k in ("train", "valid"))
    pc = cfg["prior"]
    alpha = selected_alpha(ds)
    res: dict = {"alpha": alpha, "n": {"train": len(tr), "valid": len(va)}}
    res["abnormal_policy_x_cap"] = policy_grid(tr, va, alpha, pc["cap_quantile"])
    it["abnormal_policy_x_cap"] = {"status": "DONE"}
    _, w_cap, _ = train_variant(tr, "cap", True, pc["cap_quantile"])
    res["lr_vs_lightgbm"] = model_compare(tr, va, w_cap)
    it["lr_vs_lightgbm"] = {"status": "DONE" if lgbm_ok else "PARTIAL",
                            **({} if lgbm_ok else {"reason": lgbm_why})}
    if paths["events"].exists():
        res["mapping_threshold"] = mapping_threshold_stats(paths["events"])
        it["mapping_threshold"] = {"status": "PARTIAL",
                                   "reason": "매핑 통계만. 임계값별 pairs·S_a 재생성은 W1→W2 재실행 필요 (NOT_RUN)"}
        ud = load_ud(paths["events"], pd.concat([tr, va]), max(WINDOWS))
        lab = cfg["label"]
        res["observation_windows"] = window_compare(tr, va, ud, WINDOWS, lab["predict_window_days"][0], w_cap)
        it["observation_windows"] = {"status": "DONE",
                                     "note": "창 w 모델은 t0+w 부터 사용 가능 — 첫 추천 시점(t0)에는 사용 불가"}
    else:
        for k in ("mapping_threshold", "observation_windows"):
            it[k] = {"status": "BLOCKED", "reason": "events.parquet 없음"}
    res["elapsed_sec"] = round(time.time() - t, 1)
    status["status"] = "DONE" if all(v["status"] == "DONE" for v in it.values()) else "PARTIAL"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"w2_sensitivity_{ds}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                                       encoding="utf-8")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="listenbrainz", choices=("lastfm1k", "listenbrainz"))
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args(argv)
    st = run(a.dataset, a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "w2_sensitivity_status.json").write_text(json.dumps(st, ensure_ascii=False, indent=1, default=str),
                                                      encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1, default=str))
    return 2 if st["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    sys.exit(main())
