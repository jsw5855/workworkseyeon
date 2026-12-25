"""W2 실행: 쌍·라벨·분할 생성, 라벨 파일럿, S_a·p_sustain 학습/검증/봉인 테스트,
Last.fm -> ListenBrainz 재현(전이), 두 시대 S_a 비교.

    uv run python scripts/run_w2.py build lastfm1k
    uv run python scripts/run_w2.py build listenbrainz
    uv run python scripts/run_w2.py evaluate        # 두 데이터셋 모두 build 된 뒤

선택(α, 최종 모델)은 valid 로만 하고, test 는 그 선택으로 한 번 계산한다.
결과: docs/results/w2_results.json, data/processed/<ds>/{pairs,splits,artist_prior}.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamo.config import PROJECT_ROOT, load_config
from hamo.contracts import CONTRACTS, validate_frame
from hamo.labels.pairs import LabelSpec, build_pairs, build_splits, write_json
from hamo.models import sustain
from hamo.models.prior import cap_weights, compute_prior, lookup

PROC = PROJECT_ROOT / "data" / "processed"
ART = PROJECT_ROOT / "artifacts" / "w2"
RESULTS = PROJECT_ROOT / "docs" / "results" / "w2_results.json"
DATASETS = ("lastfm1k", "listenbrainz")


def connect() -> duckdb.DuckDBPyConnection:
    tmp = PROJECT_ROOT / "data" / "interim" / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='20GB'")
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def last_day(ds: str) -> date:
    q = json.loads((PROC / ds / "quality_report.json").read_text(encoding="utf-8"))
    return date.fromisoformat(q["events"]["ts_max"][:10])


# ---------------------------------------------------------------- build
def cmd_build(ds: str) -> None:
    cfg = load_config()
    spec = LabelSpec.from_config(cfg)
    con = connect()
    out = PROC / ds
    t = time.time()
    summ = build_pairs(con, out / "events.parquet", out, spec, last_day=last_day(ds),
                       user_stats_path=out / "user_stats.parquet")
    summ["elapsed_sec"] = round(time.time() - t, 1)
    sp = cfg["split"]
    summ["splits"] = build_splits(con, out / "pairs.parquet", out, cutoff=sp["cutoff"][ds],
                                  fractions=sp["fractions"], scheme=sp["scheme"])
    summ["pilot"] = pilot(con, out / "pairs.parquet")
    ART.mkdir(parents=True, exist_ok=True)
    write_json(ART / f"{ds}_build.json", summ)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))


def pilot(con, pairs_path: Path) -> list[dict]:
    """라벨 후보 비교: 표본 수·양성률만 (성능 최적화로 라벨을 고르지 않는다, §3.4)."""
    rows = []
    for end, days_col, act_col in [(90, "pred_days_90", "pred_active_90"), (120, "pred_days", "pred_active")]:
        for min_act in (1, 5, 10, 20):
            for k in (1, 2, 3):
                n, pos = con.execute(f"""
                    SELECT count(*), avg(({days_col} >= {k})::INT)
                    FROM read_parquet('{pairs_path.as_posix()}')
                    WHERE status <> 'UNKNOWN_PRE' AND {act_col} >= {min_act}
                """).fetchone()
                rows.append({"predict_end": end, "min_predict_active": min_act, "min_days": k,
                             "n": n, "positive_rate": round(pos, 4) if pos is not None else None})
    return rows


# ---------------------------------------------------------------- evaluate
COLS = ["user_id", "artist_key", "y", "flag_abnormal", "t0", "init_listens", "init_days", "day0_listens",
        "prior_active_180", "prior_new_90", "asof_pop"]


def load_labeled(ds: str) -> pd.DataFrame:
    p = (PROC / ds / "pairs.parquet").as_posix()
    s = (PROC / ds / "splits.parquet").as_posix()
    df = duckdb.sql(f"""
        SELECT {', '.join('p.' + c for c in COLS)}, s.split
        FROM read_parquet('{p}') p JOIN read_parquet('{s}') s USING (user_id, artist_key)
        WHERE p.status = 'LABELED'
    """).df()
    df["y"] = df["y"].astype(int)
    return df


def loo_prior(train: pd.DataFrame, w: pd.Series, alpha: float) -> tuple[np.ndarray, pd.DataFrame, float]:
    """학습 행의 S_a 피처는 자기 라벨을 뺀 leave-one-out 으로 만든다 (자기 누수 방지)."""
    pri, mu = compute_prior(train, alpha, w)
    m = train[["artist_key"]].merge(pri, on="artist_key", how="left")
    s = (m["k_eff"].to_numpy() - w.to_numpy() * train["y"].to_numpy() + alpha * mu) / \
        (m["n_eff"].to_numpy() - w.to_numpy() + alpha)
    return s, pri, mu


def evaluate_dataset(ds: str, cfg: dict) -> tuple[dict, dict]:
    df = load_labeled(ds)
    tr, va, te = (df[df.split == k].reset_index(drop=True) for k in ("train", "valid", "test"))
    normal = set(df.loc[~df.flag_abnormal, "user_id"])
    pc = cfg["prior"]
    w_tr, c_cap = cap_weights(tr["user_id"], normal, pc["cap_quantile"])
    res: dict = {"n": {k: {"pairs": len(x), "users": int(x.user_id.nunique()), "positive_rate": round(float(x.y.mean()), 4)}
                       for k, x in (("train", tr), ("valid", va), ("test", te))},
                 "cap": {"C": round(c_cap, 1), "capped_users": int((tr.groupby("user_id").size() > c_cap).sum()),
                         "train_weight_share_of_raw": round(float(w_tr.sum() / len(w_tr)), 4)}}

    # --- S_a: alpha x cap 비교 (valid)
    grid = []
    for capped in (True, False):
        for a in pc["alpha_grid"]:
            pri, mu = compute_prior(tr, a, w_tr if capped else None)
            s, st = lookup(pri, va["artist_key"], mu)
            m = sustain.metrics(va.y.to_numpy(), s)
            m.update({"alpha": a, "cap": capped, "mu": round(mu, 4),
                      "valid_coverage_observed": round(float((st == "observed").mean()), 4)})
            grid.append(m)
    res["prior_grid_valid"] = grid
    best = min((g for g in grid if g["cap"]), key=lambda g: g["brier"])
    alpha = best["alpha"]
    pri, mu = compute_prior(tr, alpha, w_tr)
    res["prior_selected"] = {"alpha": alpha, "cap": True, "mu": round(mu, 4), "rule": "valid Brier 최소 (cap 적용)"}

    # --- p_sustain 모델 (train 적합, valid 비교)
    s_tr, _, _ = loo_prior(tr, w_tr, alpha)
    s_va, st_va = lookup(pri, va["artist_key"], mu)
    s_te, st_te = lookup(pri, te["artist_key"], mu)
    tr["S_a"], va["S_a"], te["S_a"] = s_tr, s_va, s_te
    sustain.FEATURES["S_a"] = lambda d: d["S_a"].astype(float)
    models_cols = dict(sustain.MODELS)
    models_cols["M2_logit_plus_S_a"] = sustain.MODELS["M1_logit"] + ["S_a"]
    fitted, valid_m = {}, {"B0_global_mu": sustain.metrics(va.y.to_numpy(), np.full(len(va), mu)),
                           "S_a_only": sustain.metrics(va.y.to_numpy(), s_va)}
    for name, cols in models_cols.items():
        mdl = sustain.fit_logit(sustain.make_x(tr, cols), tr.y.to_numpy(), w_tr.to_numpy())
        fitted[name] = (mdl, cols)
        valid_m[name] = sustain.metrics(va.y.to_numpy(), mdl.predict_proba(sustain.make_x(va, cols))[:, 1])
    res["valid"] = valid_m
    m1, m2 = valid_m["M1_logit"], valid_m["M2_logit_plus_S_a"]
    final = "M2_logit_plus_S_a" if (m2["auc"] - m1["auc"] >= 0.005 and m2["brier"] <= m1["brier"]) else "M1_logit"
    res["final_model"] = {"name": final, "rule": "M2 가 valid AUC +0.005 이상이고 Brier 가 나쁘지 않을 때만 M2, 아니면 단순한 M1",
                          "coefficients_standardized": sustain.coefficients(*fitted[final])}

    # --- 봉인 테스트: 위 선택으로 한 번 계산
    test_m = {"B0_global_mu": sustain.metrics(te.y.to_numpy(), np.full(len(te), mu)),
              "S_a_only": sustain.metrics(te.y.to_numpy(), s_te)}
    preds = {}
    for name, (mdl, cols) in fitted.items():
        preds[name] = mdl.predict_proba(sustain.make_x(te, cols))[:, 1]
        test_m[name] = sustain.metrics(te.y.to_numpy(), preds[name])
    p_final = preds[final]
    test_m[final]["auc_user_bootstrap_95"] = sustain.user_bootstrap_auc(te.y.to_numpy(), p_final, te.user_id.to_numpy())
    test_m["S_a_only"]["auc_user_bootstrap_95"] = sustain.user_bootstrap_auc(te.y.to_numpy(), s_te, te.user_id.to_numpy())
    nm = ~te.flag_abnormal.to_numpy()
    test_m[final + "__excl_abnormal_users"] = sustain.metrics(te.y.to_numpy()[nm], p_final[nm])
    test_m["S_a_only__excl_abnormal_users"] = sustain.metrics(te.y.to_numpy()[nm], s_te[nm])
    res["test"] = test_m
    res["test_coverage_S_a_observed"] = round(float((st_te == "observed").mean()), 4)
    res["calibration_test"] = {final: sustain.calibration(te.y.to_numpy(), p_final),
                               "S_a_only": sustain.calibration(te.y.to_numpy(), s_te)}

    # --- artist_prior 저장: eval(학습 사용자, as_of=cutoff) + full(모든 유효 쌍, 시연용)
    cut = cfg["split"]["cutoff"][ds]
    w_all, c_all = cap_weights(df["user_id"], normal, pc["cap_quantile"])
    pri_full, mu_full = compute_prior(df, alpha, w_all)
    out = []
    for pr, m_, ver, asof in ((pri, mu, "eval_train_users", cut), (pri_full, mu_full, "full_all_labeled", str(last_day(ds)))):
        x = pr.rename(columns={"n_raw": "n_valid", "k_raw": "k_sustained"})
        x["global_mu"], x["alpha"], x["as_of"], x["version"] = m_, alpha, pd.Timestamp(asof), f"{ver}_cap{pc['cap_quantile']}"
        x["prior_status"] = np.where(x["n_eff"] >= pc["min_support_display"], "observed", "low_support")
        out.append(x)
    prior_df = pd.concat(out, ignore_index=True)
    rep = validate_frame(prior_df, CONTRACTS["artist_prior"])
    if not rep.ok:
        raise RuntimeError(rep.errors)
    prior_df.to_parquet(PROC / ds / "artist_prior.parquet", index=False)
    res["artist_prior_full"] = {"artists": len(pri_full), "mu": round(mu_full, 4), "C": round(c_all, 1),
                                "observed_ge_min_support": int((pri_full.n_eff >= pc["min_support_display"]).sum())}
    ART.mkdir(parents=True, exist_ok=True)
    joblib.dump({k: v for k, v in fitted.items()}, ART / f"{ds}_models.joblib")
    return res, {"fitted": fitted, "final": final, "valid": va, "test": te, "prior_full": pri_full}


def cmd_evaluate() -> None:
    cfg = load_config()
    out: dict = {"config_version": cfg["config_version"], "label_spec": vars(LabelSpec.from_config(cfg)),
                 "split": cfg["split"], "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "datasets": {}}
    keep = {}
    for ds in DATASETS:
        t = time.time()
        res, k = evaluate_dataset(ds, cfg)
        b = json.loads((ART / f"{ds}_build.json").read_text(encoding="utf-8"))
        res["build"] = {x: b[x] for x in ("t0_min", "t0_max", "candidates", "labeled", "unknown_pre",
                                          "unknown_post", "positive_rate", "labeled_users", "labeled_artists")}
        res["build"]["splits"] = b["splits"]
        res["pilot"] = b["pilot"]
        res["elapsed_sec"] = round(time.time() - t, 1)
        out["datasets"][ds] = res
        keep[ds] = k
        print(ds, "done", res["elapsed_sec"], "s", flush=True)

    # --- 2단계: Last.fm 으로 학습한 모델을 ListenBrainz 에 그대로 적용 (재학습 없음)
    src, dst = keep["lastfm1k"], keep["listenbrainz"]
    tr_out = {}
    for name in ("M1_logit", "B1_init_listens", "B2_init_days"):
        mdl, cols = src["fitted"][name]
        for part in ("valid", "test"):
            d = dst[part]
            p = mdl.predict_proba(sustain.make_x(d, cols))[:, 1]
            m = sustain.metrics(d.y.to_numpy(), p)
            if name == "M1_logit" and part == "test":
                m["auc_user_bootstrap_95"] = sustain.user_bootstrap_auc(d.y.to_numpy(), p, d.user_id.to_numpy())
                tr_out["calibration_test_M1"] = sustain.calibration(d.y.to_numpy(), p)
            tr_out[f"{name}__{part}"] = m
    tr_out["listenbrainz_own_M1_test"] = out["datasets"]["listenbrainz"]["test"]["M1_logit"]
    tr_out["coefficients_lastfm_M1"] = sustain.coefficients(*src["fitted"]["M1_logit"])
    tr_out["coefficients_listenbrainz_M1"] = sustain.coefficients(*dst["fitted"]["M1_logit"])
    out["transfer_lastfm_to_listenbrainz"] = tr_out

    # --- 3단계: 두 시대 S_a 비교 (full prior, 양쪽 모두 원래 유효 쌍 >= 20 인 아티스트)
    a, b = src["prior_full"], dst["prior_full"]
    j = a.merge(b, on="artist_key", suffixes=("_lfm", "_lb"))
    names = duckdb.sql(f"SELECT artist_key, display_name FROM read_parquet('{(PROC / 'listenbrainz' / 'artists.parquet').as_posix()}')").df()
    j = j.merge(names, on="artist_key", how="left")
    era = {}
    for th in (20, 50):
        jj = j[(j.n_raw_lfm >= th) & (j.n_raw_lb >= th)]
        rho = spearmanr(jj.S_a_lfm, jj.S_a_lb)
        era[f"min_pairs_{th}"] = {"artists": len(jj), "spearman": round(float(rho.statistic), 4),
                                  "pearson": round(float(np.corrcoef(jj.S_a_lfm, jj.S_a_lb)[0, 1]), 4),
                                  "mean_S_a_lfm": round(float(jj.S_a_lfm.mean()), 4),
                                  "mean_S_a_lb": round(float(jj.S_a_lb.mean()), 4)}
    jj = j[(j.n_raw_lfm >= 50) & (j.n_raw_lb >= 50)].copy()
    jj["diff"] = jj.S_a_lb - jj.S_a_lfm
    cols = ["display_name", "S_a_lfm", "S_a_lb", "n_raw_lfm", "n_raw_lb"]
    rnd = lambda d: [{k: (round(v, 3) if isinstance(v, float) else (int(v) if k.startswith("n_") else v)) for k, v in r.items()}
                     for r in d[cols].to_dict("records")]
    era["examples_min50"] = {
        "top_both": rnd(jj.assign(r=jj.S_a_lfm.rank() + jj.S_a_lb.rank()).nlargest(10, "r")),
        "bottom_both": rnd(jj.assign(r=jj.S_a_lfm.rank() + jj.S_a_lb.rank()).nsmallest(10, "r")),
        "rose_in_lb": rnd(jj.nlargest(8, "diff")),
        "fell_in_lb": rnd(jj.nsmallest(8, "diff")),
    }
    out["era_comparison"] = era
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("wrote", RESULTS)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("dataset", choices=DATASETS)
    sub.add_parser("evaluate")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        cmd_build(a.dataset)
    else:
        cmd_evaluate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
