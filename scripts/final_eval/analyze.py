r"""extra/ 결과 집계: 설정 비교표, 기준선 대비 paired bootstrap, F 비율(m) 5-fold CV 선택, 사용자 그룹별 성능.

    .venv\Scripts\python.exe -B artifacts\pipeline_audit\final_eval\code\analyze.py --kit <v1> --v2-dir <v2>
출력: final_eval/compare_table.csv, compare_boot.json, group_table.csv, cv_cap_share_m.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hamo.audit.kit_v2 import folds  # noqa: E402
from hamo.audit.metrics import paired_bootstrap  # noqa: E402

FE = ROOT / "artifacts" / "pipeline_audit" / "final_eval"
EX = FE / "extra"
METRICS = ("ndcg@6", "ndcg@10", "ndcg@20", "ndcg@50", "recall@6", "recall@10", "recall@20", "recall@50",
           "hit@6", "hit@10", "hit@20", "hit@50")
BOOT_METRICS = (("sustained", "ndcg@50"), ("sustained", "ndcg@10"), ("sustained", "ndcg@6"), ("sustained", "recall@50"),
                ("discovered", "ndcg@50"), ("discovered", "ndcg@10"))


def load():
    res, per = {}, {}
    for f in sorted(EX.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        res[r["name"]] = r
        z = np.load(EX / "peruser" / f"{r['name']}.npz")
        per[r["name"]] = {k: z[k] for k in z.files}
    return res, per


def arr(per, name, target, metric):
    return per[name][f"{target}__{metric}"], per[name][f"{target}__rows"]


def boot(per, a, b, target, metric):
    xa, ra = arr(per, a, target, metric)
    xb, rb = arr(per, b, target, metric)
    assert np.array_equal(ra, rb), "사용자 집합이 다름"
    r = paired_bootstrap(xa, xb, 5000, 42)
    return {k: r[k] for k in ("n_users", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "ci_includes_zero",
                              "share_better", "share_worse")}


def main(kit: Path, v2: Path):
    res, per = load()
    rows = []
    for n, r in res.items():
        row = {"config": n, "pool": r["cfg"]["pool"], "policy": r["cfg"].get("policy", r["cfg"].get("mode")),
               "S": r["cfg"].get("S", "obs"), "reserve": r["cfg"].get("reserve", 0)}
        for t in ("sustained", "discovered"):
            for m in METRICS:
                row[f"{t[:4]}_{m}"] = round(r["summary"][t][m], 5)
            row[f"{t[:4]}_users"] = r["summary"][t]["users"]
            mt = r["missing_truth_recall@50_micro"][t]
            row[f"{t[:4]}_notag_truth_recall@50"] = None if mt["notag"] is None else round(mt["notag"], 5)
            row[f"{t[:4]}_unobs_truth_recall@50"] = None if mt["unobs"] is None else round(mt["unobs"], 5)
        e = r["exposure"]
        row.update({"pool_mean": round(e["pool"], 1), "notag_pool": round(e["notag_pool"], 4), "notag_top10": round(e["notag_top10"], 4),
                    "notag_top50": round(e["notag_top50"], 4), "unobs_pool": round(e["unobs_pool"], 4),
                    "unobs_top10": round(e["unobs_top10"], 4), "pop_top10_raw": round(e["pop_top10"], 2),
                    "catalog_cov_top10": round(r["catalog_coverage_top10"]["share"], 4),
                    "catalog_distinct_top10": r["catalog_coverage_top10"]["distinct"],
                    "exposure_gini_top10": round(r["exposure_gini_top10"], 4),
                    "sec": r["elapsed_sec"], "peak_mb": r["peak_memory_mb"]})
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(FE / "compare_table.csv", index=False, encoding="utf-8")

    bases = ["B2_w05_D0_s_only", "B3_service_D1_cap_share"]
    bt = {}
    for b in bases:
        if b not in res:
            continue
        for n in res:
            if n == b:
                continue
            bt.setdefault(b, {})[n] = {f"{t}:{m}": boot(per, n, b, t, m) for t, m in BOOT_METRICS}
    (FE / "compare_boot.json").write_text(json.dumps(bt, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # F 비율 m: 5-fold CV (지속 NDCG@50, 동점이면 m=1.0 = 현재 F)
    grid = [n for n in res if n.startswith("A_D1_cap_share_m")]
    if grid:
        base = "A_D1_cap_share_m1.0"
        out = {}
        for t in ("sustained", "discovered"):
            rws = arr(per, base, t, "ndcg@50")[1]
            fo = folds(723, 5, 42)[rws]
            oof = np.empty(len(rws)); chosen = []
            for f in range(5):
                tr, te = fo != f, fo == f
                best = max(grid, key=lambda n: (round(float(arr(per, n, t, "ndcg@50")[0][tr].mean()), 12), n == base))
                chosen.append(best); oof[te] = arr(per, best, t, "ndcg@50")[0][te]
            r = paired_bootstrap(oof, arr(per, base, t, "ndcg@50")[0], 5000, 42)
            out[t] = {"folds_chosen": chosen, "oof_mean": float(oof.mean()), "base_mean": float(arr(per, base, t, "ndcg@50")[0].mean()),
                      "boot_oof_vs_m1": {k: r[k] for k in ("mean_diff", "ci_low", "ci_high", "ci_includes_zero")}}
        (FE / "cv_cap_share_m.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 사용자 그룹
    u = pd.read_parquet(kit / "users.parquet")
    u = u[u.group == "valid"].sort_values("row").reset_index(drop=True)
    u2 = pd.read_parquet(v2 / "users_v2.parquet")
    u2 = u2[u2.group == "valid"].sort_values("row").reset_index(drop=True)
    prof = u.has_profile.to_numpy(bool)
    n = u.n_valid_artist_days.to_numpy(float)
    q = np.nanquantile(n[prof], [1 / 3, 2 / 3])
    grp = np.where(~prof, "no_profile", np.where(n <= q[0], "profile_low_n", np.where(n <= q[1], "profile_mid_n", "profile_high_n")))
    cov = u2.coverage_artist_days.to_numpy(float)
    cgrp = np.where(np.isnan(cov), "cov_nan", np.where(cov < 0.5, "cov<0.5", np.where(cov < 0.75, "cov0.5-0.75", "cov>=0.75")))
    gr = []
    for name in res:
        for t in ("sustained", "discovered"):
            x, rw = arr(per, name, t, "ndcg@50")
            for gname, g in (("history", grp), ("coverage", cgrp)):
                for lv in sorted(set(g)):
                    sel = g[rw] == lv
                    gr.append({"config": name, "target": t, "grouping": gname, "group": lv, "users": int(sel.sum()),
                               "ndcg@50": round(float(x[sel].mean()), 5) if sel.any() else None})
    pd.DataFrame(gr).to_csv(FE / "group_table.csv", index=False, encoding="utf-8")
    (FE / "group_def.json").write_text(json.dumps({"n_valid_artist_days_tertiles_profile_users": q.tolist()}, indent=1), encoding="utf-8")
    cols = ["config", "sust_ndcg@6", "sust_ndcg@10", "sust_ndcg@50", "sust_recall@10", "sust_hit@10", "disc_ndcg@10", "disc_ndcg@50",
            "sust_notag_truth_recall@50", "sust_unobs_truth_recall@50", "disc_unobs_truth_recall@50", "notag_pool", "notag_top10",
            "unobs_top10", "catalog_cov_top10", "sec"]
    print(tab[cols].to_string(index=False))


def _set_out(d):
    global FE, EX
    if d:
        FE = Path(d); EX = FE / "extra"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="결과 폴더 (기본 artifacts/pipeline_audit/final_eval — git 제외)")
    a = ap.parse_args()
    _set_out(a.out_dir)
    main(Path(a.kit), Path(a.v2_dir))
