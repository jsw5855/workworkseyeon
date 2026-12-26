r"""통합 효과의 정직한 평가: 최근 취향 × α × 신뢰도 가중치 조합을 사용자 5-fold CV 로 고르고(train fold) held-out 에서 평가.
v1 후보 공간(5,700, 태그 ∧ S 관측) — 이 공간의 정답은 v2 정답과 같다(검사: v2 정답 ∩ v1 열 = v1 정답). 태그 결측이 없으므로
결측 정책과 독립. 격자는 X2/X4/X7 에서 후보로 오른 설정 + 기본값 (사전 고정, 아래 GRID).

    .venv\Scripts\python.exe -B artifacts\pipeline_audit\final_eval\code\cv_combo.py --kit <v1> --v2-dir <v2>
출력: final_eval/cv_combo.json, cv_combo_grid.csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hamo.audit import kit_v2 as kv  # noqa: E402
from hamo.audit.metrics import paired_bootstrap, per_user_metrics  # noqa: E402
from hamo.models.prior import w4_s_vector  # noqa: E402
from hamo.recommend.confidence import confidence_weight_array  # noqa: E402

FE = ROOT / "artifacts" / "pipeline_audit" / "final_eval"
RECENT = [None, ("P_hl30", 0.5), ("P_hl30", 0.75), ("P_hl90", 1.0), ("P_90d", 1.0), ("P_hl90", 0.5)]
ALPHA = [100, 200]
CONF = [None, {"source": "n", "k": 50, "coverage_floor": 0.0, "w_max": 0.5},
        {"source": "n_x_coverage", "k": 257, "coverage_floor": 0.0, "w_max": 0.5, "cov_col": "coverage_artist_days"}]


def name(r, a, c):
    return f"recent={'full' if r is None else f'{r[0]}x{r[1]}'}|alpha={a}|w={'fixed0.5' if c is None else c['source'] + '_k' + str(c['k'])}"


def main(kit: Path, v2: Path):
    g = kv.load_v1(kit, "valid")
    _, P, _ = (kv.normalized(M, "pct_n") for M in (g.S_raw, g.P_raw, g.POP_raw))
    pr = pd.read_parquet(v2 / "prior_eval_alpha.parquet")
    zr = kv.load_p_recent(v2, "valid")
    u2 = kv.load_users_v2(v2, "valid")
    Sn = {}
    for a in ALPHA:
        s, _ = w4_s_vector(pr, g.candidates, a)
        S = np.tile(s.astype(np.float32), (g.shape[0], 1)); S[g.known_mask] = np.nan
        Sn[a] = kv.normalized(S, "pct_n")
    Pv = {None: P}
    for r in RECENT[1:]:
        Pr = zr[r[0]].astype(np.float32).copy(); Pr[g.known_mask] = np.nan
        Prn = kv.normalized(Pr, "pct_n"); Prn = np.where(np.isfinite(Prn), Prn, P)
        Pv[r] = r[1] * Prn + (1 - r[1]) * P
    W = {}
    for c in CONF:
        if c is None:
            W[None] = 0.5
        else:
            cov = u2[c["cov_col"]].to_numpy(float) if c.get("cov_col") else None
            W[json.dumps(c, sort_keys=True)] = confidence_weight_array(g.n, None, cov, {k: v for k, v in c.items() if k != "cov_col"})[0]
    per = {"sustained": {}, "discovered": {}}
    for r, a, c in itertools.product(RECENT, ALPHA, CONF):
        R = kv.combine(Sn[a], Pv[r], g.has_p, W[None if c is None else json.dumps(c, sort_keys=True)])
        n = name(r, a, c)
        per["sustained"][n] = per_user_metrics(R, g.rel_sustained, (10, 50), "legacy")
        per["discovered"][n] = per_user_metrics(R, g.rel_discovered, (10, 50), "legacy")
    base = name(None, 100, None)
    out, grid_rows = {"grid_size": len(per["sustained"]), "baseline": base, "note":
                      "조합 후보는 X2/X4/X7 에서 오른 설정이라 약한 선택 편향이 있다. 근거는 held-out(OOF) 결과만."}, []
    for t in ("sustained", "discovered"):
        P_ = per[t]; names = list(P_)
        rows = P_[base]["rows"]
        fo = kv.folds(g.shape[0], 5, 42)[rows]
        oof = np.empty(len(rows)); chosen = []
        for f in range(5):
            tr, te = fo != f, fo == f
            best = max(names, key=lambda n: (round(float(P_[n]["ndcg@50"][tr].mean()), 12), n == base))
            chosen.append(best); oof[te] = P_[best]["ndcg@50"][te]
        b = paired_bootstrap(oof, P_[base]["ndcg@50"], 5000, 42)
        out[t] = {"folds_chosen": chosen, "oof_ndcg@50": float(oof.mean()), "baseline_ndcg@50": float(P_[base]["ndcg@50"].mean()),
                  "boot_oof_vs_baseline": {k: b[k] for k in ("mean_diff", "ci_low", "ci_high", "ci_includes_zero")},
                  "grid_max_in_sample": max((float(P_[n]["ndcg@50"].mean()), n) for n in names)}
        for n in names:
            grid_rows.append({"target": t, "config": n, "ndcg@50_in_sample": round(float(P_[n]["ndcg@50"].mean()), 5),
                              "ndcg@10_in_sample": round(float(P_[n]["ndcg@10"].mean()), 5)})
    (FE / "cv_combo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(grid_rows).to_csv(FE / "cv_combo_grid.csv", index=False, encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def _set_out(d):
    global FE
    if d:
        FE = Path(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="결과 폴더 (기본 artifacts/pipeline_audit/final_eval — git 제외)")
    a = ap.parse_args()
    _set_out(a.out_dir)
    main(Path(a.kit), Path(a.v2_dir))
