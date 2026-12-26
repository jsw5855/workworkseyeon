r"""E: 지속률 수축계수 α 의 W2 확률 예측 성능 (valid 라벨, 평가판 prior = train 사용자). 선택은 valid 5-fold CV.

    .venv\Scripts\python.exe -B artifacts\pipeline_audit\final_eval\code\w2_alpha_eval.py --v2-dir <v2>
출력: final_eval/E_w2_alpha.json, E_w2_alpha.csv (집계만)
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
from hamo.models.prior import ece, evaluate_w2_probability, shrink  # noqa: E402

OUT = ROOT / "artifacts" / "pipeline_audit" / "final_eval"
ALPHAS = (50, 100, 200, 500, 1000, 2000)


def main(v2: Path):
    pr = pd.read_parquet(v2 / "prior_eval_alpha.parquet")
    lab = pd.read_parquet(v2 / "w2_valid_labels.parquet")
    lab = lab[lab.status == "LABELED"].reset_index(drop=True)
    out = {"labeled_rows": len(lab), "users": int(lab.row.nunique()), "positive_rate": float(lab.y.mean()),
           "prior_version": pr.version.iloc[0], "file_alpha": float(pr.alpha.iloc[0]), "variants": {}}
    for name, sub in (("all_labeled", lab), ("exclude_abnormal", lab[~lab.flag_abnormal.astype(bool)].reset_index(drop=True))):
        rows = evaluate_w2_probability(pr, sub[["artist_key", "y"]], ALPHAS)
        out["variants"][name] = {"n": len(sub), "by_alpha": rows}
    # 사용자 paired bootstrap (Brier 사용자 평균 차이) + 5-fold CV 선택 (Brier 최소)
    mu = float(pr.global_mu.iloc[0])
    m = lab[["row", "artist_key", "y"]].merge(pr[["artist_key", "n_eff", "k_eff"]], on="artist_key", how="left")
    obs = m.n_eff.notna().to_numpy()
    y = m.y.to_numpy(float)
    users = np.sort(m.row.unique())
    uidx = np.searchsorted(users, m.row.to_numpy())
    per = {}
    for a in ALPHAS:
        s = np.full(len(m), mu)
        s[obs] = shrink(m.k_eff[obs], m.n_eff[obs], mu, a)
        se = (s - y) ** 2
        per[a] = np.bincount(uidx, se, len(users)) / np.bincount(uidx, minlength=len(users))   # 사용자별 평균 Brier
        out.setdefault("ece_by_alpha", {})[a] = ece(y, s)
    base = 100
    out["boot_user_mean_brier_vs_alpha100"] = {
        a: {k: v for k, v in paired_bootstrap(per[a], per[base], 5000, 42).items()
            if k in ("mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "ci_includes_zero")} for a in ALPHAS if a != base}
    fo = folds(723, 5, 42)[users]
    chosen, oof = [], np.empty(len(users))
    for f in range(5):
        tr, te = fo != f, fo == f
        best = min(ALPHAS, key=lambda a: (round(float(per[a][tr].mean()), 12), a != base))
        chosen.append(best)
        oof[te] = per[best][te]
    out["cv"] = {"folds_chosen": chosen, "oof_mean_brier": float(oof.mean()), "alpha100_mean_brier": float(per[base].mean()),
                 "boot_oof_vs_alpha100": {k: v for k, v in paired_bootstrap(oof, per[base], 5000, 42).items()
                                          if k in ("mean_diff", "ci_low", "ci_high", "ci_includes_zero")},
                 "note": "Brier 는 낮을수록 좋음 (mean_diff<0 = 개선)"}
    (OUT / "E_w2_alpha.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.DataFrame([{**r, "variant": v} for v, d in out["variants"].items() for r in d["by_alpha"]]).to_csv(
        OUT / "E_w2_alpha.csv", index=False, encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "variants"}, ensure_ascii=False, indent=1, default=float))
    print(pd.read_csv(OUT / "E_w2_alpha.csv").to_string(index=False))


def _set_out(d):
    global OUT
    if d:
        OUT = Path(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="결과 폴더 (기본 artifacts/pipeline_audit/final_eval — git 제외)")
    a = ap.parse_args()
    _set_out(a.out_dir)
    main(Path(a.v2_dir))
