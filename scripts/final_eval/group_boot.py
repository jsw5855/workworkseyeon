r"""채택 후보(F m=0.25) vs 현재 서비스(F m=1)·기존 W4(D0) 의 사용자 그룹별 paired bootstrap. 출력: final_eval/group_boot.csv"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hamo.audit.metrics import paired_bootstrap  # noqa: E402
FE = ROOT / "artifacts" / "pipeline_audit" / "final_eval"


def main(kit: Path, v2: Path):
    u = pd.read_parquet(kit / "users.parquet"); u = u[u.group == "valid"].sort_values("row").reset_index(drop=True)
    u2 = pd.read_parquet(v2 / "users_v2.parquet"); u2 = u2[u2.group == "valid"].sort_values("row").reset_index(drop=True)
    prof = u.has_profile.to_numpy(bool); n = u.n_valid_artist_days.to_numpy(float)
    q = np.nanquantile(n[prof], [1 / 3, 2 / 3])
    hist = np.where(~prof, "no_profile", np.where(n <= q[0], "low_n", np.where(n <= q[1], "mid_n", "high_n")))
    cov = u2.coverage_artist_days.to_numpy(float)
    covg = np.where(np.isnan(cov), "cov_nan", np.where(cov < 0.5, "cov<0.5", np.where(cov < 0.75, "cov0.5-0.75", "cov>=0.75")))
    L = lambda nm: np.load(FE / "extra" / "peruser" / f"{nm}.npz")  # noqa: E731
    rows = []
    for a, b in (("A_D1_cap_share_m0.25", "B3_service_D1_cap_share"), ("A_D1_cap_share_m0.25", "B2_w05_D0_s_only"),
                 ("B1_popularity_D0", "B2_w05_D0_s_only")):
        za, zb = L(a), L(b)
        for t in ("sustained", "discovered"):
            rw = za[f"{t}__rows"]; xa, xb = za[f"{t}__ndcg@50"], zb[f"{t}__ndcg@50"]
            for gname, g in (("all", np.array(["all"] * len(u))), ("history", hist), ("coverage", covg)):
                for lv in sorted(set(g)):
                    s = g[rw] == lv
                    if s.sum() < 10:
                        rows.append({"a": a, "b": b, "target": t, "grouping": gname, "group": lv, "users": int(s.sum()), "note": "표본 10명 미만 — 생략"}); continue
                    r = paired_bootstrap(xa[s], xb[s], 5000, 42)
                    rows.append({"a": a, "b": b, "target": t, "grouping": gname, "group": lv, "users": int(s.sum()),
                                 "mean_diff": round(r["mean_diff"], 5), "ci_low": round(r["ci_low"], 5), "ci_high": round(r["ci_high"], 5),
                                 "ci_includes_zero": r["ci_includes_zero"]})
    df = pd.DataFrame(rows); df.to_csv(FE / "group_boot.csv", index=False, encoding="utf-8")
    print(df[df.target == "sustained"].drop(columns=["target"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="결과 폴더 (기본 artifacts/pipeline_audit/final_eval — git 제외)")
    a = ap.parse_args()
    if a.out_dir:
        FE = Path(a.out_dir)
    main(Path(a.kit), Path(a.v2_dir))
