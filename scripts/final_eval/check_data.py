r"""키트 v2 독립 데이터 검사 (러너 계약 검사와 별도). valid 그룹만 계산한다 (test 는 파일 존재·해시만).

    $env:PYTHONDONTWRITEBYTECODE=1
    .venv\Scripts\python.exe -B artifacts\pipeline_audit\final_eval\code\check_data.py --kit <v1> --v2-dir <v2>

출력: artifacts/pipeline_audit/final_eval/data_checks.json (집계만, 사용자 id 없음)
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
OUT = ROOT / "artifacts" / "pipeline_audit" / "final_eval"


def csr(z, name):
    ip, ix = z[f"{name}_indptr"], z[f"{name}_indices"]
    return [set(ix[ip[i]:ip[i + 1]].tolist()) for i in range(len(ip) - 1)]


def main(kit: Path, v2: Path):
    out: dict = {}
    # ---------------- 사용자
    u1 = pd.read_parquet(kit / "users.parquet")
    u2 = pd.read_parquet(v2 / "users_v2.parquet")
    key = ["group", "row", "user", "n_valid_artist_days", "has_profile"]
    m = u1[key].merge(u2[key], on=["group", "row"], how="outer", suffixes=("_1", "_2"), indicator=True)
    out["users"] = {
        "v1_rows": len(u1), "v2_rows": len(u2), "only_in_one": int((m._merge != "both").sum()),
        "user_mismatch": int((m.user_1 != m.user_2).sum()),
        "n_mismatch": int((m.n_valid_artist_days_1 != m.n_valid_artist_days_2).sum()),
        "has_profile_mismatch": int((m.has_profile_1 != m.has_profile_2).sum()),
        "v2_extra_columns": sorted(set(u2.columns) - set(u1.columns)),
        "valid_coverage_artist_days": u2[u2.group == "valid"].coverage_artist_days.describe().round(4).to_dict(),
        "valid_coverage_nan": int(u2[u2.group == "valid"].coverage_artist_days.isna().sum()),
    }
    # ---------------- 후보
    c1 = pd.read_parquet(kit / "candidates.parquet").sort_values("col").reset_index(drop=True)
    c2 = pd.read_parquet(v2 / "candidates_v2.parquet").sort_values("col").reset_index(drop=True)
    n1 = len(c1)
    head = c2.iloc[:n1]
    s1col = "S_a" if "S_a" in c1.columns else None
    out["candidates"] = {
        "v1": n1, "v2": len(c2), "col_contiguous": bool((c2.col.to_numpy() == np.arange(len(c2))).all()),
        "artist_key_unique": bool(c2.artist_key.is_unique),
        "first_v1_cols_same_artist_order": bool((head.artist_key.to_numpy() == c1.artist_key.to_numpy()).all()),
        "first_v1_cols_tag_and_S": bool((head.has_tag_vector & head.s_observed).all()),
        "S_a_first_cols_equal_v1": (bool(np.allclose(head.S_a.to_numpy(), c1[s1col].to_numpy(), rtol=0, atol=1e-7))
                                     if s1col else None),
        "S_nan_iff_not_observed": bool((c2.S_a.isna() == ~c2.s_observed).all()),
        "S_zero_observed": int((c2.S_a == 0).sum()),
        "has_tag": int(c2.has_tag_vector.sum()), "s_observed": int(c2.s_observed.sum()),
        "tag_and_S": int((c2.has_tag_vector & c2.s_observed).sum()),
        "tag_only": int((c2.has_tag_vector & ~c2.s_observed).sum()),
        "S_only_no_tag": int((~c2.has_tag_vector & c2.s_observed).sum()),
        "neither": int((~c2.has_tag_vector & ~c2.s_observed).sum()),
        "prior_status_counts": c2.prior_status.value_counts().to_dict() if "prior_status" in c2 else None,
    }
    # ---------------- valid 행렬
    z1 = dict(np.load(kit / "valid.npz"))
    z2 = dict(np.load(v2 / "valid_v2.npz"))
    P1 = np.concatenate([np.load(p)["P"] for p in sorted(kit.glob("valid_P[0-9]*.npz"))], axis=0)
    P2 = np.concatenate([np.load(p)["P"] for p in sorted(v2.glob("valid_v2_P*.npz"))], axis=0)
    has_tag = c2.has_tag_vector.to_numpy(bool)
    uv = u1[u1.group == "valid"].sort_values("row")
    prof = uv.has_profile.to_numpy(bool)
    nanP = np.isnan(P2)
    out["valid_matrices"] = {
        "P_v1_shape": list(P1.shape), "P_v2_shape": list(P2.shape),
        "S_v2_first_equal_v1": bool(np.allclose(z2["S"][:n1], z1["S"], equal_nan=True)),
        "POP_v2_first_equal_v1": bool(np.allclose(z2["POP"][:n1], z1["POP"], equal_nan=True)),
        "P_v2_first_equal_v1": bool(np.array_equal(P2[:, :n1], P1, equal_nan=True)),
        "P_nan_in_untagged_cols_all": bool(nanP[:, ~has_tag].all()),
        "P_nan_in_no_profile_rows_all": bool(nanP[~prof].all()),
        "P_nan_in_tagged_profile_cells": int(nanP[np.ix_(prof, has_tag)].sum()),
        "P_exact_zero_cells_valid": int((P2[np.ix_(prof, has_tag)] == 0).sum()),
        "P_zero_is_valid_note": "태그·프로필 있는 칸의 0 은 유효값(겹치는 태그 없음), NaN 만 결측",
        "S_nan_cols": int(np.isnan(z2["S"]).sum()), "S_zero_cols": int((z2["S"] == 0).sum()),
    }
    del P1, P2, nanP
    # ---------------- 정답 정의
    s1, d1, s2, d2 = csr(z1, "sus"), csr(z1, "disc"), csr(z2, "sus"), csr(z2, "disc")
    k2 = csr(z2, "known")
    out["truth"] = {
        "sus_subset_disc_v2": all(a <= b for a, b in zip(s2, d2)),
        "v2_truth_in_v1_cols_equals_v1_truth_sus": all({x for x in a if x < n1} == b for a, b in zip(s2, s1)),
        "v2_truth_in_v1_cols_equals_v1_truth_disc": all({x for x in a if x < n1} == b for a, b in zip(d2, d1)),
        "known_disjoint_disc": all(not (a & b) for a, b in zip(k2, d2)),
        "sus_total_v1": sum(map(len, s1)), "sus_total_v2": sum(map(len, s2)),
        "disc_total_v1": sum(map(len, d1)), "disc_total_v2": sum(map(len, d2)),
        "users_with_sus_v1": sum(1 for a in s1 if a), "users_with_sus_v2": sum(1 for a in s2 if a),
    }
    by = {"tag_S": has_tag & c2.s_observed.to_numpy(bool), "tag_only": has_tag & ~c2.s_observed.to_numpy(bool),
          "S_only": ~has_tag & c2.s_observed.to_numpy(bool), "neither": ~has_tag & ~c2.s_observed.to_numpy(bool)}
    for nm, s in (("sus", s2), ("disc", d2)):
        allc = np.concatenate([np.fromiter(a, int) for a in s if a]) if any(s) else np.array([], int)
        out["truth"][f"{nm}_v2_by_candidate_type"] = {k: int(v[allc].sum()) for k, v in by.items()}
    # ---------------- 후보 밖 정답 (R4)
    om = pd.read_parquet(v2 / "valid_omitted_truth.parquet")
    out["omitted_truth"] = {
        "rows": len(om), "cols": list(om.columns),
        "reason_sum_equals_disc_outside": bool((om.n_outside_no_tag + om.n_outside_no_S + om.n_outside_both
                                                == om.n_disc_outside).all()),
        "totals": {c: int(om[c].sum()) for c in om.columns if c.startswith("n_")},
        "disc_outside_v1_in_v2_matches_v2_truth": int(sum(len({x for x in a if x >= n1}) for a in d2)),
        "sus_outside_v1_in_v2_matches_v2_truth": int(sum(len({x for x in a if x >= n1}) for a in s2)),
    }
    # ---------------- 최근 취향 (R5)
    pr = np.load(v2 / "valid_P_recent.npz")
    out["p_recent"] = {k: {"shape": list(pr[k].shape), "nan_rows": int(np.isnan(pr[k]).all(axis=1).sum())
                           if pr[k].ndim == 2 else None,
                           "min": float(np.nanmin(pr[k])) if np.isfinite(pr[k]).any() else None}
                       for k in pr.files}
    # ---------------- α prior (R3/V5)
    pa = pd.read_parquet(v2 / "prior_eval_alpha.parquet")
    a, mu = float(pa.alpha.iloc[0]), float(pa.global_mu.iloc[0])
    rec = (pa.k_eff + a * mu) / (pa.n_eff + a)
    mp = pa.set_index("artist_key")
    obs = c2[c2.s_observed]
    out["prior"] = {
        "rows": len(pa), "alpha": a, "global_mu": mu, "version": pa.version.unique().tolist(),
        "as_of": pa.as_of.astype(str).unique().tolist() if "as_of" in pa else None,
        "S_a_formula_max_err": float((rec - pa.S_a).abs().max()),
        "observed_candidates_S_matches_prior": bool(np.allclose(obs.S_a.to_numpy(), mp.loc[obs.artist_key, "S_a"].to_numpy(),
                                                                atol=1e-6)),
        "k_le_n": bool((pa.k_eff <= pa.n_eff + 1e-9).all()),
        "status_counts": pa.prior_status.value_counts().to_dict() if "prior_status" in pa else None,
        "v2_candidates_in_prior": int(c2.artist_key.isin(pa.artist_key).sum()),
    }
    wl = pd.read_parquet(v2 / "w2_valid_labels.parquet")
    out["w2_valid_labels"] = {"rows": len(wl), "cols": list(wl.columns), "status_counts": wl.status.value_counts().to_dict(),
                              "labeled_y_rate": float(wl.y.dropna().mean()), "rows_without_kit_row": int((wl.row < 0).sum()),
                              "abnormal_flagged": int(wl.flag_abnormal.sum()) if "flag_abnormal" in wl else None}
    out["notes"] = {"as_of": "2025-01-01 (manifest)", "tag_vocab_version": "mbtags_20261223 (기준 시점 이후 덤프 → 시점 누출 가능, V7 미전달)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


def _set_out(d):
    global OUT
    if d:
        OUT = Path(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="결과 폴더 (기본 artifacts/pipeline_audit/final_eval — git 제외)")
    a = ap.parse_args()
    _set_out(a.out_dir)
    main(Path(a.kit), Path(a.v2_dir))
