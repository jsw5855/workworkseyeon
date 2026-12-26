r"""최종 비교: valid(extra/) 와 1회 test(test_once/) 에서
 (1) 고정 설정 4개의 paired bootstrap
 (2) 전체 정답(v2 후보 밖 포함, V4) 기준 후보 생성 누락률 vs 후보 안 랭킹 성능 분리
 (3) 신규 발견 지표 분리: 신규성(인기 백분위·롱테일 비율) / 취향 적합성(P 백분위) / 지속성(S·지속 정답)

    .venv\Scripts\python.exe -B artifacts\pipeline_audit\final_eval\code\final_compare.py --kit <v1> --v2-dir <v2>
출력: final_eval/final_compare.json, final_compare_decomp.csv, final_compare_discovery.csv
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
from hamo.audit.metrics import paired_bootstrap  # noqa: E402
from hamo.recommend.normalize import normalize  # noqa: E402

FE = ROOT / "artifacts" / "pipeline_audit" / "final_eval"
CFG = {"B1_popularity_D0": "D0", "B2_w05_D0_s_only": "D0", "B3_service_D1_cap_share": "D1", "A_D1_cap_share_m0.25": "D1"}
LABEL = {"B1_popularity_D0": "인기순", "B2_w05_D0_s_only": "기존 W4 (w=0.5, 태그∧S 후보)",
         "B3_service_D1_cap_share": "현재 서비스 (F, scale 1.0)", "A_D1_cap_share_m0.25": "채택 (F, scale 0.25)"}
PAIRS = [("A_D1_cap_share_m0.25", "B3_service_D1_cap_share"), ("A_D1_cap_share_m0.25", "B2_w05_D0_s_only"),
         ("B2_w05_D0_s_only", "B1_popularity_D0"), ("A_D1_cap_share_m0.25", "B1_popularity_D0")]
MET = [("sustained", "ndcg@50"), ("sustained", "ndcg@10"), ("sustained", "ndcg@6"), ("sustained", "recall@10"),
       ("discovered", "ndcg@50"), ("discovered", "ndcg@10")]


def csr(z, n, nu):
    return [z[f"{n}_indices"][z[f"{n}_indptr"][i]:z[f"{n}_indptr"][i + 1]] for i in range(nu)]


def group_eval(kit: Path, v2: Path, group: str, res_dir: Path) -> dict:
    c = pd.read_parquet(v2 / "candidates_v2.parquet").sort_values("col").reset_index(drop=True)
    has_tag, s_obs = c.has_tag_vector.to_numpy(bool), c.s_observed.to_numpy(bool)
    pools = {"D0": has_tag & s_obs, "D1": s_obs}
    z = dict(np.load(v2 / f"{group}_v2.npz"))
    nu = len(z["known_indptr"]) - 1
    known, sus, disc = csr(z, "known", nu), csr(z, "sus", nu), csr(z, "disc", nu)
    om = pd.read_parquet(v2 / f"{group}_omitted_truth.parquet").set_index("row").reindex(range(nu)).fillna(0)
    full = {"sustained": np.array([len(sus[i]) for i in range(nu)]) + (om.n_sus_outside - om.n_sus_outside_in_v2).to_numpy(),
            "discovered": np.array([len(disc[i]) for i in range(nu)]) + (om.n_disc_outside - om.n_disc_outside_in_v2).to_numpy()}
    per = {n: dict(np.load(res_dir / "peruser" / f"{n}.npz")) for n in CFG}
    out = {"group": group, "users": nu, "boot": {}, "decomp": [], "discovery": []}
    for a, b in PAIRS:
        for t, m in MET:
            ra, rb = per[a][f"{t}__rows"], per[b][f"{t}__rows"]
            assert np.array_equal(ra, rb)
            r = paired_bootstrap(per[a][f"{t}__{m}"], per[b][f"{t}__{m}"], 5000, 42)
            out["boot"][f"{a} vs {b} | {t}:{m}"] = {k: round(float(r[k]), 5) if isinstance(r[k], float) else r[k]
                                                    for k in ("n_users", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high",
                                                              "ci_includes_zero")}
    # (2) 누락 vs 랭킹: 전체 정답 = v2 후보 안 정답 + v2 후보 밖 정답(V4 개수)
    for n, pool in CFG.items():
        pm = pools[pool]
        for t, rel in (("sustained", sus), ("discovered", disc)):
            rows = per[n][f"{t}__rows"]
            n_full = full[t][rows].astype(float)
            n_v2 = np.array([len(rel[i]) for i in rows], float)
            n_pool = np.array([int(pm[rel[i]].sum()) for i in rows], float)        # 정답 중 후보 풀 안 (들은 것은 정답에 없음)
            row = {"group": group, "config": n, "label": LABEL[n], "target": t, "users": int(len(rows)),
                   "truth_full_total": int(n_full.sum()), "truth_in_pool_total": int(n_pool.sum()),
                   "candidate_omission_rate_micro": round(1 - n_pool.sum() / n_full.sum(), 4),
                   "candidate_in_rate_macro": round(float(np.mean(n_pool / n_full)), 4)}
            for k in (10, 50):
                hits = per[n][f"{t}__recall@{k}"] * n_v2
                row[f"recall@{k}_full_truth"] = round(float(np.mean(hits / n_full)), 5)
                ok = n_pool > 0
                row[f"recall@{k}_given_in_pool"] = round(float(np.mean(hits[ok] / n_pool[ok])), 5)
                row[f"recall@{k}_v2_truth"] = round(float(per[n][f"{t}__recall@{k}"].mean()), 5)
            out["decomp"].append(row)
    # (3) 신규 발견 지표 분리 (상위 10, 아티스트 단위 — 모든 후보는 사용자가 기준 시점 전에 안 들은 아티스트)
    POPn = normalize(z["POP"].astype(float), "pct_n")                                   # 전체 v2 후보 기준 인기 백분위
    S = z["S"].astype(float)
    tail = POPn < 0.5
    P = np.concatenate([np.load(p)["P"] for p in sorted(v2.glob(f"{group}_v2_P*.npz"))], axis=0)
    u = pd.read_parquet(kit / "users.parquet")
    prof = u[u.group == group].sort_values("row").has_profile.to_numpy(bool)
    for n in CFG:
        tops = per[n]["tops10"]
        pp, tl, pf, ss, ns, nd = [], [], [], [], [], []
        for i in range(nu):
            t10 = tops[i][tops[i] >= 0]
            if not len(t10):
                continue
            pp.append(POPn[t10].mean()); tl.append(tail[t10].mean())
            ss.append(np.nanmean(S[t10]))
            ns.append(len(set(t10.tolist()) & set(sus[i].tolist())) / 10)
            nd.append(len(set(t10.tolist()) & set(disc[i].tolist())) / 10)
            if prof[i]:
                pool = pools[CFG[n]].copy(); pool[known[i]] = False
                pr = P[i, pool]
                fin = np.isfinite(pr)
                pv = P[i, t10]
                if fin.sum() > 1 and np.isfinite(pv).any():
                    srt = np.sort(pr[fin])
                    pf.append(float(np.mean(np.searchsorted(srt, pv[np.isfinite(pv)]) / len(srt))))
        out["discovery"].append({"group": group, "config": n, "label": LABEL[n],
                                 "novelty_new_artist_share": 1.0,
                                 "novelty_mean_pop_percentile": round(float(np.mean(pp)), 4),
                                 "novelty_longtail_share(pop<p50)": round(float(np.mean(tl)), 4),
                                 "taste_fit_mean_P_percentile_in_pool(profile users)": round(float(np.mean(pf)), 4) if pf else None,
                                 "sustain_mean_S_top10": round(float(np.nanmean(ss)), 4),
                                 "sustained_precision@10": round(float(np.mean(ns)), 5),
                                 "discovered_precision@10": round(float(np.mean(nd)), 5)})
    return out


def main(kit: Path, v2: Path):
    res = {"valid": group_eval(kit, v2, "valid", FE / "extra")}
    if (FE / "test_once").exists():
        res["test"] = group_eval(kit, v2, "test", FE / "test_once")
        res["test"]["limits"] = ("기존 공개 test 와 같은 사용자(독립 미사용 집합 아님). SELECTION_MANIFEST 고정 설정만 1회 평가. "
                                 "결과로 설정을 바꾸지 않음")
    (FE / "final_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.DataFrame([r for g in res.values() for r in g["decomp"]]).to_csv(FE / "final_compare_decomp.csv", index=False, encoding="utf-8")
    pd.DataFrame([r for g in res.values() for r in g["discovery"]]).to_csv(FE / "final_compare_discovery.csv", index=False,
                                                                           encoding="utf-8")
    for g, r in res.items():
        print("=====", g)
        for k, v in r["boot"].items():
            if any(m in k for m in (":ndcg@50", ":ndcg@6")):
                print(f"  {k}: {v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    pd.set_option("display.width", 300)
    print(pd.read_csv(FE / "final_compare_decomp.csv").to_string(index=False))
    print(pd.read_csv(FE / "final_compare_discovery.csv").to_string(index=False))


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
