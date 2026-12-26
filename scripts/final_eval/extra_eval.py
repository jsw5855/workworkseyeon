r"""최종 평가 보완 엔진 (valid 전용). run_kit_v2.py 가 다루지 않는 비교를 같은 정답·같은 사용자·같은 정규화로 계산한다.

- 정답: 키트 v2 정답(v2 후보 240,013 기준; 지속 = LABELED·y=1, 발견 = 기준 시점 후 새로 들은 아티스트 전체)
- 사용자: valid 723명 중 해당 정답이 있는 사용자 (지속 429, 발견 710). 모든 설정에서 같은 사용자 집합
- 정규화: 사용자별 후보 풀 안 pct_n (run_kit_v2 와 같음). 결측 정책은 hamo.recommend.missing.apply_missing_policy
- 후보 풀:
    D0 old    = 태그 ∧ S 관측 (v1 후보 5,700)
    D1 S_obs  = S 관측 전체 (태그 없는 1,413 포함 = 7,113, 현재 서비스와 같은 '지속률 근거 있는 것만')
    D2 tagged = 태그 있는 전체 (52,167) — S 미관측은 평가판 prior 로 수축한 S (low_support) 또는 μ (unobserved)
    D3 all    = v2 전체 (240,013)
- 발견 경로(reserve r): 기본 순서를 유지하되 앞 p 개 중 S 미관측 후보가 최소 round(r·p) 개 (각 묶음 안은 기본 순서)
- K: 10/20/50 + 플레이리스트 길이 K=6 (데모 서비스 30분 플레이리스트의 아티스트 수 중앙값 6)

    .venv\Scripts\python.exe -B artifacts\pipeline_audit\final_eval\code\extra_eval.py --kit <v1> --v2-dir <v2> [--only NAME ...] [--force]

설정별 결과: final_eval/extra/<name>.json (+ peruser/<name>.npz: 가명 행 번호별 지표, git 제외). 이미 있으면 건너뛴다(재실행 가능).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hamo.audit.metrics import _disc, paired_bootstrap, peak_memory_mb  # noqa: E402
from hamo.models.prior import shrink  # noqa: E402
from hamo.recommend.missing import apply_missing_policy, cap_share_order  # noqa: E402
from hamo.recommend.normalize import normalize  # noqa: E402

OUT = ROOT / "artifacts" / "pipeline_audit" / "final_eval" / "extra"
KS = (6, 10, 20, 50)
NORM, SEED, NBOOT = "pct_n", 42, 5000


# ------------------------------------------------------------------ 데이터
class Data:
    def __init__(self, kit: Path, v2: Path, group: str = "valid"):
        t0 = time.time()
        self.group = group
        self.c = pd.read_parquet(v2 / "candidates_v2.parquet").sort_values("col").reset_index(drop=True)
        z = dict(np.load(v2 / f"{group}_v2.npz"))
        self.S_obs = z["S"].astype(np.float64)
        self.POP = z["POP"].astype(np.float64)
        self.P = np.concatenate([np.load(p)["P"] for p in sorted(v2.glob(f"{group}_v2_P*.npz"))], axis=0)
        self.nu, self.nc = self.P.shape
        csr = lambda n: [z[f"{n}_indices"][z[f"{n}_indptr"][i]:z[f"{n}_indptr"][i + 1]] for i in range(self.nu)]  # noqa: E731
        self.known, self.sus, self.disc = csr("known"), csr("sus"), csr("disc")
        u = pd.read_parquet(kit / "users.parquet")
        self.users = u[u.group == group].sort_values("row").reset_index(drop=True)
        u2 = pd.read_parquet(v2 / "users_v2.parquet")
        self.users2 = u2[u2.group == group].sort_values("row").reset_index(drop=True)
        self.has_p = self.users.has_profile.to_numpy(bool)
        self.has_tag = self.c.has_tag_vector.to_numpy(bool)
        self.s_obs = self.c.s_observed.to_numpy(bool)
        pr = pd.read_parquet(v2 / "prior_eval_alpha.parquet")
        self.mu = float(pr.global_mu.iloc[0])
        m = self.c[["artist_key"]].merge(pr[["artist_key", "n_eff", "k_eff", "prior_status"]], on="artist_key", how="left")
        self.n_eff, self.k_eff = m.n_eff.to_numpy(float), m.k_eff.to_numpy(float)
        self.in_prior = np.isfinite(self.n_eff)
        self.prior_status = m.prior_status.fillna("absent").to_numpy()
        zr = np.load(v2 / f"{group}_P_recent.npz")
        self.P_recent = {k: zr[k] for k in zr.files if k.startswith("P_")}      # v1 후보 5,700 열 기준
        self.n1 = next(iter(self.P_recent.values())).shape[1]
        self.load_sec = time.time() - t0

    def user_w(self, cfg: dict) -> np.ndarray:
        """사용자별 w. conf 설정이 있으면 hamo.recommend.confidence.confidence_weight_array (X2 와 같은 구현)."""
        if not cfg.get("conf"):
            return np.full(self.nu, float(cfg.get("w", 0.5)))
        from hamo.recommend.confidence import confidence_weight_array
        c = cfg["conf"]
        cov = self.users2[c["cov_col"]].to_numpy(float) if c.get("cov_col") else None
        return confidence_weight_array(self.users.n_valid_artist_days.to_numpy(float), None, cov,
                                       {k: v for k, v in c.items() if k != "cov_col"})[0]

    def S_prior(self, alpha: float) -> np.ndarray:
        s = np.full(self.nc, self.mu)
        s[self.in_prior] = shrink(self.k_eff[self.in_prior], self.n_eff[self.in_prior], self.mu, alpha)
        return s

    def pool_mask(self, pool: str) -> np.ndarray:
        return {"D0": self.has_tag & self.s_obs, "D1": self.s_obs, "D2": self.has_tag,
                "D3": np.ones(self.nc, bool)}[pool]


# ------------------------------------------------------------------ 순서
def min_share_merge(order: np.ndarray, target: np.ndarray, share: float) -> np.ndarray:
    """기본 순서에서 앞 p 개 중 target 이 최소 round(share·p) 개 (묶음 안 순서 유지, 할당 뒤에는 기본 순서)."""
    tg = order[target[order]]
    ot = order[~target[order]]
    pos_t = {int(x): k for k, x in enumerate(order)}
    out, i, j = [], 0, 0
    while i < len(tg) or j < len(ot):
        need = i < math.floor(share * (len(out) + 1) + 0.5)
        if i < len(tg) and (need or j >= len(ot) or pos_t[int(tg[i])] < pos_t[int(ot[j])]):
            out.append(tg[i]); i += 1
        else:
            out.append(ot[j]); j += 1
    return np.asarray(out, dtype=np.int64)


def user_order(d: Data, i: int, cfg: dict, S_full: np.ndarray, topn: int = 50, w_user=None) -> tuple[np.ndarray, dict]:
    pool = d.pool_mask(cfg["pool"]).copy()
    pool[d.known[i]] = False
    idx = np.flatnonzero(pool)
    info = {"pool": len(idx)}
    if not len(idx):
        return idx, info
    if cfg.get("mode") == "popularity":
        popn = normalize(d.POP[idx], NORM)
        order = np.lexsort((idx, -popn))
        return idx[order[:topn]], info
    Sn = normalize(S_full[idx], NORM)
    w = float(cfg.get("w", 0.5)) if w_user is None else float(w_user[i])
    if not d.has_p[i]:
        order = np.lexsort((idx, -Sn))
    else:
        Pr = d.P[i, idx].astype(np.float64)
        miss = ~np.isfinite(Pr) | ~d.has_tag[idx]
        Pn = normalize(np.where(miss, np.nan, Pr), NORM)
        if cfg.get("p_recent"):            # X4 와 같은 혼합: λ·P_recent* + (1−λ)·P*, 최근 기록 없는 칸은 전체 P*
            key, lam = cfg["p_recent"]
            pr = np.full(len(idx), np.nan)
            v1c = idx < d.n1
            pr[v1c] = d.P_recent[key][i, idx[v1c]]
            Prn = normalize(np.where(miss, np.nan, pr), NORM)
            Prn = np.where(np.isfinite(Prn), Prn, Pn)
            Pn = lam * Prn + (1 - lam) * Pn
        popn = normalize(d.POP[idx], NORM)
        RA = np.where(miss, Sn, w * np.nan_to_num(Pn) + (1 - w) * Sn)
        pol = cfg.get("policy", "s_only")
        if pol == "cap_share_m":            # F 변형: 결측 허용 비율 = m × 풀 결측 비율 (m=1 이면 기존 F 와 같음)
            base, _, _ = apply_missing_policy("s_only", RA, Sn, Pn, miss, w, tie=idx.tolist(), pop=popn)
            order = cap_share_order(RA, miss, base, share=float(cfg["m"]) * float(miss.mean())) if miss.any() else base
        else:
            order, _, _ = apply_missing_policy(pol, RA, Sn, Pn, miss, w, tie=idx.tolist(), pop=popn)
        order = np.asarray(order, dtype=np.int64)
    if cfg.get("reserve"):
        order = min_share_merge(order, ~d.s_obs[idx], float(cfg["reserve"]))
    return idx[order[:topn]], info


# ------------------------------------------------------------------ 지표
def list_metrics(top: np.ndarray, rel: set) -> dict:
    out = {}
    g = np.fromiter((1.0 if int(j) in rel else 0.0 for j in top), float, len(top))
    for k in KS:
        gk = g[:k]
        d = _disc(k)[:len(gk)]
        h = gk.sum()
        out[f"recall@{k}"] = h / len(rel)
        out[f"hit@{k}"] = float(h > 0)
        out[f"ndcg@{k}"] = float((gk * d).sum() / _disc(k)[:min(len(rel), k)].sum())
    return out


def run_config(d: Data, name: str, cfg: dict) -> dict:
    t0 = time.time()
    # S: 관측 S 만(미관측 = 후보 아님) 또는 평가판 prior 로 수축한 S (미관측 low_support 포함, prior 에 없으면 μ)
    S_full = np.where(d.s_obs, d.S_obs, np.nan) if cfg.get("S", "obs") == "obs" else d.S_prior(float(cfg.get("alpha", 100)))
    per = {t: {} for t in ("sustained", "discovered")}
    extra = {k: [] for k in ("pool", "notag_pool", "notag_top10", "notag_top50", "unobs_pool", "unobs_top10", "unobs_top50",
                             "pop_top10")}
    tops = np.full((d.nu, 10), -1, dtype=np.int64)
    w_user = d.user_w(cfg)
    miss_hits = {t: {"notag": [0, 0], "unobs": [0, 0]} for t in ("sustained", "discovered")}
    for i in range(d.nu):
        top, info = user_order(d, i, cfg, S_full, w_user=w_user)
        pool = d.pool_mask(cfg["pool"]).copy()
        pool[d.known[i]] = False
        np_ = int(pool.sum())
        extra["pool"].append(np_)
        extra["notag_pool"].append(float((pool & ~d.has_tag).sum() / np_) if np_ else np.nan)
        extra["unobs_pool"].append(float((pool & ~d.s_obs).sum() / np_) if np_ else np.nan)
        for k in (10, 50):
            tk = top[:k]
            extra[f"notag_top{k}"].append(float((~d.has_tag[tk]).mean()) if len(tk) else np.nan)
            extra[f"unobs_top{k}"].append(float((~d.s_obs[tk]).mean()) if len(tk) else np.nan)
        extra["pop_top10"].append(float(np.mean(d.POP[top[:10]])) if len(top) else np.nan)
        tops[i, :min(10, len(top))] = top[:10]
        t50 = set(top[:50].tolist())
        for t, rel_all in (("sustained", d.sus), ("discovered", d.disc)):
            rel = set(rel_all[i].tolist())
            if not rel:
                continue
            m = list_metrics(top, rel)
            for k, v in m.items():
                per[t].setdefault(k, []).append(v)
            per[t].setdefault("rows", []).append(i)
            for kind, mask in (("notag", ~d.has_tag), ("unobs", ~d.s_obs)):
                r = [j for j in rel if mask[j]]
                miss_hits[t][kind][0] += sum(j in t50 for j in r)
                miss_hits[t][kind][1] += len(r)
    per = {t: {k: np.asarray(v) for k, v in p.items()} for t, p in per.items()}
    summ = {t: {k: float(v.mean()) for k, v in p.items() if k != "rows"} | {"users": int(len(p["rows"]))}
            for t, p in per.items()}
    ex = {k: float(np.nanmean(v)) for k, v in extra.items()}
    valid_tops = tops[tops >= 0]
    pool_union = int(d.pool_mask(cfg["pool"]).sum())
    res = {"name": name, "cfg": cfg, "summary": summ, "exposure": ex,
           "missing_truth_recall@50_micro": {t: {k: (v[0] / v[1] if v[1] else None) for k, v in mh.items()}
                                             | {f"{k}_truth_n": v[1] for k, v in mh.items()} for t, mh in miss_hits.items()},
           "catalog_coverage_top10": {"distinct": int(len(np.unique(valid_tops))), "pool": pool_union,
                                      "share": float(len(np.unique(valid_tops)) / pool_union)},
           "exposure_gini_top10": _gini(np.bincount(valid_tops, minlength=d.nc)[d.pool_mask(cfg["pool"])]),
           "artist_diversity_note": "아티스트 단위 평가라 상위 K 는 모두 서로 다른 아티스트 (목록 안 다양성은 정의상 K/K)",
           "elapsed_sec": round(time.time() - t0, 1), "peak_memory_mb": peak_memory_mb()}
    return res, per, tops


def _gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


# ------------------------------------------------------------------ 설정
POLS = ("s_only", "neutral", "rescale", "interleave", "impute", "cap_share")
CONFIGS: dict[str, dict] = {
    "B1_popularity_D0": {"pool": "D0", "mode": "popularity"},
    "B1_popularity_D1": {"pool": "D1", "mode": "popularity"},
    "B2_w05_D0_s_only": {"pool": "D0", "policy": "s_only"},                 # 기존 W4 (v1 후보)
    "B3_service_D1_cap_share": {"pool": "D1", "policy": "cap_share"},       # 현재 서비스 기본 (S 관측 후보 + F)
    **{f"A_D1_{p}": {"pool": "D1", "policy": p} for p in POLS},             # A: 실제 태그 결측 후보 (D1 의 1,413)
    **{f"A_D1_cap_share_m{m}": {"pool": "D1", "policy": "cap_share_m", "m": m} for m in (0.25, 0.5, 0.75, 1.0)},
    "D2_tagged_S_prior_cap_share": {"pool": "D2", "policy": "cap_share", "S": "prior", "alpha": 100},
    "D3_all_S_prior_cap_share": {"pool": "D3", "policy": "cap_share", "S": "prior", "alpha": 100},
    "D3_all_S_prior_s_only": {"pool": "D3", "policy": "s_only", "S": "prior", "alpha": 100},
    "D2_reserve0.1": {"pool": "D2", "policy": "cap_share", "S": "prior", "alpha": 100, "reserve": 0.1},
    "D2_reserve0.2": {"pool": "D2", "policy": "cap_share", "S": "prior", "alpha": 100, "reserve": 0.2},
    "B1_popularity_D2": {"pool": "D2", "mode": "popularity"},
    # 통합: 검증된 개선(F 비율 m=0.25) 위에 개별로 기각된 개선을 더해 본다 (X2/X4/X7 CV 에서 가장 자주 고른 설정)
    "I_plus_recent_hl30_b0.75": {"pool": "D1", "policy": "cap_share_m", "m": 0.25, "p_recent": ("P_hl30", 0.75)},
    "I_plus_alpha200": {"pool": "D1", "policy": "cap_share_m", "m": 0.25, "S": "prior", "alpha": 200},
    "I_plus_conf_n_k50": {"pool": "D1", "policy": "cap_share_m", "m": 0.25,
                          "conf": {"source": "n", "k": 50, "coverage_floor": 0.0, "w_max": 0.5}},
    "I_all": {"pool": "D1", "policy": "cap_share_m", "m": 0.25, "p_recent": ("P_hl30", 0.75), "S": "prior", "alpha": 200,
              "conf": {"source": "n", "k": 50, "coverage_floor": 0.0, "w_max": 0.5}},
    "I_D0_all": {"pool": "D0", "policy": "s_only", "p_recent": ("P_hl30", 0.75), "S": "prior", "alpha": 200,
                 "conf": {"source": "n", "k": 50, "coverage_floor": 0.0, "w_max": 0.5}},
    "B1_popularity_D3": {"pool": "D3", "mode": "popularity"},
}


def main(kit: Path, v2: Path, only: list[str] | None, force: bool, group: str = "valid", manifest: Path | None = None):
    global OUT
    if group == "test":
        # test 는 SELECTION_MANIFEST 로 고정한 설정만, 1회만 (출력 폴더가 있으면 거부)
        if manifest is None:
            raise SystemExit("test 평가는 --selection-manifest 가 필요합니다")
        import hashlib
        man = json.loads(Path(manifest).read_text(encoding="utf-8"))
        out = ROOT / man["test_once"]["out_dir"]
        if out.exists():
            raise SystemExit(f"test 결과가 이미 있습니다 — 1회만 평가합니다: {out}")
        only = list(man["test_once"]["configs"])
        force = True
        OUT = out
        OUT.mkdir(parents=True)
        (OUT / "TEST_RUN.json").write_text(json.dumps({"manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
                                                        "configs": only, "note": man["test_once"]["note"],
                                                        "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "peruser").mkdir(exist_ok=True)
    d = Data(kit, v2, group)
    print(f"loaded {d.nu}x{d.nc} in {d.load_sec:.1f}s", flush=True)
    for name, cfg in CONFIGS.items():
        if only and name not in only:
            continue
        f = OUT / f"{name}.json"
        if f.exists() and not force:
            print("skip", name, flush=True)
            continue
        res, per, tops = run_config(d, name, cfg)
        np.savez_compressed(OUT / "peruser" / f"{name}.npz", tops10=tops,
                            **{f"{t}__{k}": v for t, p in per.items() for k, v in p.items()})
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(f)
        s = res["summary"]
        print(f"{name}: sus ndcg@50={s['sustained']['ndcg@50']:.4f} disc ndcg@50={s['discovered']['ndcg@50']:.4f} "
              f"sus R@10={s['sustained']['recall@10']:.4f} ({res['elapsed_sec']}s)", flush=True)


def _set_out(d):
    global OUT
    if d:
        OUT = Path(d) / "extra"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--group", default="valid", choices=["valid", "test"])
    ap.add_argument("--selection-manifest", default=None)
    ap.add_argument("--out-dir", default=None, help="결과 폴더 (기본 artifacts/pipeline_audit/final_eval — git 제외)")
    a = ap.parse_args()
    _set_out(a.out_dir)
    main(Path(a.kit), Path(a.v2_dir), a.only, a.force, a.group, Path(a.selection_manifest) if a.selection_manifest else None)
