"""키트 v2 실험 러너 (3차 D4) — 있는 파일로 할 수 있는 실험만 valid 에서 돌리고, 나머지는 BLOCKED 로 남긴다.

    $env:PYTHONDONTWRITEBYTECODE=1; $env:OMP_NUM_THREADS=4
    .venv\\Scripts\\python.exe -B scripts/run_kit_v2.py                          # 검증 + valid 실험 (새 run)
    .venv\\Scripts\\python.exe -B scripts/run_kit_v2.py --validate-only          # 검증·실행 가능 목록만
    .venv\\Scripts\\python.exe -B scripts/run_kit_v2.py --v2-dir <폴더>           # v2 파일을 키트와 다른 폴더에 둔 경우
    .venv\\Scripts\\python.exe -B scripts/run_kit_v2.py --only X1_v1_baseline X5_candidate_omission

원칙
- 기본 그룹은 valid. test 는 --allow-test 와 --selection-manifest(valid 에서 고정한 선택) 를 함께 줄 때만,
  선택된 설정 1개와 기준선만, 한 번만 계산한다 (출력 폴더가 이미 있으면 거부). 기본 실행에서는 test 를 읽지 않는다.
- 비교: 사용자 paired bootstrap 5,000회, seed 42 (hamo.audit.metrics.paired_bootstrap).
  조정하는 값(w 규칙·창·α)은 사용자 5-fold CV(seed 42) 로 고르고 held-out 값만 보고한다.
- 입력 파일이 없거나 계약·해시 검증에 실패하면 그 실험은 BLOCKED (값을 지어내지 않음).
- 출력: artifacts/pipeline_audit/phase3/kit_v2/<run_id>/ (status.json, validation.json, X*.json, *.csv, OUTPUT_SHA256SUMS.txt).
  사용자별 값은 저장하지 않는다(집계만). 키트 폴더는 읽기만 한다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hamo.audit import kit_v2 as kv  # noqa: E402
from hamo.audit.candidate_eval import KIT_V1_NOTE, evaluate_kit_matrix, evaluate_r4_counts  # noqa: E402
from hamo.audit.metrics import paired_bootstrap, per_user_metrics, summarize, topk_legacy  # noqa: E402

DEFAULT_KIT = Path(os.environ.get("HAMO_W4_KIT", Path.home() / "Desktop" / "drive-download-20261225T170706Z-1-001"))
OUT_ROOT = ROOT / "artifacts" / "pipeline_audit" / "phase3" / "kit_v2"
SEED, N_BOOT, KS, PRIMARY = 42, 5000, (10, 20, 50), "ndcg@50"
BASE_W = 0.5
NORM = "pct_n"            # 오프라인 W4 / kit_lib 정의
W4_VALID_REF = {"sustained_ndcg@50_w0.5": 0.0477}   # README: 'kl.evaluate(kl.combine(g, w=0.5), g) 지속 NDCG@50 = 0.0477'


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path,)):
        return o.as_posix()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o))


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_jsonable), encoding="utf-8")
    os.replace(t, p)


def write_csv(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    t = p.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(t, index=False, encoding="utf-8")
    os.replace(t, p)


class Blocked(RuntimeError):
    pass


# ---------------------------------------------------------------- 공통 평가
def pu(scores, rel):
    return per_user_metrics(scores, rel, KS, "legacy")


def summ(p: dict) -> dict:
    return {**summarize(p), "excluded_no_relevant": p["excluded_no_relevant"], "short_lists": p["short_lists"]}


def boot(a: dict, b: dict, metric: str = PRIMARY) -> dict:
    if not np.array_equal(a["rows"], b["rows"]):
        raise ValueError("paired bootstrap: 사용자 집합이 다름")
    r = paired_bootstrap(a[metric], b[metric], N_BOOT, SEED)
    return {k: r[k] for k in ("n_users", "n_boot", "seed", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high",
                              "ci_includes_zero", "share_better", "share_same", "share_worse")}


def cv_select(per_cfg: dict[str, dict], nu: int, baseline: str, metric: str = PRIMARY) -> dict:
    """설정별 사용자 지표(같은 rows) → 5-fold: train fold 평균 최대 설정을 held-out 에 적용 (동점이면 기준선 우선)."""
    names = list(per_cfg)
    rows = per_cfg[baseline]["rows"]
    fo = kv.folds(nu, 5, SEED)[rows]
    oof = {m: np.empty(len(rows)) for m in per_cfg[baseline] if "@" in m}
    chosen = []
    for f in range(5):
        tr, te = fo != f, fo == f
        sc = {n: float(per_cfg[n][metric][tr].mean()) for n in names}
        best = max(names, key=lambda n: (round(sc[n], 12), n == baseline))
        chosen.append(best)
        for m in oof:
            oof[m][te] = per_cfg[best][m][te]
    oof_pu = {"rows": rows, **oof}
    stab = max(chosen.count(c) for c in set(chosen))
    return {"folds_chosen": chosen, "fold_stability": stab, "oof_mean": {m: float(v.mean()) for m, v in oof.items()},
            "boot_oof_vs_baseline": boot(oof_pu, per_cfg[baseline], metric), "_oof": oof_pu}


class Env:
    def __init__(self, kit: Path, v2_dir: Path, group: str, val: dict):
        self.kit, self.v2_dir, self.group, self.val = kit, v2_dir, group, val
        self._v1 = self._v2 = None
        self._norm: dict = {}

    @property
    def v1(self) -> kv.KitMatrices:
        if self._v1 is None:
            self._v1 = kv.load_v1(self.kit, self.group)
        return self._v1

    @property
    def v2(self) -> kv.KitMatrices:
        if self._v2 is None:
            self._v2 = kv.load_v2(self.kit, self.v2_dir, self.group)
        return self._v2

    def mats(self, which: str = "v1"):
        if which not in self._norm:
            m = self.v1 if which == "v1" else self.v2
            self._norm[which] = tuple(kv.normalized(M, NORM) for M in (m.S_raw, m.P_raw, m.POP_raw))
        return self._norm[which]

    def need(self, exp: str):
        st = self.val["experiments"][exp]
        if st["state"] == "BLOCKED":
            raise Blocked("; ".join(st["blocked_by"]))
        return st


# ---------------------------------------------------------------- 실험
def x0_integrity(env: Env, **_) -> dict:
    v = env.val
    return {"status": "DONE" if v["v1"]["ok"] else "FAILED", "v1": v["v1"], "v2_hash": v["v2_hash"],
            "files": {k: {kk: f[kk] for kk in ("file", "present", "ok", "hash_ok", "errors", "warnings")}
                      for k, f in v["files"].items()}}


def _v1_configs(env: Env) -> dict[str, np.ndarray]:
    S, P, POP = env.mats("v1")
    return {"popularity": POP, "S_only": S, f"fixed_w{BASE_W}": kv.combine(S, P, env.v1.has_p, BASE_W)}


def x1_v1_baseline(env: Env, **_) -> dict:
    g = env.v1
    res, pus = {}, {}
    for name, R in _v1_configs(env).items():
        pus[name] = {t: pu(R, rel) for t, rel in (("sustained", g.rel_sustained), ("discovered", g.rel_discovered))}
        res[name] = {t: summ(p) for t, p in pus[name].items()}
    w = f"fixed_w{BASE_W}"
    out = {"status": "DONE", "group": env.group, "users": g.shape[0], "candidates": g.shape[1], "results": res,
           "boot_w05_vs_popularity_sustained": boot(pus[w]["sustained"], pus["popularity"]["sustained"]),
           "boot_w05_vs_S_only_sustained": boot(pus[w]["sustained"], pus["S_only"]["sustained"])}
    if env.group == "valid":
        got = round(res[w]["sustained"][PRIMARY], 4)
        out["reproduces_w4_valid_reference"] = {"expected": W4_VALID_REF["sustained_ndcg@50_w0.5"], "got": got,
                                                "match": got == W4_VALID_REF["sustained_ndcg@50_w0.5"]}
    out["_csv"] = [{"config": n, "target": t, **{k: v for k, v in r.items()}} for n, d in res.items() for t, r in d.items()]
    return out


def x5_candidate_omission(env: Env, **_) -> dict:
    g = env.v1
    S, P, _ = env.mats("v1")
    R = kv.combine(S, P, g.has_p, BASE_W)
    out = {"status": "DONE", "level": "artist", "note_v1": KIT_V1_NOTE, "v1": {}}
    for t, rel in (("sustained", g.rel_sustained), ("discovered", g.rel_discovered)):
        r = evaluate_kit_matrix(R, rel, KS, "legacy")
        out["v1"][t] = r["summary"]
    f = env.val["files"]["omitted_truth"]
    if not f["ok"]:
        out["status"] = "PARTIAL"
        out["r4"] = {"state": "BLOCKED", "blocked_by": f"{f['file']} " + ("없음" if not f["present"] else f"무효 {f['errors']}"),
                     "would_compute": "사용자별 후보 밖 정답 수·사유(no_tag/no_S/both/other), 후보 밖 포함 recall@K, oracle recall"}
        return out
    r4 = pd.read_parquet(env.v2_dir / f["file"])
    hits = {}
    for t, rel in (("sustained", g.rel_sustained), ("discovered", g.rel_discovered)):
        hits[t] = {}
        for k in KS:
            h = []
            for i, rs in enumerate(rel):
                s = np.where(np.isfinite(R[i]), R[i], -np.inf)
                h.append(len(set(topk_legacy(s, k).tolist()) & rs) if rs else 0)
            hits[t][k] = h
    out["r4"] = evaluate_r4_counts(r4, [len(r) for r in g.rel_sustained], [len(r) for r in g.rel_discovered], hits, KS)
    out["r4"]["state"] = "DONE"
    return out


def _local_conf_w(n, cov, cfg):
    """hamo.recommend.confidence 가 없을 때만: agent.yaml personal.confidence 정의 그대로 (source n|coverage|n_x_coverage)."""
    wn = n / (n + cfg["k"])
    has = np.isfinite(cov)
    base = wn if cfg["source"] == "n" else np.where(has, cov if cfg["source"] == "coverage" else wn * np.nan_to_num(cov), wn)
    w = np.minimum(base, cfg["w_max"])
    if cfg["source"] != "n":
        w = np.where(has & (np.nan_to_num(cov) < cfg["coverage_floor"]), 0.0, w)
    return w


def x2_coverage_weights(env: Env, fixed: str | None = None, **_) -> dict:
    env.need("X2_coverage_weights")
    g = env.v1
    S, P, _ = env.mats("v1")
    u2 = kv.load_users_v2(env.v2_dir, env.group)
    try:
        conf = importlib.import_module("hamo.recommend.confidence")
        impl = "hamo.recommend.confidence.confidence_weight_array"

        def wfun(cov, cfg):
            return conf.confidence_weight_array(g.n, None, cov, cfg)[0]
    except ImportError:
        impl = "local (agent.yaml personal.confidence 정의)"

        def wfun(cov, cfg):
            return _local_conf_w(g.n, cov, cfg)
    cfgs = {f"fixed_w{BASE_W}": None}
    for cov_col in ("coverage_artist_days", "coverage_listens"):
        for src in ("n", "coverage", "n_x_coverage"):
            if src == "n" and cov_col != "coverage_artist_days":
                continue
            for k in (50, 257, 1000):
                if src == "coverage" and k != 257:
                    continue
                for wmax in (0.5, 0.7, 1.0):
                    name = f"{src}|{cov_col if src != 'n' else '-'}|k={k}|w_max={wmax}"
                    cfgs[name] = (cov_col, {"source": src, "k": k, "coverage_floor": 0.0, "w_max": wmax})
    default_name = "n_x_coverage|coverage_artist_days|k=257|w_max=0.5"      # agent.yaml personal.confidence
    if fixed:
        cfgs = {k: v for k, v in cfgs.items() if k in (f"fixed_w{BASE_W}", fixed)}
    per, w_stats = {}, {}
    for name, spec in cfgs.items():
        if spec is None:
            w = np.full(len(g.n), BASE_W)
        else:
            w = wfun(u2[spec[0]].to_numpy(float), spec[1])
        R = kv.combine(S, P, g.has_p, w)
        per[name] = {"sustained": pu(R, g.rel_sustained), "discovered": pu(R, g.rel_discovered)}
        wp = w[g.has_p]
        w_stats[name] = {"w_p10": float(np.quantile(wp, .1)), "w_p50": float(np.median(wp)), "w_p90": float(np.quantile(wp, .9))}
    base = f"fixed_w{BASE_W}"
    rows = [{"config": n, **w_stats[n], **{f"sus_{m}": float(p["sustained"][m].mean()) for m in ("ndcg@50", "recall@50", "hit@50")},
             "disc_ndcg@50": float(p["discovered"][PRIMARY].mean())} for n, p in per.items()]
    out = {"status": "DONE", "weight_impl": impl, "baseline": base, "configs": len(cfgs), "_csv": rows}
    if fixed:
        out["fixed_selection"] = fixed
        out["boot_fixed_vs_baseline"] = boot(per[fixed]["sustained"], per[base]["sustained"])
        return out
    if default_name in per:
        out["agent_yaml_default_confidence"] = {"config": default_name,
                                                "boot_vs_baseline_sustained": boot(per[default_name]["sustained"], per[base]["sustained"])}
    cv = cv_select({n: p["sustained"] for n, p in per.items()}, len(g.n), base)
    out["cv"] = {k: v for k, v in cv.items() if not k.startswith("_")}
    cov = u2["coverage_artist_days"].to_numpy(float)
    grp = []
    bpu = per[base]["sustained"]
    for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.0001)):
        m = np.isin(bpu["rows"], np.flatnonzero(g.has_p & (cov >= lo) & (cov < hi)))
        grp.append({"coverage_artist_days": f"[{lo},{min(hi, 1)})", "sustained_users": int(m.sum()),
                    "baseline_ndcg@50": float(bpu[PRIMARY][m].mean()) if m.any() else None,
                    "cv_oof_ndcg@50": float(cv["_oof"][PRIMARY][m].mean()) if m.any() else None})
    out["coverage_groups"] = grp
    out["interpretation_rule"] = "CV held-out 평균과 bootstrap CI 만 근거. 격자 최댓값은 낙관 편향이라 보고만 함"
    return out


def _policy_scores_v2(env: Env, policy: str, w: float, mod) -> tuple[np.ndarray, dict]:
    """v2 후보에서 사용자별로 결측 정책을 적용한 점수 행렬 (-순위). 프로필 없는 사용자는 S 만 (정책 무관)."""
    g = env.v2
    Sr, Pr, POPr = g.S_raw, g.P_raw, g.POP_raw
    notag = ~g.candidates.has_tag_vector.to_numpy()
    nu, nc = Sr.shape
    out = np.full((nu, nc), np.nan)
    expo = []
    from hamo.recommend.normalize import normalize
    for i in range(nu):
        valid = np.isfinite(Sr[i])
        idx = np.flatnonzero(valid)
        if not len(idx):
            continue
        Sn = normalize(Sr[i, idx], NORM)
        if not g.has_p[i]:
            out[i, idx] = Sn
            continue
        miss = notag[idx] | ~np.isfinite(Pr[i, idx])
        Pn = normalize(np.where(miss, np.nan, Pr[i, idx]), NORM)
        popn = normalize(POPr[i, idx], NORM)
        RA = np.where(miss, Sn, w * np.nan_to_num(Pn) + (1 - w) * Sn)
        order, _, _ = mod.apply_missing_policy(policy, RA, Sn, Pn, miss, w, tie=idx.tolist(), pop=popn)
        out[i, idx[order]] = -np.arange(len(order), dtype=float)
        e = mod.exposure(order, miss, (50,))
        expo.append((e["pool_share"], e["top50_share"]))
    a = np.array(expo) if expo else np.zeros((0, 2))
    return out, {"pool_missing_share": float(a[:, 0].mean()) if len(a) else None,
                 "top50_missing_share": float(a[:, 1].mean()) if len(a) else None,
                 "exposure_ratio": float(a[:, 1].mean() / a[:, 0].mean()) if len(a) and a[:, 0].mean() > 0 else None}


def x3_missing_policy_real(env: Env, fixed: str | None = None, **_) -> dict:
    st = env.need("X3_missing_policy_real")
    if st["missing_modules"]:
        raise Blocked(f"모듈 없음: {st['missing_modules']}")
    mod = importlib.import_module("hamo.recommend.missing")
    g = env.v2
    notag = ~g.candidates.has_tag_vector.to_numpy()
    pols = list(mod.POLICIES) if not fixed else ["s_only", fixed]
    per, rows, res = {}, [], {}
    prof = np.flatnonzero(g.has_p)
    for pol in pols:
        sc, ex = _policy_scores_v2(env, pol, BASE_W, mod)
        per[pol] = {"sustained": pu(sc, g.rel_sustained), "discovered": pu(sc, g.rel_discovered)}
        # 결측(태그 없는) 정답 회수: 지속 정답 중 태그 없는 열의 recall@50 (프로필 사용자)
        mr = []
        for i in prof:
            rm = [j for j in g.rel_sustained[i] if notag[j]]
            if rm:
                s = np.where(np.isfinite(sc[i]), sc[i], -np.inf)
                top = set(topk_legacy(s, 50).tolist())
                mr.append(sum(j in top for j in rm) / len(rm))
        res[pol] = {"sustained": summ(per[pol]["sustained"]), "discovered": summ(per[pol]["discovered"]), **ex,
                    "missing_truth_recall@50": float(np.mean(mr)) if mr else None, "users_with_missing_truth": len(mr)}
    for pol in pols:
        res[pol]["boot_vs_s_only"] = None if pol == "s_only" else boot(per[pol]["sustained"], per["s_only"]["sustained"])
        rows.append({"policy": pol, "sus_ndcg@50": res[pol]["sustained"][PRIMARY], "sus_recall@50": res[pol]["sustained"]["recall@50"],
                     "disc_ndcg@50": res[pol]["discovered"][PRIMARY], "exposure_ratio": res[pol]["exposure_ratio"],
                     "top50_missing_share": res[pol]["top50_missing_share"], "missing_truth_recall@50": res[pol]["missing_truth_recall@50"],
                     **({} if res[pol]["boot_vs_s_only"] is None else
                        {k: res[pol]["boot_vs_s_only"][k] for k in ("mean_diff", "ci_low", "ci_high")})})
    return {"status": "DONE", "w": BASE_W, "candidates_v2": int(len(notag)), "no_tag_candidates": int(notag.sum()),
            "results": res, "_csv": rows,
            "note": "정책은 미리 정한 6개(A~F) 고정 비교 — 조정 값 없음. 다중 비교이므로 CI 만으로 채택하지 않음"}


def x4_recent_taste(env: Env, fixed: str | None = None, **_) -> dict:
    env.need("X4_recent_taste")
    f = env.val["files"]["P_recent"]
    space = f["info"].get("candidate_space", "v1")
    if space == "v2" and env.val["experiments"]["X6_candidate_generation"]["state"] == "BLOCKED":
        raise Blocked("P_recent 이 v2 후보 기준인데 v2 키트가 없음/무효")
    g = env.v1 if space == "v1" else env.v2
    S, P, _ = env.mats(space)
    z = kv.load_p_recent(env.v2_dir, env.group)
    variants = {"full_P": P}
    fallback = {}
    for key in kv.P_RECENT_KEYS:
        if key not in z:
            continue
        Pr = z[key].astype(np.float32).copy()
        Pr[g.known_mask] = np.nan
        Pn = kv.normalized(Pr, NORM)
        empty = ~np.isfinite(Pn).any(axis=1) & g.has_p
        fallback[key] = int(empty.sum())
        Pn = np.where(np.isfinite(Pn), Pn, P)            # 최근 기록이 없는 칸은 전체 P (값을 지어내지 않음)
        variants[f"{key}|replace"] = Pn
        for lam in (0.25, 0.5, 0.75):
            variants[f"{key}|blend{lam}"] = lam * Pn + (1 - lam) * P
    if fixed:
        variants = {k: v for k, v in variants.items() if k in ("full_P", fixed)}
    per = {n: {"sustained": pu(kv.combine(S, Pv, g.has_p, BASE_W), g.rel_sustained),
               "discovered": pu(kv.combine(S, Pv, g.has_p, BASE_W), g.rel_discovered)} for n, Pv in variants.items()}
    rows = [{"variant": n, **{f"sus_{m}": float(p["sustained"][m].mean()) for m in ("ndcg@50", "recall@50")},
             "disc_ndcg@50": float(p["discovered"][PRIMARY].mean()),
             **({} if n == "full_P" else {k: v for k, v in boot(p["sustained"], per["full_P"]["sustained"]).items()
                                          if k in ("mean_diff", "ci_low", "ci_high")})} for n, p in per.items()]
    out = {"status": "DONE", "candidate_space": space, "w": BASE_W, "rows_without_recent_P_fallback_full": fallback,
           "n_recent": {k: {"users_gt0": int((z[k] > 0).sum()), "median": float(np.median(z[k]))} for k in kv.P_RECENT_N if k in z},
           "_csv": rows}
    if fixed:
        out["fixed_selection"] = fixed
        out["boot_fixed_vs_full"] = boot(per[fixed]["sustained"], per["full_P"]["sustained"])
        return out
    cv = cv_select({n: p["sustained"] for n, p in per.items()}, g.shape[0], "full_P")
    out["cv"] = {k: v for k, v in cv.items() if not k.startswith("_")}
    return out


def x6_candidate_generation(env: Env, **_) -> dict:
    env.need("X6_candidate_generation")
    g = env.v2
    c = g.candidates
    conds = {"old_tag_and_S": (c.has_tag_vector & c.s_observed).to_numpy(), "new_S_observed": c.s_observed.to_numpy()}
    res, per = {}, {}
    for name, cols in conds.items():
        S = g.S_raw.copy(); P = g.P_raw.copy()
        S[:, ~cols] = np.nan; P[:, ~cols] = np.nan
        Sn, Pn = kv.normalized(S, NORM), kv.normalized(P, NORM)
        # 정책 A(S_only): 태그 없는 후보는 S* 만
        R = np.where(np.isnan(Pn) & ~np.isnan(Sn), Sn, BASE_W * np.nan_to_num(Pn) + (1 - BASE_W) * Sn)
        R = np.where(g.has_p[:, None], R, Sn)
        R[np.isnan(Sn)] = np.nan
        res[name] = {"candidates": int(cols.sum())}
        per[name] = {}
        for t, rel in (("sustained", g.rel_sustained), ("discovered", g.rel_discovered)):
            ce = evaluate_kit_matrix(R, rel, KS, "legacy")["summary"]
            per[name][t] = pu(R, rel)
            res[name][t] = {"ranking": summ(per[name][t]),
                            "candidate_stage": {k: ce.get(k) for k in ("in_rate_micro", "in_rate_macro", "oracle_recall_pool",
                                                                       "oracle_recall@50", "recall_given_in_pool@50", "recall@50")}}
    out = {"status": "DONE", "w": BASE_W, "missing_policy": "s_only (A)", "results": res,
           "boot_new_vs_old_sustained": boot(per["new_S_observed"]["sustained"], per["old_tag_and_S"]["sustained"]),
           "boot_new_vs_old_discovered": boot(per["new_S_observed"]["discovered"], per["old_tag_and_S"]["discovered"]),
           "note": "정답은 v2 후보 공간 기준(R1). old 는 같은 정답에서 v1 조건 후보만 남긴 것 → 후보 단계 누락이 지표에 그대로 반영됨"}
    out["_csv"] = [{"condition": n, "target": t, "candidates": r["candidates"], **r[t]["ranking"],
                    **{f"cand_{k}": v for k, v in r[t]["candidate_stage"].items()}} for n, r in res.items()
                   for t in ("sustained", "discovered")]
    return out


def x7_alpha_expansion(env: Env, fixed: str | None = None, **_) -> dict:
    st = env.need("X7_alpha_expansion")
    if st["missing_modules"]:
        raise Blocked(f"모듈 없음: {st['missing_modules']}")
    prior_mod = importlib.import_module("hamo.models.prior")
    g = env.v1
    pr = pd.read_parquet(env.v2_dir / "prior_eval_alpha.parquet")
    a0 = float(pr.alpha.iloc[0])
    alphas = sorted({a0, 200.0, 500.0, 1000.0, 2000.0})
    if fixed:
        alphas = sorted({a0, float(fixed)})
    _, P, _ = env.mats("v1")
    per, rows, cons = {}, [], {}
    for a in alphas:
        s, status = prior_mod.w4_s_vector(pr, g.candidates, a)
        Sm = np.tile(s.astype(np.float32), (g.shape[0], 1))
        Sm[g.known_mask] = np.nan
        Sn = kv.normalized(Sm, NORM)
        name = f"alpha={a:g}"
        if a == a0:
            d = np.abs(s - g.candidates.S_a.to_numpy(float))
            cons = {"file_alpha": a0, "max_abs_diff_vs_kit_S_a": float(d.max()), "unobserved_candidates": int((status != "observed").sum())}
        per[name] = {"S_only": pu(Sn, g.rel_sustained), "w05": pu(kv.combine(Sn, P, g.has_p, BASE_W), g.rel_sustained)}
    base = f"alpha={a0:g}"
    for n, p in per.items():
        rows.append({"alpha": n, "S_only_sus_ndcg@50": float(p["S_only"][PRIMARY].mean()),
                     "w05_sus_ndcg@50": float(p["w05"][PRIMARY].mean()),
                     **({} if n == base else {f"w05_{k}": v for k, v in boot(p["w05"], per[base]["w05"]).items()
                                              if k in ("mean_diff", "ci_low", "ci_high")})})
    out = {"status": "DONE", "impl": "hamo.models.prior.w4_s_vector", "consistency_at_file_alpha": cons, "_csv": rows}
    if fixed:
        out["boot_fixed_vs_file_alpha"] = boot(per[f"alpha={float(fixed):g}"]["w05"], per[base]["w05"])
        return out
    cv = cv_select({n: p["w05"] for n, p in per.items()}, g.shape[0], base)
    out["cv"] = {k: v for k, v in cv.items() if not k.startswith("_")}
    return out


def x8_track_truth(env: Env, **_) -> dict:
    env.need("X8_track_truth")
    f = env.val["files"]["track_truth"]
    return {"status": "PARTIAL", "contract": f,
            "evaluation": {"state": "BLOCKED", "blocked_by": "키트 점수는 아티스트 단위(사용자×아티스트)라 곡 단위 순위가 없음. "
                           "곡 단위 평가는 hamo.audit.service_eval(TrackTruth) 로 서비스 경로에서만 — 키트 사용자와 같은 "
                           "기준 시점 카탈로그·프로필 필요. 아티스트 정답을 곡 정답으로 바꾸지 않음"}}


EXPS = {"X0_integrity": x0_integrity, "X1_v1_baseline": x1_v1_baseline, "X2_coverage_weights": x2_coverage_weights,
        "X3_missing_policy_real": x3_missing_policy_real, "X4_recent_taste": x4_recent_taste,
        "X5_candidate_omission": x5_candidate_omission, "X6_candidate_generation": x6_candidate_generation,
        "X7_alpha_expansion": x7_alpha_expansion, "X8_track_truth": x8_track_truth}
TUNED = ("X2_coverage_weights", "X3_missing_policy_real", "X4_recent_taste", "X7_alpha_expansion")


def _git(*a) -> str:
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(DEFAULT_KIT))
    ap.add_argument("--v2-dir", default=None, help="v2 파일 폴더 (기본: 키트 폴더)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--allow-unhashed", action="store_true", help="SHA256SUMS 에 없는 v2 파일을 경고만 하고 사용")
    ap.add_argument("--allow-test", action="store_true", help="test 그룹 1회 평가 (--selection-manifest 필수)")
    ap.add_argument("--selection-manifest", default=None, help="valid 에서 고정한 선택 JSON {'selected': {실험: 설정}}")
    a = ap.parse_args(argv)
    kit = Path(a.kit)
    v2_dir = Path(a.v2_dir) if a.v2_dir else kit
    group, selected = "valid", {}
    if a.allow_test or a.selection_manifest:
        if not (a.allow_test and a.selection_manifest):
            print("test 평가는 --allow-test 와 --selection-manifest 를 함께 줘야 합니다", file=sys.stderr)
            return 2
        man = json.loads(Path(a.selection_manifest).read_text(encoding="utf-8"))
        if not isinstance(man.get("selected"), dict) or not man["selected"]:
            print("selection manifest 에 'selected' {실험: 설정} 가 없습니다", file=sys.stderr)
            return 2
        group, selected = "test", man["selected"]
    run_id = a.run_id or dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_test" if group == "test" else "")
    out = Path(a.out_root) / run_id
    if group == "test":
        msha = kv.sha256_file(Path(a.selection_manifest))
        prev = []
        for sp in Path(a.out_root).glob("*/status.json"):
            try:
                st_ = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if st_.get("group") == "test" and st_.get("selection_manifest", {}).get("sha256") == msha:
                prev.append(sp.parent.name)
        if out.exists() or prev:
            print(f"이 선택으로 test 를 이미 계산했습니다(한 번만): {prev or out}", file=sys.stderr)
            return 2
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    val = kv.validate_kit_v2(kit, v2_dir, group, a.allow_unhashed)
    write_json(out / "validation.json", val)
    status = {"run_id": run_id, "created": now(), "group": group, "kit": kit.as_posix(), "v2_dir": v2_dir.as_posix(),
              "git_head": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current"),
              "python": sys.version.split()[0], "platform": platform.platform(),
              "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
              "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "unit": "user, paired"}, "cv": {"folds": 5, "seed": SEED},
              "runnable": val["experiments"], "experiments": {},
              "inputs_sha256": {**{f"v2:{k}": v for k, v in val.get("v2_hash_checked", {}).items()}}}
    if group == "test":
        status["selection_manifest"] = {"path": a.selection_manifest, "sha256": kv.sha256_file(Path(a.selection_manifest)),
                                        "selected": selected}
    print(f"[{now()}] run {run_id} group={group} kit={kit}")
    for e, st in val["experiments"].items():
        print(f"  {e:28s} {st['state']:17s} {'; '.join(st['blocked_by'] + st['missing_modules'] + st['missing_optional'])}")
    if not a.validate_only:
        env = Env(kit, v2_dir, group, val)
        todo = a.only or list(EXPS)
        if group == "test":
            todo = ["X0_integrity", "X1_v1_baseline"] + [e for e in todo if e in selected and e in TUNED]
        for e in todo:
            t = time.perf_counter()
            try:
                kw = {"fixed": selected.get(e)} if group == "test" else {}
                res = EXPS[e](env, **kw)
                rows = res.pop("_csv", None)
                if rows:
                    write_csv(out / f"{e}.csv", rows)
                state = res.get("status", "DONE")
            except Blocked as b:
                res, state = {"status": "BLOCKED", "blocked_by": str(b), "what": kv.EXPERIMENTS[e]["what"]}, "BLOCKED"
            except Exception as ex:
                res = {"status": "FAILED", "error": f"{ex.__class__.__name__}: {ex}", "traceback": traceback.format_exc()}
                state = "FAILED"
            sec = time.perf_counter() - t
            res = {"experiment": e, "group": group, "finished": now(), "elapsed_sec": sec, **res}
            write_json(out / f"{e}.json", res)
            status["experiments"][e] = {"state": state, "elapsed_sec": round(sec, 2),
                                        **({"blocked_by": res["blocked_by"]} if state == "BLOCKED" else {}),
                                        **({"error": res["error"]} if state == "FAILED" else {})}
            print(f"[{now()}] {e}: {state} ({sec:.1f}s)" + (f" — {res.get('blocked_by') or res.get('error')}"
                                                         if state in ("BLOCKED", "FAILED") else ""))
    status["elapsed_sec"] = time.perf_counter() - t0
    status["finished"] = now()
    status["inputs_sha256"].update({f"v1:{k}": v for k, v in
                                    kv.verify_hashes(kit).get("checked", {}).items()})
    write_json(out / "status.json", status)
    lines = [f"{kv.sha256_file(p)}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name != "OUTPUT_SHA256SUMS.txt"]
    (out / "OUTPUT_SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (Path(a.out_root) / "LATEST").write_text(run_id, encoding="utf-8")
    print(f"[{now()}] 끝 ({status['elapsed_sec']:.1f}s) → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
