"""파이프라인 감사(pipeline audit) 통합 실험 러너 — W4 가중치·정규화·결측 처리 검증 (키트 hamo_w4_weight_kit_v1).

    .venv\\Scripts\\python.exe -B scripts/run_pipeline_audit.py                     # 새 run, valid 실험 전부
    .venv\\Scripts\\python.exe -B scripts/run_pipeline_audit.py --run-id <id>       # 이어하기(완료된 단계는 건너뜀)
    .venv\\Scripts\\python.exe -B scripts/run_pipeline_audit.py --run-id <id> --allow-test   # 선택 고정 후 test 1회
    .venv\\Scripts\\python.exe -B scripts/run_pipeline_audit.py --run-id <id> --only P01     # 공개 집계·그래프만

원칙
- 모든 선택은 valid 로만. test 는 S01(선택 고정, selection_manifest.json) 이후 --allow-test 로 한 번만 계산하고,
  결과 파일이 이미 있으면 다시 계산하지 않는다.
- 단계마다 artifacts/pipeline_audit/<run_id>/<step>.json 에 원자적으로 저장. 실패는 <step>.error.json, 다음 단계 진행.
- 공개 가능 산출물(집계만): docs/results/pipeline_audit/. 사용자별 값·행렬·키트 파일은 저장하지 않는다.
- 키트는 수정·복제하지 않는다(-B / sys.dont_write_bytecode 로 __pycache__ 도 만들지 않음).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hamo.audit import svg  # noqa: E402
from hamo.audit.metrics import paired_bootstrap, per_user_metrics, summarize  # noqa: E402
from hamo.recommend.normalize import normalize, normalize_rows  # noqa: E402

# 키트 위치: --kit 인자 > 환경변수 HAMO_W4_KIT > 홈 Desktop 의 공유 폴더 이름 (경로를 코드에 하드코딩하지 않음)
DEFAULT_KIT = Path(os.environ.get("HAMO_W4_KIT", Path.home() / "Desktop" / "drive-download-20261225T170706Z-1-001"))
ART = ROOT / "artifacts" / "pipeline_audit"
PUB = ROOT / "docs" / "results" / "pipeline_audit"
LEGACY_W4 = ROOT / "docs" / "results" / "w4_results.json"

SEED = 42
N_BOOT = 5000
KS = (10, 20, 50)
PRIMARY = "ndcg@50"
# 정규화 이름 → normalize() 방법. offline_pct = 기존 W4/kit (rank/N), service_pct = 기존 서비스 ((r-1)/(N-1))
NORMS = {"offline_pct": "pct_n", "service_pct": "percentile_rank", "midrank": "midrank",
         "raw": "raw", "minmax": "minmax", "zscore": "zscore"}
BASE_NORM = "offline_pct"
W_GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
K_LEGACY = {"q25": 257, "q50": 1867, "q75": 5639}        # w4_results.json setup (taste_eval_v1 전체 프로필 분위수)
K_EXTRA = [50, 100, 250, 500, 1000, 2000, 4000, 6000, 10000]
K_ALL = sorted(set(K_LEGACY.values()) | set(K_EXTRA))
NMIN_GRID = [50, 250, 1000]          # C: n < n_min 이면 w=0 (S 만)
WMAX_GRID = [0.5, 0.7, 0.9]          # D: w = min(n/(n+k), w_max)
GROUPS = [("no_profile", None, None), ("n_1_50", 1, 50), ("n_51_250", 51, 250), ("n_251_1000", 251, 1000),
          ("n_1001_5000", 1001, 5000), ("n_gt_5000", 5001, None)]
SMALL_GROUP = 30                      # 지속 정답 사용자 30명 미만 그룹은 '해석 주의'

# 사전 등록한 선택 규칙 (E03~E05 결과를 보기 전에 고정. 바꾸면 manifest 의 rule_sha256 이 달라진다)
SELECTION_RULE = {
    "primary": "valid, 지속 발견(rel_sustained) NDCG@50, legacy 동점 처리 (기존 W4 와 같은 계산)",
    "baseline": "offline_pct|fixed|w=0.5 (현재 서비스 기본값 personal.mode=fixed, fixed_w=0.5)",
    "pool": "E03 고정 w (6 정규화 x 11 w) + E04 B 가변 k (6 정규화 x 12 k) + E04 C/D (offline_pct)",
    "challenger": "pool 에서 primary 최댓값 (기준선 자신이면 도전자 없음)",
    "adopt_only_if_all": {
        "min_abs_gain_primary": 0.002,
        "paired_bootstrap_ci_low_gt_0": True,
        "recall@50_drop_max": 0.005,
        "group_primary_drop_max": 0.01,
        "group_min_sustained_users": SMALL_GROUP,
        "neighbor_stability": "같은 방식·정규화에서 바로 옆 격자값(고정 w ±0.1, 가변 k 앞뒤) 모두 primary >= 기준선",
    },
    "otherwise": "기준선(fixed w=0.5, offline_pct) 유지",
    "test_models": ["popularity", "baseline fixed_w0.5", "final (기준선과 같으면 2개만)"],
    "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "ci": 0.95, "unit": "사용자, paired"},
}


# ---------------------------------------------------------------- 공통
def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_jsonable), encoding="utf-8")
    os.replace(tmp, path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(type(o))


class Run:
    def __init__(self, run_id: str, kit: Path):
        self.id, self.kit = run_id, kit
        self.dir = ART / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.dir / "status.json"
        self.status = json.loads(self.status_path.read_text(encoding="utf-8")) if self.status_path.exists() else \
            {"run_id": run_id, "created": now(), "kit": kit.as_posix(), "steps": {}}
        self.log_path = self.dir / "run.log"

    def log(self, msg: str) -> None:
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def set(self, step: str, state: str, **kw) -> None:
        self.status["steps"][step] = {"state": state, "at": now(), **kw}
        self.status["updated"] = now()
        write_json(self.status_path, self.status)

    def path(self, step: str) -> Path:
        return self.dir / f"{step}.json"

    def done(self, step: str) -> bool:
        return self.path(step).exists()

    def load(self, step: str) -> dict:
        p = self.path(step)
        if not p.exists():
            raise DependencyMissing(step)
        return json.loads(p.read_text(encoding="utf-8"))


class DependencyMissing(RuntimeError):
    pass


# ---------------------------------------------------------------- 키트·행렬
def import_kit(kit: Path):
    sys.path.insert(0, str(kit))
    try:
        return importlib.import_module("kit_lib")
    finally:
        sys.path.remove(str(kit))


class Ctx:
    """한 그룹(valid/test)의 평가 재료와 정규화 행렬 캐시."""

    def __init__(self, kl, group: str, kit: Path):
        self.kl, self.name = kl, group
        self.g = kl.load(group, kit)
        g = self.g
        self.nu, self.nc = g.P.shape
        self.n = g.n.astype(np.float64)
        self.has_p = g.has_p.astype(bool)
        S = np.tile(g.S.astype(np.float32), (self.nu, 1))
        P = g.P.astype(np.float32).copy()
        POP = np.tile(g.POP.astype(np.float32), (self.nu, 1))
        for M in (S, P, POP):
            M[g.mask] = np.nan
        self.raw = (S, P, POP)
        self._mats: dict[str, tuple] = {}
        self._pu: dict[tuple, dict] = {}

    def mats(self, norm: str):
        if norm not in self._mats:
            m = NORMS[norm]
            self._mats[norm] = tuple(normalize_rows(M, m).astype(np.float32) for M in self.raw)
        return self._mats[norm]

    def scores(self, cfg: dict) -> np.ndarray:
        S, P, POP = self.mats(cfg.get("norm", BASE_NORM))
        kind = cfg["kind"]
        if kind == "pop":
            return POP
        if kind == "S":
            return S
        if kind == "P":
            return np.where(np.isnan(P), S, P)
        if kind == "custom":
            return cfg["R"]
        if "w" in cfg:
            wv = np.full(self.nu, float(cfg["w"]))
        else:
            wv = self.n / (self.n + float(cfg["k"]))
        if cfg.get("n_min") is not None:
            wv = np.where(self.n < cfg["n_min"], 0.0, wv)
        if cfg.get("w_max") is not None:
            wv = np.minimum(wv, cfg["w_max"])
        wv = np.where(self.has_p, wv, 0.0)[:, None]
        R = wv * np.nan_to_num(P, nan=0.0) + (1 - wv) * S
        R[np.isnan(S)] = np.nan
        return R

    def per_user(self, key: str, cfg: dict, target: str = "sustained", tie: str = "legacy") -> dict:
        ck = (key, target, tie)
        if ck not in self._pu:
            rel = self.g.rel_sustained if target == "sustained" else self.g.rel_discovered
            self._pu[ck] = per_user_metrics(self.scores(cfg), rel, KS, tie)
        return self._pu[ck]

    def evaluate(self, key: str, cfg: dict, tie: str = "legacy") -> dict:
        t = time.perf_counter()
        out = {}
        for target in ("sustained", "discovered"):
            pu = self.per_user(key, cfg, target, tie)
            out[target] = {**summarize(pu), "excluded_no_relevant": pu["excluded_no_relevant"],
                           "short_lists": pu["short_lists"]}
        out["sec"] = time.perf_counter() - t
        return out

    def describe(self) -> dict:
        g = self.g
        return {"group": self.name, "users": self.nu, "users_with_profile": int(self.has_p.sum()),
                "users_without_profile": int((~self.has_p).sum()), "candidates": self.nc,
                "users_with_sustained": int(sum(bool(r) for r in g.rel_sustained)),
                "users_with_discovered": int(sum(bool(r) for r in g.rel_discovered)),
                "excluded_no_sustained": int(sum(not r for r in g.rel_sustained)),
                "excluded_no_discovered": int(sum(not r for r in g.rel_discovered)),
                "valid_candidates_per_user_min": int((~g.mask).sum(1).min()),
                "valid_candidates_per_user_median": float(np.median((~g.mask).sum(1)))}


def cfg_key(cfg: dict) -> str:
    norm = cfg.get("norm", BASE_NORM)
    kind = cfg["kind"]
    if kind in ("pop", "S", "P"):
        return f"{norm}|{ {'pop': 'popularity', 'S': 'S_only', 'P': 'P_only'}[kind] }"
    if "w" in cfg:
        return f"{norm}|fixed|w={cfg['w']}"
    tail = f"k={cfg['k']}"
    if cfg.get("n_min") is not None:
        return f"{norm}|var_min|{tail}|n_min={cfg['n_min']}"
    if cfg.get("w_max") is not None:
        return f"{norm}|var_cap|{tail}|w_max={cfg['w_max']}"
    return f"{norm}|var|{tail}"


def parse_key(key: str) -> dict:
    parts = key.split("|")
    cfg = {"norm": parts[0]}
    if parts[1] in ("popularity", "S_only", "P_only"):
        cfg["kind"] = {"popularity": "pop", "S_only": "S", "P_only": "P"}[parts[1]]
        return cfg
    cfg["kind"] = "R"
    for p in parts[2:]:
        k, v = p.split("=")
        cfg[k] = float(v) if k in ("w", "w_max") else int(v)
    return cfg


BASELINE_KEY = f"{BASE_NORM}|fixed|w=0.5"
POP_KEY = f"{BASE_NORM}|popularity"


# ---------------------------------------------------------------- 단계
def step_E00(run: Run, ctx: Ctx, **_) -> dict:
    """환경·데이터 무결성."""
    kit = run.kit
    sums = dict(reversed(line.split("  ", 1)) for line in (kit / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    bad = [f for f, h in sums.items() if sha256(kit / f) != h]
    if bad:
        raise RuntimeError(f"SHA256 불일치: {bad}")
    man = json.loads((kit / "manifest.json").read_text(encoding="utf-8"))
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    pk = {}
    for m in ("numpy", "pandas", "scipy", "sklearn", "pyarrow", "duckdb", "pytest"):
        try:
            pk[m] = importlib.import_module(m).__version__
        except Exception as e:  # pragma: no cover
            pk[m] = f"missing ({e.__class__.__name__})"
    return {"kit": man["kit"], "kit_manifest": man, "sha256_ok": len(sums), "sha256_files": sums,
            "selection_manifest_kit_hash": hashlib.sha256(json.dumps(sums, sort_keys=True).encode()).hexdigest(),
            "git": {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
                    "status_porcelain": git("status", "--porcelain").splitlines()},
            "python": sys.version, "platform": platform.platform(), "packages": pk,
            "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "valid": ctx.describe()}


def step_E01(run: Run, ctx: Ctx, **_) -> dict:
    """기존 W4 valid 8개 설정 재현: kit_lib 그대로 + 이 러너 구현, 기존 JSON 과 비교 (test 계산 안 함)."""
    kl, g = ctx.kl, ctx.g
    legacy = json.loads(LEGACY_W4.read_text(encoding="utf-8"))
    lv = legacy["valid"]
    names = {"popularity": ({"kind": "pop"}, lambda: kl.baseline(g, "popularity")),
             "S_only": ({"kind": "S"}, lambda: kl.baseline(g, "S_only")),
             "P_only": ({"kind": "P"}, lambda: kl.baseline(g, "P_only")),
             "fixed_w0.5": ({"kind": "R", "w": 0.5}, lambda: kl.combine(g, w=0.5)),
             "variable_k_q25=257": ({"kind": "R", "k": 257}, lambda: kl.combine(g, k=257)),
             "variable_k_q50=1867": ({"kind": "R", "k": 1867}, lambda: kl.combine(g, k=1867)),
             "variable_k_q75=5639": ({"kind": "R", "k": 5639}, lambda: kl.combine(g, k=5639)),
             "variable_k_q50=1867_raw": ({"kind": "R", "k": 1867, "norm": "raw"}, lambda: kl.combine(g, k=1867, norm="raw"))}
    rows, all_match, impl_match = [], True, True
    for name, (cfg, kitfn) in names.items():
        cfg = {"norm": BASE_NORM, **cfg}
        Rk = kitfn()
        ek = kl.evaluate(Rk, g)
        mine = ctx.evaluate(cfg_key(cfg), cfg)
        Rm = ctx.scores(cfg)
        same_scores = bool(np.array_equal(np.nan_to_num(Rk.astype(np.float64), nan=-9), np.nan_to_num(Rm.astype(np.float64), nan=-9)))
        for target in ("sustained", "discovered"):
            for m in ("users", "ndcg@50", "recall@50", "hit@50"):
                old = lv["results"][name][target][m]
                kitv = ek[target][m]
                minev = mine[target][m]
                match = (kitv == old)
                mm = (round(minev, 4) == old) if m != "users" else (minev == old)
                all_match &= match
                impl_match &= mm
                rows.append({"config": name, "target": target, "metric": m, "w4_results_json": old, "kit_lib": kitv,
                             "runner_raw": minev, "kit_matches_json": match, "runner_matches_json": mm})
        impl_match &= same_scores
        rows.append({"config": name, "target": "scores", "metric": "R matrix identical (kit vs runner)",
                     "runner_matches_json": same_scores})
    counts = {"users": (ctx.nu, lv["users"]), "users_with_profile": (int(ctx.has_p.sum()), lv["users_with_profile"]),
              "candidates": (ctx.nc, lv["candidates"])}
    # 사용자 분위수: 기존 k 는 taste_eval_v1 전체(프로필 있는 3,423명, test 포함)에서 나온 값
    nq = np.percentile(ctx.n[ctx.has_p], [25, 50, 75]).tolist()
    return {"reproduced": bool(all_match and impl_match and all(a == b for a, b in counts.values())),
            "kit_lib_matches_json": all_match, "runner_matches_json": impl_match, "counts": counts, "rows": rows,
            "valid_profile_n_quantiles_p25_p50_p75": nq,
            "note_k_source": "기존 k=257/1867/5639 는 run_w4.py 에서 taste_eval_v1 프로필 전체(train·valid·test 사용자) "
                             "n 분포의 분위수. 이 감사에서는 고정 비교군으로만 쓰고, test 분포로 새 k 를 만들지 않는다.",
            "test_computed": False}


def _grid_eval(ctx: Ctx, cfgs: list[dict]) -> dict:
    out = {}
    for cfg in cfgs:
        key = cfg_key(cfg)
        out[key] = {"cfg": cfg, **ctx.evaluate(key, cfg)}
    return out


def step_E03(run: Run, ctx: Ctx, **_) -> dict:
    """고정 w 격자 x 6 정규화 (+ 각 정규화의 popularity/S_only/P_only). w=0/1 과 S_only/P_only 일치 확인."""
    t = time.perf_counter()
    cfgs = []
    for norm in NORMS:
        cfgs += [{"norm": norm, "kind": k} for k in ("pop", "S", "P")]
        cfgs += [{"norm": norm, "kind": "R", "w": w} for w in W_GRID]
    res = _grid_eval(ctx, cfgs)
    checks = {}
    for norm in NORMS:
        R0 = ctx.scores({"norm": norm, "kind": "R", "w": 0.0})
        R1 = ctx.scores({"norm": norm, "kind": "R", "w": 1.0})
        S = ctx.scores({"norm": norm, "kind": "S"})
        Ponly = ctx.scores({"norm": norm, "kind": "P"})
        eq = lambda a, b: bool(np.array_equal(np.nan_to_num(a.astype(np.float64), nan=-9), np.nan_to_num(b.astype(np.float64), nan=-9)))  # noqa: E731
        checks[norm] = {"w0_equals_S_only_scores": eq(R0, S), "w1_equals_P_only_scores": eq(R1, Ponly)}
    base = res[BASELINE_KEY]["sustained"][PRIMARY]
    pop = res[POP_KEY]["sustained"][PRIMARY]
    for v in res.values():
        v["diff_vs_w0.5"] = v["sustained"][PRIMARY] - base
        v["diff_vs_popularity"] = v["sustained"][PRIMARY] - pop
    return {"results": res, "endpoint_checks": checks, "elapsed_sec": time.perf_counter() - t}


def step_E04(run: Run, ctx: Ctx, **_) -> dict:
    """가변 w: B (6 정규화 x k), C 최소 기록량, D 상한 (offline_pct). E(coverage) 는 BLOCKED."""
    t = time.perf_counter()
    cfgs = [{"norm": norm, "kind": "R", "k": k} for norm in NORMS for k in K_ALL]
    cfgs += [{"norm": BASE_NORM, "kind": "R", "k": k, "n_min": m} for m in NMIN_GRID for k in K_ALL]
    cfgs += [{"norm": BASE_NORM, "kind": "R", "k": k, "w_max": c} for c in WMAX_GRID for k in K_ALL]
    res = _grid_eval(ctx, cfgs)
    base = ctx.evaluate(BASELINE_KEY, parse_key(BASELINE_KEY))["sustained"][PRIMARY]
    for v in res.values():
        v["diff_vs_w0.5"] = v["sustained"][PRIMARY] - base
    near = [{"extra": 250, "legacy": 257}, {"extra": 2000, "legacy": 1867}, {"extra": 6000, "legacy": 5639}]
    wdist = {}
    for k in K_ALL:
        w = ctx.n[ctx.has_p] / (ctx.n[ctx.has_p] + k)
        wdist[str(k)] = {"p10": float(np.percentile(w, 10)), "p50": float(np.median(w)), "p90": float(np.percentile(w, 90))}
    return {"results": res, "near_duplicate_k": near, "w_distribution_profile_users": wdist,
            "method_E": {"status": "BLOCKED", "reason": "키트에 사용자 태그 커버리지(coverage)가 없음 (users.parquet 열: "
                                                       "group,row,user,n_valid_artist_days,has_profile)"},
            "k_basis": "K_LEGACY 는 기존 분위수(전체 프로필 기준, 고정 비교군), K_EXTRA 는 사전 지정 격자(분포 비의존)",
            "elapsed_sec": time.perf_counter() - t}


def _ranked_keys(res: dict, pred) -> list[str]:
    ks = [k for k, v in res.items() if pred(k, v)]
    return sorted(ks, key=lambda k: -res[k]["sustained"][PRIMARY])


def _best_fixed(e03: dict) -> str:
    r = e03["results"]
    return _ranked_keys(r, lambda k, v: k.startswith(f"{BASE_NORM}|fixed|"))[0]


def _best_variable(e04: dict) -> str:
    r = e04["results"]
    return _ranked_keys(r, lambda k, v: k.startswith(f"{BASE_NORM}|var"))[0]


def step_E02(run: Run, ctx: Ctx, **_) -> dict:
    """정규화 비교 요약 (E03/E04 격자에서) + 순위형 정규화 동치성 + 동점 처리 효과 + 곡/아티스트 단위 (합성·데모)."""
    e03, e04 = run.load("E03"), run.load("E04")
    table = []
    for norm in NORMS:
        r3, r4 = e03["results"], e04["results"]
        fixed = {k: v for k, v in r3.items() if k.startswith(f"{norm}|fixed|")}
        var = {k: v for k, v in r4.items() if k.startswith(f"{norm}|var|")}
        bf = max(fixed, key=lambda k: fixed[k]["sustained"][PRIMARY])
        bv = max(var, key=lambda k: var[k]["sustained"][PRIMARY])
        table.append({"norm": norm, "method": NORMS[norm],
                      "fixed_w0.5": r3[f"{norm}|fixed|w=0.5"]["sustained"][PRIMARY],
                      "best_fixed": bf, "best_fixed_primary": fixed[bf]["sustained"][PRIMARY],
                      "var_k257": r4[f"{norm}|var|k=257"]["sustained"][PRIMARY],
                      "var_k1867": r4[f"{norm}|var|k=1867"]["sustained"][PRIMARY],
                      "var_k5639": r4[f"{norm}|var|k=5639"]["sustained"][PRIMARY],
                      "best_var": bv, "best_var_primary": var[bv]["sustained"][PRIMARY]})
    # 순위형 3종 동치성: 같은 설정에서 R 의 사용자별 순위가 같은가
    equiv = {}
    for cfg in ({"kind": "R", "w": 0.5}, {"kind": "R", "k": 257}, {"kind": "R", "k": 1867}):
        Rs = {n: ctx.scores({**cfg, "norm": n}) for n in ("offline_pct", "service_pct", "midrank")}
        same = True
        for i in range(ctx.nu):
            ok = np.isfinite(Rs["offline_pct"][i])
            orders = [np.lexsort((np.flatnonzero(ok), -R[i][ok])) for R in Rs.values()]
            same &= all(np.array_equal(orders[0], o) for o in orders[1:])
        equiv[cfg_key({**cfg, "norm": "*"})] = same
    # 순위가 정확히 같지 않으면(부동소수점 동점) 지표 차이가 얼마인지: offline_pct 대비 최대 절대 차이
    metric_diff = {}
    for norm in ("service_pct", "midrank"):
        diffs = []
        for k, v in {**e03["results"], **e04["results"]}.items():
            if k.startswith(f"{BASE_NORM}|fixed|") or k.startswith(f"{BASE_NORM}|var|"):
                other = k.replace(BASE_NORM, norm, 1)
                src = e03["results"] if other in e03["results"] else e04["results"]
                diffs.append(abs(src[other]["sustained"][PRIMARY] - v["sustained"][PRIMARY]))
        metric_diff[norm] = {"configs": len(diffs), "max_abs_diff_primary": max(diffs),
                             "identical_configs": int(sum(d == 0 for d in diffs))}
    # S 와 P 의 유효 후보 집합이 같은가 (같으면 순위형 정규화 3종의 결합 순위가 같아짐)
    S, P, _ = ctx.raw
    same_valid = bool(np.array_equal(np.isnan(S[ctx.has_p]), np.isnan(P[ctx.has_p])))
    # 동점 처리: legacy vs stable
    ties = {}
    for key in (POP_KEY, f"{BASE_NORM}|S_only", f"{BASE_NORM}|P_only", BASELINE_KEY, f"{BASE_NORM}|var|k=257"):
        cfg = parse_key(key)
        R = ctx.scores(cfg)
        n_tie_users = 0
        for i in range(ctx.nu):
            r = R[i][np.isfinite(R[i])]
            kth = np.partition(-r, 49)[49]
            n_tie_users += int((-r == kth).sum() > 1)
        leg = summarize(ctx.per_user(key, cfg, "sustained", "legacy"))
        st = summarize(ctx.per_user(key, cfg, "sustained", "stable"))
        ties[key] = {"legacy": leg, "stable": st, "diff_primary": st[PRIMARY] - leg[PRIMARY],
                     "users_with_tie_at_rank50": n_tie_users}
    return {"table": table, "rank_norm_order_equivalent": equiv, "rank_norm_metric_diff_vs_offline_pct": metric_diff,
            "S_P_same_valid_set_for_profile_users": same_valid,
            "tie_handling": ties, "unit_analysis": unit_analysis()}


def unit_analysis() -> dict:
    """곡 후보 단위 vs 아티스트 단위 정규화. (1) 합성 fixture, (2) 데모 데이터 + 실제 서비스 랭커. 성능 증거 아님."""
    from hamo.recommend.normalize import normalize as nz
    # (1) 합성: 아티스트 A 가 곡 10개, B~E 1곡씩. S·P 는 아티스트 값.
    arts = ["A"] * 10 + ["B", "C", "D", "E"]
    S = {"A": 0.30, "B": 0.10, "C": 0.20, "D": 0.40, "E": 0.25}
    Pv = {"A": 0.80, "B": 0.30, "C": 0.70, "D": 0.10, "E": 0.60}     # v1 은 S 와 정확히 반대 순위라 R 이 모두 같았음(수정)
    s = [S[a] for a in arts]
    p = [Pv[a] for a in arts]
    syn = {}
    for unit in ("track", "artist"):
        g = arts if unit == "artist" else None
        sn, pn = nz(s, "percentile_rank", g), nz(p, "percentile_rank", g)
        R = 0.5 * sn + 0.5 * pn
        per_art = {a: float(R[arts.index(a)]) for a in S}
        syn[unit] = {"R_by_artist": per_art, "artist_order": sorted(per_art, key=lambda a: (-per_art[a], a))}
    # 반복 곡 수를 바꿔도 아티스트 단위 결과가 그대로인지 (불변성)
    arts2 = ["A"] * 3 + ["B", "C", "D", "E"] * 2
    s2, p2 = [S[a] for a in arts2], [Pv[a] for a in arts2]
    R2 = 0.5 * nz(s2, "percentile_rank", arts2) + 0.5 * nz(p2, "percentile_rank", arts2)
    syn["artist_unit_invariant_to_track_counts"] = all(
        abs(float(R2[arts2.index(a)]) - syn["artist"]["R_by_artist"][a]) < 1e-12 for a in S)
    out = {"synthetic": syn}
    try:
        out["demo"] = demo_unit_analysis()
    except Exception as e:  # 데모 분석 실패는 기록만
        out["demo"] = {"status": "FAILED", "error": f"{e.__class__.__name__}: {e}"}
    return out


def _demo_bundle():
    import copy

    from hamo.agent.settings import load_agent_settings
    from hamo.recommend.data import ParquetDataSource
    s = copy.deepcopy(load_agent_settings())
    s["data"]["processed_dir"] = "demo/data"
    ds = ParquetDataSource(ROOT, s["data"])
    prof = pd.read_parquet(ROOT / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "profile_version"])
    users = sorted(prof[prof.profile_version == s["data"]["profile_version"]].user_id,
                   key=lambda u: hashlib.sha256(u.encode()).hexdigest())
    return ds, s, users


def demo_unit_analysis() -> dict:
    """데모 묶음(실제 ListenBrainz 부분집합, 곡 4만)에서 서비스 랭커(곡 단위)와 아티스트 단위 정규화 비교."""
    from hamo.recommend.ranker import score_and_rank
    from hamo.schemas import Candidate, CandidateSet, Status
    ds, s, users = _demo_bundle()
    cat, prior, mu, tags = ds.catalog(), ds.artist_prior(), ds.global_mu(), ds.tag_space()
    rng = np.random.default_rng(SEED)
    pool = cat.iloc[np.sort(rng.choice(len(cat), size=min(4000, len(cat)), replace=False))]
    cands = CandidateSet(status=Status.OK, candidates=[
        Candidate(track_key=r.track_key, artist_key=r.artist_key, duration_sec=int(r.duration_sec), M_raw=None)
        for r in pool.itertuples()])
    tpa = pool.groupby("artist_key").size()
    res = {"pool_tracks": len(pool), "pool_artists": int(tpa.size),
           "tracks_per_artist": {"max": int(tpa.max()), "p50": float(tpa.median()), "share_artists_gt1": float((tpa > 1).mean())},
           "pool_tracks_without_tag_vector": int(sum(a not in tags.artist_vecs for a in pool.artist_key)),
           "personas": []}
    for pi, u in enumerate(users, 1):
        prof = ds.profile(u)
        t = time.perf_counter()
        ranked, summ = score_and_rank(cands, cat, prior, mu, prof, tags, float(s["personal"]["k"]),
                                      "percentile_rank", "audit", fixed_w=0.5)
        sec = time.perf_counter() - t
        items = ranked.items
        akeys = [x.artist_key for x in items]
        S_raw = np.array([x.S_raw for x in items])
        P_raw = np.array([np.nan if x.P_raw is None else x.P_raw for x in items])
        # 서비스 구현을 공통 함수로 재현(곡 단위) → 일치 확인 후 아티스트 단위로 바꿔 비교
        sn_t, pn_t = normalize(S_raw, "percentile_rank"), normalize(P_raw, "percentile_rank")
        w = summ["w_user"]
        R_t = np.where(np.isnan(pn_t), sn_t, w * np.nan_to_num(pn_t) + (1 - w) * sn_t)
        same = bool(np.allclose(R_t, [x.R for x in items], atol=1e-12))
        sn_a, pn_a = normalize(S_raw, "percentile_rank", akeys), normalize(P_raw, "percentile_rank", akeys)
        R_a = np.where(np.isnan(pn_a), sn_a, w * np.nan_to_num(pn_a) + (1 - w) * sn_a)

        def top_artists(R, n=50):
            order = np.lexsort((np.array([x.track_key for x in items]), -R))
            seen = []
            for j in order:
                if akeys[j] not in seen:
                    seen.append(akeys[j])
                if len(seen) == n:
                    break
            return seen
        ta, tb = top_artists(R_t), top_artists(R_a)
        art_R_t = pd.Series(R_t, index=akeys).groupby(level=0).first()
        art_R_a = pd.Series(R_a, index=akeys).groupby(level=0).first()
        top_items = items[:50]
        res["personas"].append({
            "persona": f"persona_{pi}", "personal_status": summ["personal_status"], "w_user": w,
            "ranker_reproduced_by_common_function": same, "rank_sec": sec,
            "top50_artist_overlap_track_vs_artist_unit": len(set(ta) & set(tb)),
            "artist_rank_spearman_track_vs_artist_unit": float(art_R_t.rank().corr(art_R_a.rank())),
            "top50_tracks_P_missing": int(sum(x.P_norm is None for x in top_items)),
            "pool_share_P_missing": float(np.isnan(P_raw).mean()),
            "top50_share_P_missing": float(np.mean([x.P_norm is None for x in top_items])),
        })
    return res


def _group_masks(ctx: Ctx) -> dict[str, np.ndarray]:
    out = {}
    for name, lo, hi in GROUPS:
        if name == "no_profile":
            m = ~ctx.has_p
        else:
            m = ctx.has_p & (ctx.n >= lo) & ((ctx.n <= hi) if hi is not None else True)
        out[name] = m
    return out


def group_table(ctx: Ctx, keys: dict[str, str]) -> dict:
    gm = _group_masks(ctx)
    out = {}
    for gname, m in gm.items():
        rows_g = np.flatnonzero(m)
        entry = {"users": int(m.sum()), "users_with_sustained": int(sum(bool(ctx.g.rel_sustained[i]) for i in rows_g)),
                 "users_with_discovered": int(sum(bool(ctx.g.rel_discovered[i]) for i in rows_g))}
        entry["small_sample"] = entry["users_with_sustained"] < SMALL_GROUP
        for label, key in keys.items():
            cfg = parse_key(key)
            entry[label] = {"key": key, "sustained": summarize(ctx.per_user(key, cfg, "sustained"), rows_g),
                            "discovered": summarize(ctx.per_user(key, cfg, "discovered"), rows_g)}
        out[gname] = entry
    return out


def step_E05(run: Run, ctx: Ctx, **_) -> dict:
    """사용자 그룹별(기록량) 성능. coverage 구간 분석은 BLOCKED."""
    e03, e04 = run.load("E03"), run.load("E04")
    keys = {"popularity": POP_KEY, "S_only": f"{BASE_NORM}|S_only", "P_only": f"{BASE_NORM}|P_only",
            "fixed_w0.5": BASELINE_KEY, "best_fixed": _best_fixed(e03), "best_variable": _best_variable(e04)}
    tab = group_table(ctx, keys)
    # 보조: 프로필 사용자 기록량 4분위(valid 에서 고정)
    q = np.percentile(ctx.n[ctx.has_p], [25, 50, 75])
    qb = [("q1", 0, q[0]), ("q2", q[0], q[1]), ("q3", q[1], q[2]), ("q4", q[2], np.inf)]
    aux = {}
    for name, lo, hi in qb:
        m = ctx.has_p & (ctx.n > lo) & (ctx.n <= hi) if name != "q1" else ctx.has_p & (ctx.n <= hi)
        rows_g = np.flatnonzero(m)
        aux[name] = {"range": [float(lo), float(hi)], "users": int(m.sum()),
                     "users_with_sustained": int(sum(bool(ctx.g.rel_sustained[i]) for i in rows_g)),
                     **{lab: summarize(ctx.per_user(k, parse_key(k), "sustained"), rows_g)[PRIMARY] for lab, k in keys.items()}}
    return {"models": keys, "groups": tab, "aux_quartiles_valid": aux, "group_bounds": GROUPS,
            "coverage_groups": {"status": "BLOCKED", "reason": "키트에 coverage 없음, 사용자 ID 대응표 없음 (재식별 시도 안 함)"}}


def step_E06(run: Run, ctx: Ctx, **_) -> dict:
    """결측 처리: (1) 키트 결측 패턴, (2) 프로필 없는 사용자 fallback 비교, (3) 서비스 랭커 합성 fixture 검사."""
    S, P, POP = ctx.raw
    hp = ctx.has_p
    pattern = {"P_rows_all_nan": int(np.isnan(np.where(ctx.g.mask, 0, P)).all(1).sum()),
               "P_partial_nan_cells_in_profile_users": int((np.isnan(P[hp]) & ~ctx.g.mask[hp]).sum()),
               "S_nan_candidates": int(np.isnan(ctx.g.S).sum()), "POP_nonpositive_candidates": int((ctx.g.POP <= 0).sum()),
               "P_exact_zero_cells_profile_users": int((P[hp] == 0).sum()),
               "no_profile_users": int((~hp).sum()),
               "no_profile_users_with_sustained": int(sum(bool(ctx.g.rel_sustained[i]) for i in np.flatnonzero(~hp))),
               "no_profile_users_with_discovered": int(sum(bool(ctx.g.rel_discovered[i]) for i in np.flatnonzero(~hp)))}
    Sn, Pn, POPn = ctx.mats(BASE_NORM)
    R_base = ctx.scores(parse_key(BASELINE_KEY))
    # 평균 취향: 프로필 사용자 P(원값 cosine)의 후보별 평균 → 프로필 없는 사용자의 P 로 사용 (valid 특성만, 정답 아님)
    pmean = np.nanmean(np.where(ctx.g.mask[hp], np.nan, P[hp]).astype(np.float64), axis=0)
    Pm = np.where(ctx.g.mask, np.nan, np.tile(pmean, (ctx.nu, 1)))
    Pm_n = normalize_rows(Pm, NORMS[BASE_NORM]).astype(np.float32)
    options = {
        "A_S_only(current)": Sn,
        "B_popularity": POPn,
        "C_mean_taste_w0.5": 0.5 * Pm_n + 0.5 * Sn,
        "D_neutral_P0.5_w0.5": 0.5 * 0.5 + 0.5 * Sn,
        "E_half_S_half_pop": 0.5 * Sn + 0.5 * POPn,
    }
    np_rows = np.flatnonzero(~hp)
    res = {}
    for name, Rnp in options.items():
        R = R_base.copy()
        R[~hp] = Rnp[~hp]
        R[np.isnan(Sn)] = np.nan
        out = {}
        for target, rel in (("sustained", ctx.g.rel_sustained), ("discovered", ctx.g.rel_discovered)):
            pu = per_user_metrics(R, rel, KS, "legacy")
            out[target] = {"all_users": summarize(pu), "no_profile_users": summarize(pu, np_rows)}
            if target == "sustained":
                out["_pu"] = pu
        res[name] = out
    base_pu = res["A_S_only(current)"].pop("_pu")
    boots = {}
    for name in options:
        pu = res[name].pop("_pu", None)
        if pu is None or name.startswith("A_"):
            continue
        sel = np.isin(pu["rows"], np_rows)
        boots[name] = paired_bootstrap(pu["ndcg@50"][sel], base_pu["ndcg@50"][sel], N_BOOT, SEED)
    d_equiv = bool(np.array_equal(np.argsort(-np.nan_to_num(options["D_neutral_P0.5_w0.5"][~hp], nan=-9), axis=1, kind="stable"),
                                  np.argsort(-np.nan_to_num(Sn[~hp], nan=-9), axis=1, kind="stable")))
    return {"pattern": pattern, "no_profile_fallbacks": res, "bootstrap_vs_current_no_profile_ndcg50": boots,
            "neutral_equals_S_only_order": d_equiv, "service_synthetic": service_missing_fixture(),
            "note": "프로필 없는 사용자 중 지속 정답 보유자가 적어(pattern 참고) 검정력이 매우 낮다. 탐색적 결과."}


def service_missing_fixture() -> dict:
    """실제 서비스 랭커(score_and_rank)를 합성 입력으로 호출해 결측 처리 동작을 확인. 성능 증거 아님."""
    from hamo.recommend.data import TagSpace, UserProfile
    from hamo.recommend.ranker import score_and_rank
    from hamo.schemas import Candidate, CandidateSet, Status
    vocab = ["rock", "pop", "jazz"]
    vecs = {f"a{i}": np.array(v, dtype=np.float32) for i, v in
            enumerate([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.2, 0.8, 0]])}
    tags = TagSpace(vocab, "v1", vecs)
    arts = [f"a{i}" for i in range(6)] + ["x_notag"]
    S_a = [0.10, 0.12, 0.15, 0.08, 0.11, 0.09, 0.30]      # 태그 없는 x_notag 의 S 가 가장 높음
    prior = pd.DataFrame({"artist_key": arts, "S_a": S_a, "n_valid": 50, "k_sustained": 5, "prior_status": "observed",
                          "alpha": 100, "version": "syn"})
    cat = pd.DataFrame({"track_key": [f"t_{a}" for a in arts], "artist_key": arts, "tags": [["rock"]] * 7})
    cands = CandidateSet(status=Status.OK, candidates=[Candidate(track_key=f"t_{a}", artist_key=a, duration_sec=200, M_raw=None)
                                                       for a in arts])
    prof = UserProfile(user_id="syn", as_of="2025-01-01", n_valid_artist_days=500, profile_vec=np.array([1, 0, 0], np.float32),
                       tag_vocab_version="v1", profile_version="syn")
    ranked, summ = score_and_rank(cands, cat, prior, 0.1, prof, tags, 257.0, "percentile_rank", "syn", fixed_w=0.5)
    order = [x.artist_key for x in ranked.items]
    mixed_max = max(x.R for x in ranked.items if x.P_norm is not None)
    notag = next(x for x in ranked.items if x.artist_key == "x_notag")
    # 대안(합성에서만): 결측 P* 를 중립 0.5 로 두고 같은 w 적용
    alt = sorted(((0.5 * (x.P_norm if x.P_norm is not None else 0.5) + 0.5 * x.S_norm, x.artist_key) for x in ranked.items),
                 key=lambda t: (-t[0], t[1]))
    # 프로필 없음
    r2, s2 = score_and_rank(cands, cat, prior, 0.1, None, tags, 257.0, "percentile_rank", "syn", fixed_w=0.5)
    # S·P 모두 근거 없음(μ) + 태그 없음
    prior_nan = prior.copy()
    prior_nan.loc[prior_nan.artist_key == "x_notag", "S_a"] = np.nan
    r3, _ = score_and_rank(cands, cat, prior_nan, 0.1, prof, tags, 257.0, "percentile_rank", "syn", fixed_w=0.5)
    notag3 = next(x for x in r3.items if x.artist_key == "x_notag")
    r4, s4 = score_and_rank(cands, cat, prior.iloc[0:0], 0.1, prof, TagSpace(vocab, "v1", {}), 257.0, "percentile_rank",
                            "syn", fixed_w=0.5)
    return {"current_order": order, "notag_rank": order.index("x_notag") + 1, "notag_R": notag.R, "notag_w": notag.w,
            "notag_reason": notag.reason, "max_R_among_P_available": mixed_max,
            "missing_candidate_ranked_first": order[0] == "x_notag",
            "alt_neutral_order(synthetic only)": [a for _, a in alt],
            "no_profile": {"status": r2.status.value, "personal_status": s2["personal_status"],
                           "all_w_zero": all(x.w == 0 for x in r2.items), "R_equals_S_norm": all(x.R == x.S_norm for x in r2.items)},
            "nan_S_a_row": {"treated_as": notag3.prior_support["status"], "S_raw": notag3.S_raw,
                            "rank": [x.artist_key for x in r3.items].index("x_notag") + 1,
                            "any_nan_R": any(not np.isfinite(x.R) for x in r3.items)},
            "no_evidence_at_all": {"n_prior_unobserved": s4["n_prior_unobserved"], "n_P_null": s4["n_P_null"],
                                   "all_R_0.5": all(x.R == 0.5 for x in r4.items),
                                   "tie_break_by_track_key": [x.track_key for x in r4.items] == sorted(x.track_key for x in r4.items)}}


def step_E07(run: Run, ctx: Ctx, **_) -> dict:
    need = [ROOT / "data/processed/listenbrainz/events.parquet", ROOT / "data/processed/w3/artist_tag_vectors.parquet",
            ROOT / "data/processed/w3/tag_vocab.parquet"]
    return {"status": "BLOCKED", "checked_paths": {p.relative_to(ROOT).as_posix(): p.exists() for p in need},
            "reason": "키트 P 는 기준 시점 전체 기록으로 이미 계산된 cosine 이라 최근 180/90일·반감기 가중 프로필을 만들 수 없다. "
                      "events(기준 시점 이전)·태그 벡터·어휘와, 키트 가명 사용자와 일치하는 ID 대응(또는 팀원이 만든 가명 취향 행렬)이 필요.",
            "request": "팀원에게: 같은 가명 순서(users.parquet row)로 정렬된 P 행렬을 A 전체/B 180일/C 90일/D 반감기 30·90·180일 버전으로 "
                       "만들어 키트 v2 로 공유 요청"}


def step_E08(run: Run, ctx: Ctx, **_) -> dict:
    cols = list(ctx.g.candidates.columns)
    need = ROOT / "data/processed/listenbrainz/artist_prior.parquet"
    return {"status": "BLOCKED", "kit_candidate_columns": cols, "artist_prior_present": need.exists(),
            "reason": "키트 후보에는 S_a(α=100 결과)만 있고 n_eff·k_eff·global_mu 가 없다. S_a 에서 역산하거나 임의로 만들지 않는다.",
            "request": "평가용 artist_prior.parquet(version eval_train_users_cap0.99: artist_key, n_eff, k_eff, n_valid, k_sustained, "
                       "global_mu, alpha) 와 W2 valid 라벨(pairs/splits) — α=200/500/1000 의 Brier·AUC·calibration 과 W4 랭킹 영향 비교용"}


def _neighbors(key: str, pool: dict) -> list[str]:
    cfg = parse_key(key)
    if "w" in cfg:
        out = []
        for d in (-0.1, 0.1):
            w = round(cfg["w"] + d, 1)
            if 0 <= w <= 1:
                out.append(cfg_key({**cfg, "w": w}))
        return [k for k in out if k in pool]
    i = K_ALL.index(cfg["k"])
    out = [cfg_key({**cfg, "k": K_ALL[j]}) for j in (i - 1, i + 1) if 0 <= j < len(K_ALL)]
    return [k for k in out if k in pool]


def step_E09(run: Run, ctx: Ctx, **_) -> dict:
    """paired bootstrap — 사전 지정 비교군에만 (valid, 탐색적)."""
    e03, e04 = run.load("E03"), run.load("E04")
    pool = {**e03["results"], **{k: v for k, v in e04["results"].items()}}
    pool = {k: v for k, v in pool.items() if parse_key(k)["kind"] == "R"}
    best_fixed, best_var = _best_fixed(e03), _best_variable(e04)
    challenger = max(pool, key=lambda k: pool[k]["sustained"][PRIMARY])
    comps = [("fixed_w0.5 vs popularity", BASELINE_KEY, POP_KEY),
             ("best_fixed vs fixed_w0.5", best_fixed, BASELINE_KEY),
             ("best_variable vs fixed_w0.5", best_var, BASELINE_KEY),
             ("challenger vs fixed_w0.5", challenger, BASELINE_KEY),
             ("best_fixed vs popularity", best_fixed, POP_KEY),
             ("best_variable vs popularity", best_var, POP_KEY),
             ("challenger vs popularity", challenger, POP_KEY)]
    out = []
    for name, a, b in comps:
        pa, pb = ctx.per_user(a, parse_key(a)), ctx.per_user(b, parse_key(b))
        assert np.array_equal(pa["rows"], pb["rows"])
        row = {"comparison": name, "a": a, "b": b}
        for m in ("ndcg@50", "recall@50", "hit@50"):
            row[m] = paired_bootstrap(pa[m], pb[m], N_BOOT, SEED)
        out.append(row)
    return {"group": "valid", "interpretation": "valid 는 선택에 쓰였으므로 탐색적. 다중 비교 보정 없음.",
            "best_fixed": best_fixed, "best_variable": best_var, "challenger": challenger,
            "pool_size": len(pool), "comparisons": out}


def step_S01(run: Run, ctx: Ctx, **_) -> dict:
    """사전 등록 규칙으로 최종 모델 선택 → selection_manifest.json 고정 (test 를 보기 전)."""
    e00, e01, e03, e04, e09 = (run.load(s) for s in ("E00", "E01", "E03", "E04", "E09"))
    pool = {k: v for k, v in {**e03["results"], **e04["results"]}.items() if parse_key(k)["kind"] == "R"}
    ch = e09["challenger"]
    base = pool[BASELINE_KEY]
    checks = {}
    if ch == BASELINE_KEY:
        final, reason = BASELINE_KEY, "도전자 없음(기준선이 pool 최고)"
    else:
        c = pool[ch]
        boot = next(r for r in e09["comparisons"] if r["comparison"] == "challenger vs fixed_w0.5")
        rule = SELECTION_RULE["adopt_only_if_all"]
        gain = c["sustained"][PRIMARY] - base["sustained"][PRIMARY]
        checks["gain"] = {"value": gain, "pass": gain >= rule["min_abs_gain_primary"]}
        checks["ci_low_gt_0"] = {"value": boot["ndcg@50"]["ci_low"], "pass": boot["ndcg@50"]["ci_low"] > 0}
        rd = base["sustained"]["recall@50"] - c["sustained"]["recall@50"]
        checks["recall_drop"] = {"value": rd, "pass": rd <= rule["recall@50_drop_max"]}
        gt = group_table(ctx, {"challenger": ch, "baseline": BASELINE_KEY})
        worst = {}
        for gname, e in gt.items():
            if e["users_with_sustained"] >= rule["group_min_sustained_users"]:
                worst[gname] = e["baseline"]["sustained"][PRIMARY] - e["challenger"]["sustained"][PRIMARY]
        checks["group_drop"] = {"value": worst, "pass": all(v <= rule["group_primary_drop_max"] for v in worst.values())}
        nb = _neighbors(ch, pool)
        nbv = {k: pool[k]["sustained"][PRIMARY] for k in nb}
        checks["neighbor_stability"] = {"value": nbv, "pass": bool(nb) and all(v >= base["sustained"][PRIMARY] for v in nbv.values())}
        ok = all(v["pass"] for v in checks.values())
        final = ch if ok else BASELINE_KEY
        reason = "모든 채택 조건 통과" if ok else "채택 조건 미충족: " + ", ".join(k for k, v in checks.items() if not v["pass"])
    manifest = {
        "created": now(), "run_id": run.id, "kit": e00["kit"], "kit_sha256": e00["sha256_files"],
        "code": {"git_head": e00["git"]["head"], "branch": e00["git"]["branch"],
                 "runner_sha256": sha256(Path(__file__)), "note": "러너·감사 모듈은 미커밋 작업 트리 상태"},
        "seed": SEED, "top_k": 50, "tie_handling": "legacy (기존 W4 와 동일)",
        "evaluation": {"users_rule": "그룹(valid/test) 전 사용자, 정답 없는 사용자는 평균에서 제외",
                       "candidates": "키트 후보 5,700 (S_a observed + 태그 벡터), 기준 시점 전 청취 아티스트 제외",
                       "targets": {"primary": "rel_sustained", "secondary": "rel_discovered"},
                       "missing_policy": "프로필 없는 사용자 w=0 (S* 만), P_only 는 S* 대체 — 기존과 동일"},
        "rule": SELECTION_RULE,
        "rule_sha256": hashlib.sha256(json.dumps(SELECTION_RULE, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "reproduction_E01": e01["reproduced"],
        "baseline": {"key": BASELINE_KEY, "valid": base},
        "challenger": {"key": ch, "valid": pool[ch]}, "checks": checks,
        "final": {"key": final, "config": parse_key(final), "valid": pool[final], "reason": reason},
        "test_policy": "이 파일 작성 후 --allow-test 로 1회. 결과를 보고 선택을 바꾸지 않는다. 기존 test 요약값(0.0513/0.0520)은 이미 "
                       "공개돼 있어 완전한 독립 홀드아웃이 아니다.",
    }
    write_json(PUB / "selection_manifest.json", manifest)
    write_json(run.dir / "selection_manifest.json", manifest)
    return {"final": final, "reason": reason, "checks": checks, "manifest_path": (PUB / "selection_manifest.json").relative_to(ROOT).as_posix()}


def step_T01(run: Run, ctx: Ctx, kl=None, allow_test: bool = False, **_) -> dict:
    """test 1회: popularity, 기존 w=0.5, 최종 모델. 선택 파일이 있어야 하고, 결과가 이미 있으면 다시 하지 않는다."""
    if not allow_test:
        raise PermissionError("test 평가는 --allow-test 가 필요합니다")
    man_p = run.dir / "selection_manifest.json"
    if not man_p.exists():
        raise DependencyMissing("S01 (selection_manifest.json)")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    tctx = Ctx(kl, "test", run.kit)
    final = man["final"]["key"]
    models = {"popularity": POP_KEY, "fixed_w0.5": BASELINE_KEY}
    if final != BASELINE_KEY:
        models["final"] = final
    res = {lab: {"key": k, **tctx.evaluate(k, parse_key(k))} for lab, k in models.items()}
    legacy = json.loads(LEGACY_W4.read_text(encoding="utf-8"))["test"]["results"]
    repro = {lab: {m: (res[lab]["sustained"][m], legacy[name]["sustained"][m])
                   for m in ("ndcg@50", "recall@50", "hit@50")}
             for lab, name in (("popularity", "popularity"), ("fixed_w0.5", "fixed_w0.5"))}
    comps = [("fixed_w0.5 vs popularity", BASELINE_KEY, POP_KEY)]
    if final != BASELINE_KEY:
        comps += [("final vs fixed_w0.5", final, BASELINE_KEY), ("final vs popularity", final, POP_KEY)]
    boots = []
    for name, a, b in comps:
        pa, pb = tctx.per_user(a, parse_key(a)), tctx.per_user(b, parse_key(b))
        boots.append({"comparison": name, "a": a, "b": b,
                      **{m: paired_bootstrap(pa[m], pb[m], N_BOOT, SEED) for m in ("ndcg@50", "recall@50", "hit@50")}})
    return {"group": "test", "selection_manifest_sha256": sha256(man_p), "final": final,
            "final_equals_baseline": final == BASELINE_KEY, "describe": tctx.describe(), "results": res,
            "reproduction_vs_w4_results_json(rounded 4)": {
                lab: {m: {"runner": a, "json": b, "match": round(a, 4) == b} for m, (a, b) in d.items()} for lab, d in repro.items()},
            "bootstrap": boots, "note": "1회 평가. 결과에 따라 선택을 바꾸지 않는다."}


# ---------------------------------------------------------------- 공개 집계·그래프
def step_P01(run: Run, ctx: Ctx, **_) -> dict:
    PUB.mkdir(parents=True, exist_ok=True)
    written = []

    def csv(name: str, df: pd.DataFrame):
        p = PUB / name
        write_text(p, df.to_csv(index=False, lineterminator="\n"))
        written.append(p.name)

    def svgw(name: str, text: str):
        write_text(PUB / name, text)
        written.append(name)

    def flat(res: dict) -> pd.DataFrame:
        rows = []
        for k, v in res.items():
            r = {"config": k}
            for t in ("sustained", "discovered"):
                for m, x in v[t].items():
                    r[f"{t}.{m}"] = x
            for extra in ("diff_vs_w0.5", "diff_vs_popularity", "sec"):
                if extra in v:
                    r[extra] = v[extra]
            rows.append(r)
        return pd.DataFrame(rows)

    summary = {"run_id": run.id, "generated": now(), "steps": run.status["steps"]}
    if run.done("E01"):
        e01 = run.load("E01")
        csv("E01_reproduction.csv", pd.DataFrame(e01["rows"]))
        summary["E01"] = {k: e01[k] for k in ("reproduced", "kit_lib_matches_json", "runner_matches_json", "counts")}
    if run.done("E03"):
        e03 = run.load("E03")
        csv("E03_fixed_w.csv", flat(e03["results"]))
        series = {}
        for norm in NORMS:
            series[norm] = [(parse_key(k)["w"], v["sustained"][PRIMARY]) for k, v in e03["results"].items()
                            if k.startswith(f"{norm}|fixed|")]
        pop = e03["results"][POP_KEY]["sustained"][PRIMARY]
        svgw("E03_fixed_w_ndcg.svg", svg.line_chart({n: sorted(s) for n, s in series.items()},
                                                    "고정 w 에 따른 valid 지속 NDCG@50", "w (개인 취향 비중)", "NDCG@50",
                                                    hlines={"인기순(offline_pct)": pop}))
        summary["E03"] = {"endpoint_checks": e03["endpoint_checks"]}
    if run.done("E04"):
        e04 = run.load("E04")
        csv("E04_variable_w.csv", flat(e04["results"]))
        base = ctx.evaluate(BASELINE_KEY, parse_key(BASELINE_KEY))["sustained"][PRIMARY] if ctx else None
        ser = {}
        for lab, pred in [("B 가변 (offline_pct)", lambda c: c["norm"] == BASE_NORM and "n_min" not in c and "w_max" not in c)] + \
                         [(f"C n_min={m}", (lambda m: lambda c: c.get("n_min") == m)(m)) for m in NMIN_GRID] + \
                         [(f"D w_max={c}", (lambda x: lambda c: c.get("w_max") == x)(c)) for c in WMAX_GRID]:
            pts = sorted((parse_key(k)["k"], v["sustained"][PRIMARY]) for k, v in e04["results"].items() if pred(parse_key(k)))
            ser[lab] = pts
        svgw("E04_variable_w_ndcg.svg", svg.line_chart(ser, "가변 w = n/(n+k) 의 valid 지속 NDCG@50", "k (로그 축)", "NDCG@50",
                                                      hlines={"고정 w=0.5": base} if base else None, logx=True))
        summary["E04"] = {"method_E": e04["method_E"]}
    if run.done("E02"):
        e02 = run.load("E02")
        csv("E02_normalization.csv", pd.DataFrame(e02["table"]))
        t = e02["table"]
        svgw("E02_normalization.svg", svg.bar_chart([r["norm"] for r in t],
                                                    {"고정 w=0.5": [r["fixed_w0.5"] for r in t], "최고 고정 w": [r["best_fixed_primary"] for r in t],
                                                     "가변 k=257": [r["var_k257"] for r in t], "최고 가변 k": [r["best_var_primary"] for r in t]},
                                                    "정규화 방식별 valid 지속 NDCG@50", "NDCG@50"))
        summary["E02"] = {k: e02[k] for k in ("rank_norm_order_equivalent", "S_P_same_valid_set_for_profile_users", "tie_handling",
                                              "unit_analysis")}
    if run.done("E05"):
        e05 = run.load("E05")
        rows = []
        for gname, e in e05["groups"].items():
            r = {"group": gname, "users": e["users"], "users_with_sustained": e["users_with_sustained"], "small_sample": e["small_sample"]}
            for lab in e05["models"]:
                r[f"{lab}.ndcg@50"] = e[lab]["sustained"]["ndcg@50"]
                r[f"{lab}.recall@50"] = e[lab]["sustained"]["recall@50"]
                r[f"{lab}.hit@50"] = e[lab]["sustained"]["hit@50"]
            rows.append(r)
        csv("E05_user_groups.csv", pd.DataFrame(rows))
        gl = [r["group"] for r in rows]
        svgw("E05_user_groups.svg", svg.bar_chart(gl, {lab: [r[f"{lab}.ndcg@50"] for r in rows] for lab in e05["models"]},
                                                  "기록량 그룹별 valid 지속 NDCG@50", "NDCG@50"))
        summary["E05"] = {"models": e05["models"], "aux_quartiles_valid": e05["aux_quartiles_valid"],
                          "coverage_groups": e05["coverage_groups"]}
    if run.done("E06"):
        e06 = run.load("E06")
        summary["E06"] = e06
        rows = [{"option": k, **{f"{t}.{scope}.{m}": v[t][scope][m] for t in ("sustained", "discovered")
                                 for scope in ("all_users", "no_profile_users") for m in ("users", "ndcg@50", "recall@50", "hit@50")}}
                for k, v in e06["no_profile_fallbacks"].items()]
        csv("E06_missing_fallback.csv", pd.DataFrame(rows))
    for s in ("E07", "E08"):
        if run.done(s):
            summary[s] = run.load(s)
    if run.done("E09"):
        e09 = run.load("E09")
        rows = []
        for c in e09["comparisons"]:
            for m in ("ndcg@50", "recall@50", "hit@50"):
                rows.append({"comparison": c["comparison"], "a": c["a"], "b": c["b"], "metric": m, **c[m]})
        csv("E09_bootstrap_valid.csv", pd.DataFrame(rows))
        nd = [c for c in e09["comparisons"]]
        svgw("E09_bootstrap_valid.svg", svg.bar_chart([f"C{i + 1}" for i in range(len(nd))],
                                                      {"NDCG@50 평균 차이": [c["ndcg@50"]["mean_diff"] for c in nd]},
                                                      "valid paired bootstrap (차이 = a − b, 95% CI)", "Δ NDCG@50",
                                                      errors={"NDCG@50 평균 차이": [(c["ndcg@50"]["ci_low"], c["ndcg@50"]["ci_high"]) for c in nd]},
                                                      zero_line=True))
        summary["E09"] = {k: e09[k] for k in ("best_fixed", "best_variable", "challenger", "pool_size")}
    if run.done("S01"):
        summary["S01"] = run.load("S01")
    if run.done("T01"):
        t01 = run.load("T01")
        summary["T01"] = {k: t01[k] for k in ("final", "final_equals_baseline", "describe", "results",
                                              "reproduction_vs_w4_results_json(rounded 4)", "bootstrap")}
        rows = []
        for c in t01["bootstrap"]:
            for m in ("ndcg@50", "recall@50", "hit@50"):
                rows.append({"comparison": c["comparison"], "a": c["a"], "b": c["b"], "metric": m, **c[m]})
        csv("T01_bootstrap_test.csv", pd.DataFrame(rows))
        res = t01["results"]
        labs = list(res)
        svgw("T01_test_models.svg", svg.bar_chart(["NDCG@50", "Recall@50", "Hit@50 / 10"],
                                                  {lab: [res[lab]["sustained"]["ndcg@50"], res[lab]["sustained"]["recall@50"],
                                                         res[lab]["sustained"]["hit@50"] / 10] for lab in labs},
                                                  "test 1회 평가 (지속 발견)", "값"))
    # 공개 파일에 로컬 절대 경로(사용자 이름 포함)가 남지 않게 저장소 루트를 지운다
    text = json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable).replace(ROOT.as_posix() + "/", "")
    write_text(PUB / "summary.json", text)
    written.append("summary.json")
    return {"written": written}


STEPS = ["E00", "E01", "E03", "E04", "E02", "E05", "E06", "E07", "E08", "E09", "S01", "T01", "P01"]
FUNCS = {s: globals()[f"step_{s}"] for s in STEPS}
ALWAYS_RERUN = {"P01"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--kit", default=str(DEFAULT_KIT))
    ap.add_argument("--allow-test", action="store_true", help="S01 선택 고정 후 test 1회 평가 허용")
    ap.add_argument("--only", nargs="*", default=None, help="이 단계들만 (예: P01)")
    a = ap.parse_args()
    run_id = a.run_id or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    kit = Path(a.kit)
    run = Run(run_id, kit)
    (ART / "LATEST").write_text(run_id, encoding="utf-8")
    run.log(f"run {run_id} 시작 (kit={kit}, allow_test={a.allow_test})")
    kl = import_kit(kit)
    ctx = Ctx(kl, "valid", kit)
    steps = a.only or STEPS
    for s in steps:
        if s == "T01" and not a.allow_test:
            run.log("T01 건너뜀 (--allow-test 없음)")
            continue
        if run.done(s) and s not in ALWAYS_RERUN:
            run.log(f"{s} 이미 완료 → 건너뜀")
            continue
        t = time.perf_counter()
        run.set(s, "running")
        run.log(f"{s} 시작: {FUNCS[s].__doc__.strip().splitlines()[0] if FUNCS[s].__doc__ else ''}")
        try:
            out = FUNCS[s](run, ctx, kl=kl, allow_test=a.allow_test)
            sec = time.perf_counter() - t
            out = {"step": s, "finished": now(), "elapsed_sec": sec, **out}
            write_json(run.path(s), out)
            state = out.get("status", "DONE") if s in ("E07", "E08") else "DONE"
            run.set(s, state, elapsed_sec=round(sec, 2))
            run.log(f"{s} {state} ({sec:.1f}s)")
            err = run.dir / f"{s}.error.json"
            if err.exists():
                err.unlink()
        except DependencyMissing as e:
            run.set(s, "BLOCKED_BY_DEPENDENCY", missing=str(e))
            run.log(f"{s} 선행 단계 없음: {e}")
        except Exception as e:
            write_json(run.dir / f"{s}.error.json", {"step": s, "error": f"{e.__class__.__name__}: {e}",
                                                     "traceback": traceback.format_exc(), "at": now()})
            run.set(s, "FAILED", error=f"{e.__class__.__name__}: {e}")
            run.log(f"{s} FAILED: {e.__class__.__name__}: {e}")
    run.log("종료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
