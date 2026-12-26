"""W4 실험 키트 v2 입력 계약·검증·로더 (3차 D4). 실험 자체는 scripts/run_kit_v2.py.

키트 v1(hamo_w4_weight_kit_v1) 위에 DATA_REQUEST.md R1~R5·R9 파일을 '같은 가명 순서'로 얹는다.
- users 순서: users.parquet 의 (group, row). 후보 순서: candidates(.._v2).parquet 의 col.
- 파일은 키트 폴더 또는 별도 v2 폴더에 둔다. 각 폴더의 SHA256SUMS.txt 에 적힌 해시와 맞아야 한다
  (기본: 목록에 없는 v2 파일도 '검증 안 됨'으로 막는다. allow_unhashed=True 면 경고만).
- 검증 실패·누락 파일에 의존하는 실험은 BLOCKED. 값을 지어내 채우지 않는다.
- test 그룹은 여기서 읽지 않는다 (group 인자 기본 valid. test 는 러너가 --allow-test + 선택 manifest 일 때만).

계약 (열: dtype 종류) — 자세한 설명은 docs/KIT_V2_README.md
- candidates_v2.parquet  (R1): col:int, artist_key:str, S_a:float, pop_users:float, has_tag_vector:bool, s_observed:bool
- {g}_v2.npz + {g}_v2_P*.npz (R1): S, POP, known_*, sus_*, disc_* (v1 과 같은 키, 후보 = candidates_v2), P
- users_v2.parquet       (R2): v1 열 + coverage_artist_days, coverage_listens, n_artists_pre, top_artist_share_pre,
                                artist_entropy_pre
- {g}_P_recent.npz       (R5): P_30d, P_90d, P_180d, P_hl30, P_hl90, P_hl180 (사용자×후보), n_30d, n_90d, n_180d
- {g}_omitted_truth.parquet (R4): row, n_sus_outside, n_disc_outside, n_outside_no_tag, n_outside_no_S, n_outside_both
- prior_eval_alpha.parquet (R3): artist_key, n_valid, k_sustained, n_eff, k_eff, global_mu, alpha, version
- {g}_track_truth.parquet (R9, 선택): row:int, track_key:str, sustained_track:bool
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from hamo.audit.candidate_eval import R4_COLUMNS, validate_r4

V1_USERS_COLS = {"group": "str", "row": "int", "user": "str", "n_valid_artist_days": "int", "has_profile": "bool"}
V1_CAND_COLS = {"col": "int", "artist_key": "str", "S_a": "float", "pop_users": "float"}
NPZ_KEYS = ("S", "POP", "known_indptr", "known_indices", "sus_indptr", "sus_indices", "disc_indptr", "disc_indices")
P_RECENT_KEYS = ("P_30d", "P_90d", "P_180d", "P_hl30", "P_hl90", "P_hl180")
P_RECENT_N = ("n_30d", "n_90d", "n_180d")
USERS_V2_EXTRA = {"coverage_artist_days": "float", "coverage_listens": "float", "n_artists_pre": "int",
                  "top_artist_share_pre": "float", "artist_entropy_pre": "float"}
CAND_V2_EXTRA = {"has_tag_vector": "bool", "s_observed": "bool"}
PRIOR_COLS = {"artist_key": "str", "n_valid": "num", "k_sustained": "num", "n_eff": "float", "k_eff": "float",
              "global_mu": "float", "alpha": "num", "version": "str"}
TRACK_TRUTH_COLS = {"row": "int", "track_key": "str", "sustained_track": "bool"}


def file_names(group: str = "valid") -> dict[str, str]:
    return {"candidates_v2": "candidates_v2.parquet", "valid_v2": f"{group}_v2.npz",
            "users_v2": "users_v2.parquet", "P_recent": f"{group}_P_recent.npz",
            "omitted_truth": f"{group}_omitted_truth.parquet", "prior_eval_alpha": "prior_eval_alpha.parquet",
            "track_truth": f"{group}_track_truth.parquet"}


# 실험 → 필요한 v2 계약 (v1 키트는 항상 필요). 모듈은 선택 의존(없으면 그 부분만 BLOCKED)
EXPERIMENTS = {
    "X0_integrity": {"needs": [], "modules": [], "what": "v1·v2 해시, 계약 검증"},
    "X1_v1_baseline": {"needs": [], "modules": [], "what": "v1 valid 기준 지표(인기·S·w=0.5, K=10/20/50)"},
    "X2_coverage_weights": {"needs": ["users_v2"], "modules": ["hamo.recommend.confidence"],
                            "what": "coverage 기반 w (5-fold 사용자 CV) vs 고정 w=0.5"},
    "X3_missing_policy_real": {"needs": ["candidates_v2", "valid_v2"], "modules": ["hamo.recommend.missing"],
                               "what": "태그 없는 실후보에 결측 정책 A~F (실제 정답)"},
    "X4_recent_taste": {"needs": ["P_recent"], "modules": [], "what": "최근 취향 P (30/90/180일, 반감기) vs 전체 P"},
    "X5_candidate_omission": {"needs": [], "optional": ["omitted_truth"], "modules": [],
                              "what": "후보 생성 누락률(R4)·후보 안/밖 분리 (v1 만으로는 정의상 oracle=1)"},
    "X6_candidate_generation": {"needs": ["candidates_v2", "valid_v2"], "modules": [],
                                "what": "기존 후보 조건(태그∧S) vs 새 조건(S 관측 전체)"},
    "X7_alpha_expansion": {"needs": ["prior_eval_alpha"], "modules": ["hamo.models.prior"],
                           "what": "α 확장(200/500/1000/2000)의 W4 랭킹 (5-fold CV)"},
    "X8_track_truth": {"needs": ["track_truth"], "modules": [],
                       "what": "곡 단위 정답 계약 확인 (키트 점수는 아티스트 단위라 곡 단위 평가는 BLOCKED)"},
}


# ---------------------------------------------------------------- 공통 검사
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(d: Path) -> dict[str, str] | None:
    p = Path(d) / "SHA256SUMS.txt"
    if not p.exists():
        return None
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            out[name.strip().lstrip("*")] = h.strip().lower()
    return out


def verify_hashes(d: Path, names: list[str] | None = None) -> dict:
    """d/SHA256SUMS.txt 검증. names 를 주면 그 파일들만(목록에 없으면 unlisted). 반환: {ok, mismatch, missing, unlisted, checked}."""
    d = Path(d)
    sums = read_sums(d)
    res = {"dir": d.as_posix(), "sums_file": sums is not None, "checked": {}, "mismatch": [], "missing": [], "unlisted": []}
    if sums is None:
        res["unlisted"] = [n for n in (names or []) if (d / n).exists()]
        res["ok"] = False
        return res
    targets = names if names is not None else list(sums)
    for n in targets:
        p = d / n
        if n not in sums:
            if p.exists():
                res["unlisted"].append(n)
            continue
        if not p.exists():
            res["missing"].append(n)
            continue
        h = sha256_file(p)
        res["checked"][n] = h
        if h != sums[n]:
            res["mismatch"].append(n)
    res["ok"] = not res["mismatch"] and not res["missing"]
    return res


def _kind_ok(s: pd.Series, kind: str) -> bool:
    t = pd.api.types
    if kind == "int":
        return t.is_integer_dtype(s)
    if kind == "float":
        return t.is_float_dtype(s)
    if kind == "num":
        return t.is_numeric_dtype(s) and not t.is_bool_dtype(s)
    if kind == "bool":
        return t.is_bool_dtype(s)
    if kind == "str":
        return t.is_string_dtype(s) or t.is_object_dtype(s)
    raise ValueError(kind)


def check_columns(df: pd.DataFrame, spec: dict[str, str]) -> list[str]:
    errs = [f"열 누락: {c}" for c in spec if c not in df.columns]
    errs += [f"{c}: dtype {df[c].dtype} 은 {k} 가 아님" for c, k in spec.items() if c in df.columns and not _kind_ok(df[c], k)]
    return errs


@dataclass
class FileReport:
    key: str
    file: str
    present: bool = False
    ok: bool = False
    hash_ok: bool | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"key": self.key, "file": self.file, "present": self.present, "ok": self.ok, "hash_ok": self.hash_ok,
                "errors": self.errors, "warnings": self.warnings, "info": self.info}


def _csr_ok(indptr: np.ndarray, indices: np.ndarray, nu: int, nc: int, name: str) -> list[str]:
    e = []
    if indptr.ndim != 1 or len(indptr) != nu + 1:
        return [f"{name}_indptr 길이 {len(indptr)} ≠ 사용자 수+1 ({nu + 1})"]
    if indptr[0] != 0 or np.any(np.diff(indptr) < 0) or indptr[-1] != len(indices):
        e.append(f"{name}_indptr 단조 증가·끝값 불일치")
    if len(indices) and (indices.min() < 0 or indices.max() >= nc):
        e.append(f"{name}_indices 가 후보 열 범위 0..{nc - 1} 밖")
    return e


def csr_to_sets(indptr: np.ndarray, indices: np.ndarray) -> list[set[int]]:
    return [set(indices[indptr[i]:indptr[i + 1]].tolist()) for i in range(len(indptr) - 1)]


# ---------------------------------------------------------------- v1 기준
def load_v1_meta(kit: Path, group: str = "valid") -> dict:
    """v1 users(그룹, row 순)·candidates(col 순). 계약 위반은 ValueError."""
    kit = Path(kit)
    users = pd.read_parquet(kit / "users.parquet")
    cands = pd.read_parquet(kit / "candidates.parquet")
    errs = check_columns(users, V1_USERS_COLS) + check_columns(cands, V1_CAND_COLS)
    if errs:
        raise ValueError(f"키트 v1 계약 위반: {errs}")
    u = users[users.group == group].sort_values("row").reset_index(drop=True)
    if not np.array_equal(u.row.to_numpy(), np.arange(len(u))):
        raise ValueError(f"users.parquet {group} row 가 0..n-1 연속이 아님")
    c = cands.sort_values("col").reset_index(drop=True)
    if not np.array_equal(c.col.to_numpy(), np.arange(len(c))):
        raise ValueError("candidates.parquet col 이 0..n-1 연속이 아님")
    return {"users": u, "candidates": c, "nu": len(u), "nc": len(c)}


# ---------------------------------------------------------------- 파일별 검증
def _validate_users_v2(p: Path, v1: dict, group: str, r: FileReport) -> None:
    df = pd.read_parquet(p)
    r.errors += check_columns(df, {**V1_USERS_COLS, **USERS_V2_EXTRA})
    if r.errors:
        return
    g = df[df.group == group]
    if not g.row.is_monotonic_increasing:
        r.warnings.append(f"{group} 행이 row 순으로 정렬돼 있지 않음 (로더가 정렬)")
    g = g.sort_values("row").reset_index(drop=True)
    u1 = v1["users"]
    if len(g) != len(u1) or not np.array_equal(g.row.to_numpy(), u1.row.to_numpy()):
        r.errors.append(f"{group} row 집합이 users.parquet 와 다름 ({len(g)} vs {len(u1)})")
        return
    for c in ("user", "n_valid_artist_days", "has_profile"):
        if not np.array_equal(g[c].to_numpy(), u1[c].to_numpy()):
            r.errors.append(f"{group}: row 별 {c} 가 users.parquet 와 다름 (순서·사용자 불일치)")
    for c in ("coverage_artist_days", "coverage_listens", "top_artist_share_pre"):
        v = g[c].to_numpy(float)
        if np.any((v[np.isfinite(v)] < 0) | (v[np.isfinite(v)] > 1)) or np.any(np.isinf(v)):
            r.errors.append(f"{c}: [0,1] 밖 또는 inf")
        r.info[f"{c}_nan"] = int(np.isnan(v).sum())
    if (g.n_artists_pre < 0).any():
        r.errors.append("n_artists_pre 음수")
    e = g.artist_entropy_pre.to_numpy(float)
    if np.any(e[np.isfinite(e)] < 0):
        r.errors.append("artist_entropy_pre 음수")
    cov_prof = g.loc[g.has_profile, "coverage_artist_days"]
    r.info.update({"users": len(g), "profile_users_with_coverage": int(cov_prof.notna().sum())})


def _validate_cands_v2(p: Path, v1: dict, r: FileReport) -> pd.DataFrame | None:
    df = pd.read_parquet(p)
    r.errors += check_columns(df, {**V1_CAND_COLS, **CAND_V2_EXTRA})
    if r.errors:
        return None
    if not df.col.is_monotonic_increasing:
        r.warnings.append("col 순으로 정렬돼 있지 않음 (로더가 정렬)")
    df = df.sort_values("col").reset_index(drop=True)
    if not np.array_equal(df.col.to_numpy(), np.arange(len(df))):
        r.errors.append("col 이 0..n-1 연속이 아님")
    if df.artist_key.duplicated().any():
        r.errors.append("artist_key 중복")
    s = df.S_a.to_numpy(float)
    if np.any(~np.isfinite(s) & df.s_observed.to_numpy()):
        r.errors.append("s_observed=True 인데 S_a 가 NaN/inf")
    v1c = v1["candidates"]
    m = v1c[["artist_key", "S_a"]].merge(df[["artist_key", "S_a", "has_tag_vector", "s_observed"]], on="artist_key",
                                         how="left", suffixes=("_v1", "_v2"))
    if m.S_a_v2.isna().any() and m.s_observed.isna().any():
        r.errors.append(f"v1 후보 {int(m.s_observed.isna().sum())}개가 candidates_v2 에 없음 (v1 ⊂ v2 위반)")
    else:
        if not (m.has_tag_vector.astype(bool) & m.s_observed.astype(bool)).all():
            r.errors.append("v1 후보 중 has_tag_vector/s_observed=False 가 있음 (v1 후보 조건 위반)")
        d = float(np.nanmax(np.abs(m.S_a_v1.to_numpy(float) - m.S_a_v2.to_numpy(float))))
        r.info["v1_S_a_max_abs_diff"] = d
        if d > 1e-6:
            r.warnings.append(f"v1 후보 S_a 가 v1 과 다름 (최대 차이 {d:.3g})")
    r.info.update({"candidates": len(df), "has_tag_vector_false": int((~df.has_tag_vector).sum()),
                   "s_observed_false": int((~df.s_observed).sum()),
                   "v1_condition_true": int((df.has_tag_vector & df.s_observed).sum())})
    return df


def _validate_npz_v2(d: Path, name: str, nu: int, cands_v2: pd.DataFrame | None, r: FileReport) -> None:
    if cands_v2 is None:
        r.errors.append("candidates_v2 가 유효하지 않아 크기를 확인할 수 없음")
        return
    nc = len(cands_v2)
    z = np.load(d / name)
    miss = [k for k in NPZ_KEYS if k not in z.files]
    if miss:
        r.errors.append(f"키 누락: {miss}")
        return
    for k in ("S", "POP"):
        if z[k].shape != (nc,):
            r.errors.append(f"{k} shape {z[k].shape} ≠ ({nc},)")
    for nm in ("known", "sus", "disc"):
        r.errors += _csr_ok(z[f"{nm}_indptr"], z[f"{nm}_indices"], nu, nc, nm)
    stem = name[:-4]
    parts = sorted(d.glob(f"{stem}_P*.npz"))
    r.info["P_parts"] = [p.name for p in parts]
    if not parts:
        r.errors.append(f"{stem}_P*.npz 없음")
        return
    P = np.concatenate([np.load(p)["P"] for p in parts], axis=0)
    if P.shape != (nu, nc):
        r.errors.append(f"P shape {P.shape} ≠ ({nu}, {nc})")
        return
    notag = ~cands_v2.has_tag_vector.to_numpy()
    if np.isfinite(P[:, notag]).any():
        r.errors.append("has_tag_vector=False 열에 유한한 P 가 있음 (태그 없는 후보는 P=NaN 이어야 함)")
    S = z["S"].astype(float)
    if np.isfinite(S[~cands_v2.s_observed.to_numpy()]).any():
        r.warnings.append("s_observed=False 후보에 유한한 S 가 있음")
    if not np.allclose(S[cands_v2.s_observed.to_numpy()], cands_v2.S_a.to_numpy(float)[cands_v2.s_observed.to_numpy()],
                       atol=1e-6, equal_nan=True):
        r.errors.append("npz S 가 candidates_v2 S_a 와 다름")
    sus = csr_to_sets(z["sus_indptr"], z["sus_indices"])
    disc = csr_to_sets(z["disc_indptr"], z["disc_indices"])
    if any(not s <= dd for s, dd in zip(sus, disc)):
        r.errors.append("지속 정답 ⊄ 발견 정답인 사용자 있음")
    r.info.update({"users": nu, "candidates": nc, "users_with_sustained": int(sum(bool(s) for s in sus))})


def _validate_p_recent(p: Path, nu: int, nc_options: dict[str, int], r: FileReport) -> None:
    z = np.load(p)
    have = [k for k in P_RECENT_KEYS if k in z.files]
    r.info["P_keys"] = have
    r.info["P_keys_missing"] = [k for k in P_RECENT_KEYS if k not in z.files]
    if not have:
        r.errors.append(f"P_recent 키 없음 (필요: {P_RECENT_KEYS})")
        return
    shapes = {z[k].shape for k in have}
    if len(shapes) != 1:
        r.errors.append(f"P 변형의 shape 가 서로 다름: {shapes}")
        return
    shp = shapes.pop()
    space = [name for name, nc in nc_options.items() if shp == (nu, nc)]
    if not space:
        r.errors.append(f"P shape {shp} 가 (사용자 {nu}, 후보 {sorted(nc_options.values())}) 와 맞지 않음")
        return
    r.info["candidate_space"] = space[0]
    for k in have:
        a = z[k]
        if a.dtype.kind != "f":
            r.errors.append(f"{k}: float 이 아님 ({a.dtype})")
        elif np.isinf(a).any():
            r.errors.append(f"{k}: inf 포함")
    for k in P_RECENT_N:
        if k in z.files:
            a = z[k]
            if a.shape != (nu,) or (np.asarray(a, float) < 0).any():
                r.errors.append(f"{k}: shape ≠ ({nu},) 또는 음수")
        else:
            r.warnings.append(f"{k} 없음 (최근 기록량 보고 생략)")


def _validate_prior(p: Path, v1: dict, r: FileReport) -> None:
    df = pd.read_parquet(p)
    r.errors += check_columns(df, PRIOR_COLS)
    if r.errors:
        return
    if df.artist_key.duplicated().any():
        r.errors.append("artist_key 중복")
    for c in ("global_mu", "alpha", "version"):
        if df[c].nunique() != 1:
            r.errors.append(f"{c} 가 유일하지 않음")
    if (df.n_eff < 0).any() or (df.k_eff < 0).any() or (df.k_eff > df.n_eff + 1e-9).any():
        r.errors.append("n_eff/k_eff 음수 또는 k_eff > n_eff")
    try:
        prior_mod = importlib.import_module("hamo.models.prior")
        if hasattr(prior_mod, "validate_prior_contract"):
            rep = prior_mod.validate_prior_contract(df, purpose="eval")
            r.info["hamo.models.prior.validate_prior_contract"] = {k: rep.get(k) for k in ("ok", "errors", "warnings") if k in rep}
            if not rep.get("ok", True):
                r.errors += [f"prior 계약: {e}" for e in rep.get("errors", [])]
    except ImportError:
        r.warnings.append("hamo.models.prior 없음 — 기본 검사만")
    cov = v1["candidates"].artist_key.isin(df.artist_key)
    r.info.update({"artists": len(df), "v1_candidates_covered": int(cov.sum()), "v1_candidates": len(cov),
                   "alpha": float(df.alpha.iloc[0]) if len(df) else None, "version": str(df.version.iloc[0]) if len(df) else None})
    if not cov.all():
        r.warnings.append(f"v1 후보 {int((~cov).sum())}개가 prior 에 없음 (μ 사용)")


def _validate_track_truth(p: Path, nu: int, r: FileReport) -> None:
    df = pd.read_parquet(p)
    r.errors += check_columns(df, TRACK_TRUTH_COLS)
    if r.errors:
        return
    if ((df.row < 0) | (df.row >= nu)).any():
        r.errors.append(f"row 가 0..{nu - 1} 범위 밖")
    if df.duplicated(["row", "track_key"]).any():
        r.errors.append("(row, track_key) 중복")
    looks_artist = df.track_key.astype(str).str.startswith("mb:").mean() if len(df) else 0.0
    if looks_artist > 0.5:
        r.errors.append("track_key 대부분이 아티스트 키 형식(mb:) — 아티스트 정답을 곡 정답으로 넣지 말 것")
    r.info.update({"rows": len(df), "users": int(df.row.nunique()), "sustained_tracks": int(df.sustained_track.sum())})


def validate_kit_v2(kit: Path, v2_dir: Path | None = None, group: str = "valid", allow_unhashed: bool = False) -> dict:
    """v1 키트 + v2 파일 검증. 반환: {"v1": {...}, "files": {key: FileReport dict}, "experiments": {...}}."""
    kit = Path(kit)
    v2_dir = Path(v2_dir) if v2_dir else kit
    names = file_names(group)
    out: dict = {"kit": kit.as_posix(), "v2_dir": v2_dir.as_posix(), "group": group, "allow_unhashed": allow_unhashed}
    # v1
    v2_stems = [n[:-len(".parquet")] if n.endswith(".parquet") else n[:-4] for n in names.values()]
    sums_v1 = read_sums(kit) or {}
    v1_names = [n for n in sums_v1 if not any(n.startswith(s) for s in v2_stems)]
    v1_hash = verify_hashes(kit, v1_names) if sums_v1 else verify_hashes(kit)
    try:
        v1 = load_v1_meta(kit, group)
        v1_err = []
    except Exception as e:
        v1, v1_err = None, [f"{e.__class__.__name__}: {e}"]
    out["v1"] = {"hash": {k: v for k, v in v1_hash.items() if k != "checked"}, "hash_files": len(v1_hash["checked"]),
                 "ok": bool(v1_hash["ok"] and v1 is not None and not v1_hash["unlisted"]), "errors": v1_err,
                 "users": None if v1 is None else v1["nu"], "candidates": None if v1 is None else v1["nc"]}
    # v2 파일 목록 (P 부분 파일 포함)
    present = {k: (v2_dir / n).exists() for k, n in names.items()}
    hash_targets = [n for k, n in names.items() if present[k]]
    if present["valid_v2"]:
        hash_targets += [p.name for p in sorted(v2_dir.glob(f"{names['valid_v2'][:-4]}_P*.npz"))]
    v2_hash = verify_hashes(v2_dir, hash_targets) if hash_targets else {"ok": True, "mismatch": [], "missing": [],
                                                                           "unlisted": [], "checked": {}, "sums_file": None}
    out["v2_hash"] = {k: v for k, v in v2_hash.items() if k != "checked"}
    out["v2_hash_checked"] = v2_hash.get("checked", {})
    reports: dict[str, FileReport] = {}
    cands_v2 = None
    for key in ("candidates_v2", "valid_v2", "users_v2", "P_recent", "omitted_truth", "prior_eval_alpha", "track_truth"):
        n = names[key]
        r = FileReport(key, n, present=present[key])
        reports[key] = r
        if not r.present:
            continue
        rel = [n] + (r.info.get("P_parts", []) if key == "valid_v2" else [])
        if key == "valid_v2":
            rel += [p.name for p in sorted(v2_dir.glob(f"{n[:-4]}_P*.npz"))]
        bad = [x for x in rel if x in v2_hash["mismatch"]]
        unl = [x for x in rel if x in v2_hash["unlisted"]]
        r.hash_ok = not bad and not unl
        if bad:
            r.errors.append(f"SHA256 불일치: {bad}")
        if unl:
            (r.warnings if allow_unhashed else r.errors).append(f"SHA256SUMS 에 없음(검증 안 됨): {unl}")
        if v1 is None:
            r.errors.append("v1 키트가 유효하지 않음")
            continue
        try:
            p = v2_dir / n
            if key == "candidates_v2":
                cands_v2 = _validate_cands_v2(p, v1, r)
            elif key == "valid_v2":
                _validate_npz_v2(v2_dir, n, v1["nu"], cands_v2 if not reports["candidates_v2"].errors else None, r)
            elif key == "users_v2":
                _validate_users_v2(p, v1, group, r)
            elif key == "P_recent":
                opts = {"v1": v1["nc"]}
                if cands_v2 is not None:
                    opts["v2"] = len(cands_v2)
                _validate_p_recent(p, v1["nu"], opts, r)
            elif key == "omitted_truth":
                df = pd.read_parquet(p)
                r.errors += validate_r4(df, v1["nu"])
                r.info["rows"] = len(df)
            elif key == "prior_eval_alpha":
                _validate_prior(p, v1, r)
            elif key == "track_truth":
                _validate_track_truth(p, v1["nu"], r)
        except Exception as e:
            r.errors.append(f"읽기 실패 {e.__class__.__name__}: {e}")
        r.ok = r.present and not r.errors
    out["files"] = {k: r.as_dict() for k, r in reports.items()}
    out["experiments"] = runnable(out)
    return out


def _module_ok(m: str) -> bool:
    try:
        importlib.import_module(m)
        return True
    except Exception:
        return False


def runnable(val: dict) -> dict:
    """검증 결과 → 실험별 RUNNABLE / BLOCKED(누락·무효 파일, 모듈)."""
    res = {}
    v1_ok = val["v1"]["ok"]
    for exp, spec in EXPERIMENTS.items():
        blocked = [] if v1_ok else ["kit_v1 (해시/계약 실패)"]
        for need in spec["needs"]:
            f = val["files"][need]
            if not f["present"]:
                blocked.append(f"{f['file']} 없음")
            elif not f["ok"]:
                blocked.append(f"{f['file']} 무효: {f['errors'][:3]}")
        mods = [m for m in spec["modules"] if not _module_ok(m)]
        opt = [o for o in spec.get("optional", []) if not val["files"][o]["ok"]]
        state = "BLOCKED" if blocked else ("RUNNABLE_PARTIAL" if (mods or opt) else "RUNNABLE")
        res[exp] = {"state": state, "blocked_by": blocked, "missing_modules": mods,
                    "missing_optional": [val["files"][o]["file"] for o in opt], "what": spec["what"]}
    return res


# ---------------------------------------------------------------- 로더
def import_kit_lib(kit: Path):
    """kit_lib 을 바이트코드 없이 불러온다 (키트 폴더에 __pycache__ 를 만들지 않음)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(kit))
    try:
        sys.modules.pop("kit_lib", None)
        return importlib.import_module("kit_lib")
    finally:
        sys.path.remove(str(kit))
        sys.dont_write_bytecode = old


@dataclass
class KitMatrices:
    """한 후보 공간(v1 또는 v2)의 평가 재료. S/P/POP 은 이미 들은 후보 NaN 처리한 원값."""
    name: str
    users: pd.DataFrame
    candidates: pd.DataFrame
    S_raw: np.ndarray
    P_raw: np.ndarray
    POP_raw: np.ndarray
    known_mask: np.ndarray
    rel_sustained: list
    rel_discovered: list
    n: np.ndarray
    has_p: np.ndarray

    @property
    def shape(self):
        return self.P_raw.shape


def _assemble(name, users, cands, z: dict, P: np.ndarray) -> KitMatrices:
    nu, nc = P.shape
    known = csr_to_sets(z["known_indptr"], z["known_indices"])
    mask = np.zeros((nu, nc), dtype=bool)
    for i, s in enumerate(known):
        if s:
            mask[i, list(s)] = True
    S = np.tile(z["S"].astype(np.float32), (nu, 1))
    POP = np.tile(z["POP"].astype(np.float32), (nu, 1))
    P = P.astype(np.float32).copy()
    for M in (S, P, POP):
        M[mask] = np.nan
    return KitMatrices(name, users, cands, S, P, POP, mask, csr_to_sets(z["sus_indptr"], z["sus_indices"]),
                       csr_to_sets(z["disc_indptr"], z["disc_indices"]),
                       users.n_valid_artist_days.to_numpy(float), users.has_profile.to_numpy(bool))


def load_v1(kit: Path, group: str = "valid") -> KitMatrices:
    kit = Path(kit)
    meta = load_v1_meta(kit, group)
    z = dict(np.load(kit / f"{group}.npz"))
    parts = sorted(kit.glob(f"{group}_P[0-9]*.npz"))
    P = np.concatenate([np.load(p)["P"] for p in parts], axis=0)
    return _assemble("v1", meta["users"], meta["candidates"], z, P)


def load_v2(kit: Path, v2_dir: Path | None = None, group: str = "valid") -> KitMatrices:
    """검증을 통과한 v2 파일만 부를 것 (validate_kit_v2 먼저)."""
    v2_dir = Path(v2_dir) if v2_dir else Path(kit)
    meta = load_v1_meta(kit, group)
    cands = pd.read_parquet(v2_dir / "candidates_v2.parquet").sort_values("col").reset_index(drop=True)
    z = dict(np.load(v2_dir / f"{group}_v2.npz"))
    parts = sorted(v2_dir.glob(f"{group}_v2_P*.npz"))
    P = np.concatenate([np.load(p)["P"] for p in parts], axis=0)
    return _assemble("v2", meta["users"], cands, z, P)


def load_users_v2(v2_dir: Path, group: str = "valid") -> pd.DataFrame:
    u = pd.read_parquet(Path(v2_dir) / "users_v2.parquet")
    return u[u.group == group].sort_values("row").reset_index(drop=True)


def load_p_recent(v2_dir: Path, group: str = "valid") -> dict:
    z = np.load(Path(v2_dir) / f"{group}_P_recent.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- 점수
def normalized(M: np.ndarray, method: str = "pct_n") -> np.ndarray:
    """행별 정규화 (hamo.recommend.normalize.normalize_rows, 기본 = 오프라인 W4 의 pct_n)."""
    from hamo.recommend.normalize import normalize_rows
    return normalize_rows(M, method).astype(np.float32)


def combine(S: np.ndarray, P: np.ndarray, has_p: np.ndarray, w) -> np.ndarray:
    """R = w·P + (1-w)·S — kit_lib.combine 과 같은 정의 (P 가 NaN 인 칸은 0 으로 넣는다. v1 에는 프로필 사용자의
    P 결측이 없으므로 차이가 없지만, v2 의 태그 없는 후보에는 쓰지 말고 hamo.recommend.missing 정책을 쓸 것).
    w: 스칼라 또는 사용자별 배열. 프로필 없는 사용자 w=0. S 가 NaN 이면 후보 아님."""
    nu = S.shape[0]
    wv = np.where(has_p, np.broadcast_to(np.asarray(w, float), (nu,)), 0.0)[:, None]
    R = wv * np.nan_to_num(P, nan=0.0) + (1 - wv) * S
    R[np.isnan(S)] = np.nan
    return R


def folds(nu: int, k: int = 5, seed: int = 42) -> np.ndarray:
    """사용자 5-fold (2차 run_phase2.folds 와 같은 배정)."""
    perm = np.random.default_rng(seed).permutation(nu)
    f = np.empty(nu, int)
    for i, chunk in enumerate(np.array_split(perm, k)):
        f[chunk] = i
    return f


__all__ = ["EXPERIMENTS", "R4_COLUMNS", "validate_kit_v2", "verify_hashes", "runnable", "load_v1", "load_v2",
           "load_users_v2", "load_p_recent", "import_kit_lib", "combine", "normalized", "folds", "file_names"]
