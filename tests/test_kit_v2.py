"""키트 v2 계약 검증·러너 (hamo.audit.kit_v2, scripts/run_kit_v2.py) — tmp_path 의 작은 합성 키트로만 확인."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hamo.audit import kit_v2 as kv

ROOT = Path(__file__).resolve().parents[1]
NU, NT, NC1, NEXTRA_NOTAG, NEXTRA_NOS = 40, 6, 30, 6, 4
NC2 = NC1 + NEXTRA_NOTAG + NEXTRA_NOS


def _csr(sets):
    indptr = np.zeros(len(sets) + 1, np.int64)
    idx = []
    for i, s in enumerate(sets):
        idx += sorted(s)
        indptr[i + 1] = len(idx)
    return indptr, np.asarray(idx, np.int32)


def _npz(path, S, POP, known, sus, disc, **extra):
    d = {"S": S.astype(np.float32), "POP": POP.astype(np.float32)}
    for name, sets in (("known", known), ("sus", sus), ("disc", disc)):
        d[f"{name}_indptr"], d[f"{name}_indices"] = _csr(sets)
    np.savez(path, **d, **extra)


def write_sums(d: Path):
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(d.iterdir())
             if p.is_file() and p.name != "SHA256SUMS.txt"]
    (d / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_kit(d: Path, v2: bool = True) -> Path:
    """합성 키트 (v1 + 선택 v2). 사용자 40명(valid) + 6명(test), 후보 v1 30개, v2 40개."""
    rng = np.random.default_rng(7)
    d.mkdir(parents=True, exist_ok=True)
    has_p = np.arange(NU) % 5 != 0
    n = rng.integers(1, 3000, NU)
    users = pd.DataFrame({"group": ["valid"] * NU + ["test"] * NT, "row": list(range(NU)) + list(range(NT)),
                          "user": [f"v{i:04d}" for i in range(NU)] + [f"t{i:04d}" for i in range(NT)],
                          "n_valid_artist_days": np.r_[np.where(has_p, n, 0), np.ones(NT, int)].astype(np.int64),
                          "has_profile": np.r_[has_p, np.ones(NT, bool)]})
    users.to_parquet(d / "users.parquet", index=False)
    akeys = [f"mb:a{j:03d}" for j in range(NC2)]
    S2 = rng.uniform(0.05, 0.2, NC2)
    S2[NC1 + NEXTRA_NOTAG:] = np.nan
    POP2 = rng.integers(10, 500, NC2).astype(float)
    cands = pd.DataFrame({"col": np.arange(NC1, dtype=np.int64), "artist_key": akeys[:NC1],
                          "artist_name": akeys[:NC1], "S_a": S2[:NC1].astype(np.float32),
                          "pop_users": POP2[:NC1].astype(np.float32)})
    cands.to_parquet(d / "candidates.parquet", index=False)
    known2 = [set(rng.choice(NC2, 3, replace=False).tolist()) for _ in range(NU)]
    disc2 = [set(rng.choice([j for j in range(NC2) if j not in k], rng.integers(0, 6), replace=False).tolist())
             for k in known2]
    sus2 = [set(sorted(s)[: len(s) // 2]) for s in disc2]
    P2 = rng.uniform(0, 1, (NU, NC2)).astype(np.float32)
    P2[~has_p] = np.nan
    P2[:, NC1:NC1 + NEXTRA_NOTAG] = np.nan
    # v1 = 앞 30 열만 (정답·known 도 v1 후보 안으로 제한)
    r1 = lambda ss: [{j for j in s if j < NC1} for s in ss]  # noqa: E731
    for grp, nu in (("valid", NU), ("test", NT)):
        _npz(d / f"{grp}.npz", S2[:NC1], POP2[:NC1], r1(known2[:nu]), r1(sus2[:nu]), r1(disc2[:nu]))
        np.savez(d / f"{grp}_P1.npz", P=P2[:nu // 2, :NC1])
        np.savez(d / f"{grp}_P2.npz", P=P2[nu // 2:nu, :NC1])
    (d / "kit_lib.py").write_text("# synthetic\n", encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps({"kit": "synthetic_test_kit"}), encoding="utf-8")
    if v2:
        c2 = pd.DataFrame({"col": np.arange(NC2, dtype=np.int64), "artist_key": akeys, "artist_name": akeys,
                           "S_a": S2.astype(np.float32), "pop_users": POP2.astype(np.float32),
                           "has_tag_vector": np.r_[np.ones(NC1, bool), np.zeros(NEXTRA_NOTAG, bool), np.ones(NEXTRA_NOS, bool)],
                           "s_observed": np.r_[np.ones(NC1 + NEXTRA_NOTAG, bool), np.zeros(NEXTRA_NOS, bool)]})
        c2.to_parquet(d / "candidates_v2.parquet", index=False)
        _npz(d / "valid_v2.npz", S2, POP2, known2, sus2, disc2)
        np.savez(d / "valid_v2_P1.npz", P=P2)
        u2 = users.copy()
        u2["coverage_artist_days"] = np.where(u2.has_profile, rng.uniform(0.2, 1, len(u2)), np.nan)
        u2["coverage_listens"] = np.where(u2.has_profile, rng.uniform(0.2, 1, len(u2)), np.nan)
        u2["n_artists_pre"] = rng.integers(1, 300, len(u2)).astype(np.int64)
        u2["top_artist_share_pre"] = rng.uniform(0.01, 0.5, len(u2))
        u2["artist_entropy_pre"] = rng.uniform(0, 6, len(u2))
        u2.to_parquet(d / "users_v2.parquet", index=False)
        rec = {k: np.clip(P2[:, :NC1] + rng.normal(0, 0.1, (NU, NC1)), 0, 1).astype(np.float32) for k in kv.P_RECENT_KEYS}
        rec["P_30d"][3] = np.nan                       # 최근 기록 없는 사용자
        np.savez(d / "valid_P_recent.npz", **rec, n_30d=rng.integers(0, 30, NU), n_90d=rng.integers(0, 90, NU),
                 n_180d=rng.integers(0, 180, NU))
        nd = rng.integers(0, 4, NU)
        r4 = pd.DataFrame({"row": np.arange(NU, dtype=np.int64), "n_sus_outside": (nd // 2).astype(np.int64),
                           "n_disc_outside": nd.astype(np.int64), "n_outside_no_tag": (nd // 2).astype(np.int64),
                           "n_outside_no_S": np.zeros(NU, np.int64), "n_outside_both": np.zeros(NU, np.int64)})
        r4.to_parquet(d / "valid_omitted_truth.parquet", index=False)
        n_eff = rng.uniform(200, 500, NC1)
        pr = pd.DataFrame({"artist_key": akeys[:NC1], "n_valid": n_eff.round().astype(np.int64),
                           "k_sustained": (n_eff * 0.1).round().astype(np.int64), "n_eff": n_eff,
                           "k_eff": S2[:NC1].astype(np.float32).astype(float) * (n_eff + 100) - 100 * 0.1, "global_mu": 0.1, "alpha": 100, "version": "eval_train_users_syn"})
        pr.to_parquet(d / "prior_eval_alpha.parquet", index=False)
        pd.DataFrame({"row": np.array([0, 0, 1], np.int64), "track_key": ["tr:1", "tr:2", "tr:3"],
                      "sustained_track": [True, False, True]}).to_parquet(d / "valid_track_truth.parquet", index=False)
    write_sums(d)
    return d


def _runner():
    spec = importlib.util.spec_from_file_location("run_kit_v2_mod", ROOT / "scripts" / "run_kit_v2.py")
    m = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(m)
    return m


def test_v1_only_kit_validates_and_blocks_v2_experiments(tmp_path):
    kit = make_kit(tmp_path / "kit", v2=False)
    v = kv.validate_kit_v2(kit)
    assert v["v1"]["ok"] and v["v1"]["users"] == NU
    ex = v["experiments"]
    assert ex["X1_v1_baseline"]["state"] == "RUNNABLE"
    assert ex["X5_candidate_omission"]["state"] == "RUNNABLE_PARTIAL"
    for e in ("X2_coverage_weights", "X3_missing_policy_real", "X4_recent_taste", "X6_candidate_generation",
              "X7_alpha_expansion", "X8_track_truth"):
        assert ex[e]["state"] == "BLOCKED", e


def test_good_v2_kit_all_runnable(tmp_path):
    kit = make_kit(tmp_path / "kit")
    v = kv.validate_kit_v2(kit)
    bad = {k: f["errors"] for k, f in v["files"].items() if not f["ok"]}
    assert not bad
    assert all(s["state"] != "BLOCKED" for s in v["experiments"].values())
    assert v["files"]["candidates_v2"]["info"]["has_tag_vector_false"] == NEXTRA_NOTAG
    assert v["files"]["P_recent"]["info"]["candidate_space"] == "v1"


def test_bad_schema_blocks(tmp_path):
    kit = make_kit(tmp_path / "kit")
    u = pd.read_parquet(kit / "users_v2.parquet").drop(columns=["coverage_listens"])
    u["n_artists_pre"] = u["n_artists_pre"].astype(float)
    u.to_parquet(kit / "users_v2.parquet", index=False)
    write_sums(kit)
    v = kv.validate_kit_v2(kit)
    errs = v["files"]["users_v2"]["errors"]
    assert any("coverage_listens" in e for e in errs) and any("n_artists_pre" in e for e in errs)
    assert v["experiments"]["X2_coverage_weights"]["state"] == "BLOCKED"


def test_row_order_mismatch_is_error(tmp_path):
    kit = make_kit(tmp_path / "kit")
    u = pd.read_parquet(kit / "users_v2.parquet")
    m = u.group == "valid"
    u.loc[m, "user"] = u.loc[m, "user"].to_numpy()[::-1]          # row ↔ user 대응을 뒤섞음
    u.to_parquet(kit / "users_v2.parquet", index=False)
    write_sums(kit)
    v = kv.validate_kit_v2(kit)
    assert any("user" in e for e in v["files"]["users_v2"]["errors"])


def test_column_order_and_tag_contract(tmp_path):
    kit = make_kit(tmp_path / "kit")
    z = dict(np.load(kit / "valid_v2_P1.npz"))
    z["P"][:, NC1] = 0.3                                   # 태그 없는 열에 P 값 → 계약 위반
    np.savez(kit / "valid_v2_P1.npz", **z)
    c = pd.read_parquet(kit / "candidates_v2.parquet")
    c.loc[0, "col"] = 99                                   # col 연속 아님
    c.to_parquet(kit / "candidates_v2.parquet", index=False)
    write_sums(kit)
    v = kv.validate_kit_v2(kit)
    assert any("col" in e for e in v["files"]["candidates_v2"]["errors"])
    assert v["experiments"]["X3_missing_policy_real"]["state"] == "BLOCKED"


def test_tag_missing_P_is_error(tmp_path):
    kit = make_kit(tmp_path / "kit")
    z = dict(np.load(kit / "valid_v2_P1.npz"))
    z["P"][:, NC1] = 0.3
    np.savez(kit / "valid_v2_P1.npz", **z)
    write_sums(kit)
    v = kv.validate_kit_v2(kit)
    assert any("has_tag_vector=False" in e for e in v["files"]["valid_v2"]["errors"])


def test_hash_mismatch_and_unlisted(tmp_path):
    kit = make_kit(tmp_path / "kit")
    pr = pd.read_parquet(kit / "prior_eval_alpha.parquet")
    pr["n_valid"] = pr["n_valid"] + 1
    pr.to_parquet(kit / "prior_eval_alpha.parquet", index=False)          # 해시 갱신 안 함
    v = kv.validate_kit_v2(kit)
    assert any("SHA256 불일치" in e for e in v["files"]["prior_eval_alpha"]["errors"])
    assert v["experiments"]["X7_alpha_expansion"]["state"] == "BLOCKED"
    # 목록에 없는 파일: 기본 거부, allow_unhashed 면 경고
    lines = [ln for ln in (kit / "SHA256SUMS.txt").read_text().splitlines() if "track_truth" not in ln]
    (kit / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    assert not kv.validate_kit_v2(kit)["files"]["track_truth"]["ok"]
    assert kv.validate_kit_v2(kit, allow_unhashed=True)["files"]["track_truth"]["ok"]


def test_v1_hash_mismatch_blocks_everything(tmp_path):
    kit = make_kit(tmp_path / "kit", v2=False)
    with open(kit / "valid.npz", "ab") as f:
        f.write(b"x")
    v = kv.validate_kit_v2(kit)
    assert not v["v1"]["ok"]
    assert v["experiments"]["X1_v1_baseline"]["state"] == "BLOCKED"


def test_r4_contract_violation(tmp_path):
    kit = make_kit(tmp_path / "kit")
    r4 = pd.read_parquet(kit / "valid_omitted_truth.parquet")
    r4.loc[0, ["n_disc_outside", "n_outside_no_tag"]] = [1, 3]           # 사유 합 > 밖 정답 수
    r4.to_parquet(kit / "valid_omitted_truth.parquet", index=False)
    write_sums(kit)
    v = kv.validate_kit_v2(kit)
    assert not v["files"]["omitted_truth"]["ok"]


def test_runner_end_to_end_on_synthetic_v2(tmp_path):
    kit = make_kit(tmp_path / "kit")
    before = sorted(p.name for p in kit.iterdir())
    m = _runner()
    out_root = tmp_path / "out"
    assert m.main(["--kit", str(kit), "--run-id", "t1", "--out-root", str(out_root)]) == 0
    st = json.loads((out_root / "t1" / "status.json").read_text(encoding="utf-8"))
    states = {e: s["state"] for e, s in st["experiments"].items()}
    assert states["X1_v1_baseline"] == "DONE"
    for e in ("X2_coverage_weights", "X3_missing_policy_real", "X4_recent_taste", "X5_candidate_omission",
              "X6_candidate_generation", "X7_alpha_expansion"):
        assert states[e] == "DONE", (e, st["experiments"][e])
    assert states["X8_track_truth"] == "PARTIAL"
    assert st["group"] == "valid"
    x7 = json.loads((out_root / "t1" / "X7_alpha_expansion.json").read_text(encoding="utf-8"))
    assert x7["consistency_at_file_alpha"]["max_abs_diff_vs_kit_S_a"] < 1e-5      # 같은 α 면 키트 S_a 재현
    x2 = json.loads((out_root / "t1" / "X2_coverage_weights.json").read_text(encoding="utf-8"))
    assert x2["cv"]["boot_oof_vs_baseline"]["n_boot"] == 5000 and len(x2["cv"]["folds_chosen"]) == 5
    x5 = json.loads((out_root / "t1" / "X5_candidate_omission.json").read_text(encoding="utf-8"))
    assert x5["v1"]["sustained"]["oracle_recall_pool"] == 1.0 and x5["r4"]["state"] == "DONE"
    assert (out_root / "t1" / "OUTPUT_SHA256SUMS.txt").exists()
    assert sorted(p.name for p in kit.iterdir()) == before                 # 키트 폴더 불변 (__pycache__ 없음)


def test_runner_refuses_test_without_manifest(tmp_path):
    kit = make_kit(tmp_path / "kit", v2=False)
    m = _runner()
    assert m.main(["--kit", str(kit), "--allow-test", "--out-root", str(tmp_path / "o")]) == 2
    assert m.main(["--kit", str(kit), "--selection-manifest", "x.json", "--out-root", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()


def test_test_mode_is_gated_and_one_shot_on_synthetic_kit(tmp_path):
    """합성 키트에서만: manifest + --allow-test 일 때 test 그룹 1회, 같은 manifest 로 두 번째는 거부."""
    kit = make_kit(tmp_path / "kit", v2=False)
    man = tmp_path / "selection.json"
    man.write_text(json.dumps({"selected": {"X4_recent_taste": "P_hl90|blend0.25"}}), encoding="utf-8")
    m = _runner()
    o = tmp_path / "o"
    assert m.main(["--kit", str(kit), "--allow-test", "--selection-manifest", str(man), "--out-root", str(o)]) == 0
    st = json.loads(next(o.glob("*/status.json")).read_text(encoding="utf-8"))
    assert st["group"] == "test" and st["selection_manifest"]["selected"]
    assert set(st["experiments"]) == {"X0_integrity", "X1_v1_baseline", "X4_recent_taste"}
    assert st["experiments"]["X4_recent_taste"]["state"] == "BLOCKED"          # test_P_recent 없음
    assert m.main(["--kit", str(kit), "--allow-test", "--selection-manifest", str(man), "--out-root", str(o),
                   "--run-id", "again"]) == 2
