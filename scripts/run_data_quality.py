"""3차 감사 데이터 품질 러너: E1(매핑·태그 커버리지), E2(기준 시점·미래 정보), E3(α 구조).

    .venv/Scripts/python.exe -B scripts/run_data_quality.py [--kit DIR] [--out DIR]

- E1: 데모 카탈로그(demo/data, 청취자 상위 4만 곡 = 인기 편향 표본)의 매칭 상태별 태그 커버리지.
      우세 MBID 임계값 민감도는 events 가 없어 BLOCKED (함수는 합성 데이터로 events.py 와 동일함을 테스트).
- E2: W4 키트 manifest 와 데모 묶음의 기준 시점 수집, 미래 정보 위험 탐지 (research 경고 + strict 오류 확인).
      과거 시점 태그가 없으므로 태그 시점 불일치는 **탐지만** 하고 해결하지 않는다.
- E3: 데모 prior(전체 기간 full_all_labeled, 2025 이후 정보 포함 → 평가 사용 금지)로 α 격자 구조 지표만.
      평가판 prior(n_eff·k_eff)가 없어 W2 확률 평가·W4 랭킹 입력은 BLOCKED. 키트 test 그룹은 보지 않는다.
결과: artifacts/pipeline_audit/phase3/data_quality/ (git 제외)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hamo.catalog import mapping_audit  # noqa: E402
from hamo.config import load_config  # noqa: E402
from hamo.data import timeline  # noqa: E402
from hamo.models import prior as prior_mod  # noqa: E402

DEMO = ROOT / "demo" / "data"
# 키트 위치: --kit > 환경변수 HAMO_W4_KIT > 홈 Desktop 의 공유 폴더 이름 (run_pipeline_audit.py 와 같은 규칙)
KIT_DEFAULT = Path(os.environ.get("HAMO_W4_KIT", Path.home() / "Desktop" / "drive-download-20261225T170706Z-1-001"))
OUT_DEFAULT = ROOT / "artifacts" / "pipeline_audit" / "phase3" / "data_quality"
DEMO_LABEL = "REAL_DEMO (demo/data, 전체 기간 full_all_labeled prior — 평가용 아님)"


def _w(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def e1(out: Path) -> dict:
    cat_p = DEMO / "listenbrainz" / "catalog.parquet"
    vec_p = DEMO / "w3" / "artist_tag_vectors.parquet"
    cat = pd.read_parquet(cat_p, columns=["track_key", "artist_key", "match_status", "tags", "n_listens"])
    vec = set(pd.read_parquet(vec_p, columns=["artist_key"])["artist_key"])
    rep = mapping_audit.coverage_breakdown(cat, vec)
    rep["data"] = {"label": "REAL_DEMO", "catalog": str(cat_p.relative_to(ROOT)), "sha256_16": sha(cat_p),
                   "note": "청취자 수 상위 4만 곡 표본 → 전체 LB 대비 커버리지 과대 (E11). listens = 곡 n_listens 합"}
    _w(out / "e1_mapping_coverage.json", rep)
    rows = [{"match_status": k, **{x: v for x, v in r.items() if not isinstance(v, dict)}}
            for k, r in rep["by_match_status"].items()]
    pd.DataFrame(rows).to_csv(out / "e1_mapping_coverage_by_status.csv", index=False, encoding="utf-8")
    return {"E1_coverage_breakdown": {"status": "DONE", "data": "REAL_DEMO",
                                      "integrity_ok": rep["integrity"]["ok"]},
            "E1_dominant_mbid_threshold": {"status": "BLOCKED",
                                           "reason": "events(또는 이름×MBID 청취 수 집계) 없음. 함수는 합성 데이터로 "
                                                     "events.py 0.9 규칙과 동일함을 테스트(tests/test_mapping_audit.py)",
                                           "data_needed": "events.parquet 또는 (artist_name_norm, artist_mbid, n) 집계 / "
                                                          "artist_mapping.parquet (DATA_REQUEST R6)"}}


def e2(out: Path, kit: Path) -> dict:
    cfg = load_config()
    res: dict = {"historical_tags": timeline.HISTORICAL_TAGS_NOTE}
    items: dict = {}
    man_p = kit / "manifest.json"
    if man_p.exists():
        tl = timeline.from_kit_manifest(json.loads(man_p.read_text(encoding="utf-8")), str(man_p), cfg)
        tl.observation_windows = (3, 7, 14)
        res["kit"] = {"timeline": tl.to_dict(), "research": timeline.check(tl, "research")}
        try:
            timeline.check(tl, "strict")
            res["kit"]["strict"] = {"raised": False}
        except timeline.FutureInformationError as e:
            res["kit"]["strict"] = {"raised": True, "error": str(e), "codes": [f.code for f in e.findings]}
        items["E2_kit"] = {"status": "DONE", "data": "REAL_KIT manifest",
                           "codes": [f["code"] for f in res["kit"]["research"]],
                           "strict_raised": res["kit"]["strict"]["raised"],
                           "note": "태그 시점 불일치는 탐지만, 해결 안 됨 (과거 덤프 없음)"}
    else:
        items["E2_kit"] = {"status": "BLOCKED", "reason": f"키트 manifest 없음: {man_p}"}
    cut = cfg["split"]["cutoff"]["listenbrainz"]
    tl_d = timeline.from_demo_bundle(DEMO, eval_cutoff=cut)
    res["demo"] = {"timeline": tl_d.to_dict(), "research": timeline.check(tl_d, "research"),
                   "note": f"데모는 서비스 시연용. eval_cutoff={cut} 는 '평가에 쓴다면' 비교 기준"}
    try:
        timeline.check(tl_d, "strict")
        res["demo"]["strict"] = {"raised": False}
    except timeline.FutureInformationError as e:
        res["demo"]["strict"] = {"raised": True, "codes": [f.code for f in e.findings]}
    tl_c = timeline.from_config(cfg, "listenbrainz")
    tl_c.observation_windows = (3, 7, 14)
    res["config_listenbrainz"] = {"timeline": tl_c.to_dict(), "research": timeline.check(tl_c, "research")}
    items["E2_demo"] = {"status": "DONE", "data": "REAL_DEMO", "codes": [f["code"] for f in res["demo"]["research"]]}
    items["E2_label_windows"] = {"status": "DONE",
                                 "codes": [f["code"] for f in res["config_listenbrainz"]["research"]
                                           if f["code"].startswith("LABEL")] or ["no_overlap"]}
    _w(out / "e2_timeline.json", res)
    return items


def e3(out: Path, kit: Path) -> dict:
    pr_p = DEMO / "listenbrainz" / "artist_prior.parquet"
    pr = pd.read_parquet(pr_p)
    items: dict = {}
    res: dict = {"label": DEMO_LABEL, "sha256_16": sha(pr_p),
                 "contract_eval": prior_mod.validate_prior_contract(pr, purpose="eval"),
                 "contract_demo": prior_mod.validate_prior_contract(pr, purpose="demo")}
    if res["contract_demo"]["ok"]:
        res["structural"] = prior_mod.structural_stability(pr, prior_mod.ALPHA_GRID_AUDIT, ref_alpha=100)
        tab = prior_mod.s_tables(pr)
        tab.to_csv(out / "e3_demo_prior_S_tables.csv", index=False, encoding="utf-8")
        pd.DataFrame(res["structural"]["by_alpha"]).to_csv(out / "e3_demo_prior_structural.csv", index=False,
                                                           encoding="utf-8")
        items["E3_structural_demo"] = {"status": "DONE", "data": DEMO_LABEL,
                                       "eval_contract_rejected": not res["contract_eval"]["ok"],
                                       "file_recompute_max_abs_diff": res["structural"].get("file_recompute_max_abs_diff")}
    else:
        items["E3_structural_demo"] = {"status": "BLOCKED", "reason": res["contract_demo"]["errors"]}
    # 키트 후보: S_a 만 있고 n_eff·k_eff 없음 → 다른 α 재계산 불가 (계약 검사로 확인만, test 그룹 미사용)
    cand_p = kit / "candidates.parquet"
    if cand_p.exists():
        c = pd.read_parquet(cand_p)
        res["kit_candidates_columns"] = list(c.columns)
        res["kit_candidates_as_prior_contract"] = prior_mod.validate_prior_contract(
            c.assign(version="eval_train_users_cap0.99"), purpose="eval")
    items["E3_w2_probability_eval"] = {"status": "BLOCKED",
                                       "reason": "평가판 prior(n_eff·k_eff)·W2 valid 라벨 없음",
                                       "data_needed": "prior_eval_alpha.parquet (artist_key, n_valid, k_sustained, n_eff, "
                                                      "k_eff, global_mu, alpha, version=eval_train_users_cap0.99, as_of) + "
                                                      "W2 valid 쌍 (artist_key, y) (DATA_REQUEST R3)"}
    items["E3_w4_ranking_input"] = {"status": "BLOCKED",
                                    "reason": "키트 candidates 에 S_a 만 있고 n_eff·k_eff 없음 → α 별 S 벡터 생성 불가. "
                                              "데모 prior 는 전체 기간이라 키트 평가에 사용 금지",
                                    "data_needed": "위 prior_eval_alpha.parquet (키트 candidates artist_key 로 정렬)"}
    _w(out / "e3_prior_alpha.json", res)
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path, default=KIT_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    items: dict = {}
    for name, fn in (("E1", lambda: e1(a.out)), ("E2", lambda: e2(a.out, a.kit)), ("E3", lambda: e3(a.out, a.kit))):
        try:
            items.update(fn())
        except Exception as ex:  # 한 항목 실패가 다른 항목을 막지 않게, 실패는 그대로 기록
            items[name] = {"status": "FAILED", "error": f"{type(ex).__name__}: {ex}"}
    sts = {v["status"] for v in items.values()}
    overall = "FAILED" if "FAILED" in sts else "DONE" if sts == {"DONE"} else "PARTIAL"
    status = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "overall": overall, "items": items,
              "elapsed_sec": round(time.time() - t, 1), "kit_test_group_used": False}
    _w(a.out / "status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=1, default=str))
    return 1 if overall == "FAILED" else 0


if __name__ == "__main__":
    sys.exit(main())
