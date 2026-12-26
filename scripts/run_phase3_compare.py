"""3차 정책 비교 (데모 묶음, 실제 서비스 경로) — 기존(legacy) vs 새 정책의 구조 지표.

    $env:PYTHONDONTWRITEBYTECODE=1; $env:OMP_NUM_THREADS=4
    .venv\\Scripts\\python.exe -B scripts/run_phase3_compare.py                    # 전체 비교
    .venv\\Scripts\\python.exe -B scripts/run_phase3_compare.py --only missing_policy purpose
    .venv\\Scripts\\python.exe -B scripts/run_phase3_compare.py --no-trace-memory  # tracemalloc 끄기(빠름)

- 데이터: demo/data (ListenBrainz 실제 부분집합 4만 곡 + 페르소나 3명). 페르소나 이름은 persona_1..3 으로만 쓴다.
- 경로: hamo.audit.service_eval.run_case → search_candidates → score_and_rank → build_playlist → validate_playlist.
- 데모에는 미래 정답이 없다 → 정확도(NDCG 등)는 계산하지 않고 구조 지표만 (후보 수, 결측 노출, S 미관측 비율,
  다양성, 아는 아티스트/곡 비율, novelty, 시간·메모리). '좋아졌다'는 주장의 근거가 아니다.
- 기능이 아직 코드에 없으면(다른 작업 통합 전) 그 행은 run_status=feature_unavailable 로 남긴다.
- 출력: artifacts/pipeline_audit/phase3/results/ (phase3_compare_runs.csv, phase3_compare_summary.csv,
  phase3_compare_paired.csv, phase3_compare.json). git 제외 위치.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hamo.audit.metrics import exposure_gini, peak_memory_mb  # noqa: E402
from hamo.audit.service_eval import PolicyCase, RequestCase, ServiceContext, records_frame, run_case  # noqa: E402

OUT = ROOT / "artifacts" / "pipeline_audit" / "phase3" / "results"
DURATION = 1800
KEY_METRICS = ["pool_size", "pool_P_missing_share", "top50_P_missing_share", "top50_missing_exposure_ratio",
               "playlist_P_missing_share", "playlist_missing_exposure_ratio", "pool_S_unobserved_share",
               "playlist_S_unobserved_share", "playlist_S_substitute_share", "playlist_tracks",
               "playlist_distinct_artists", "playlist_max_artist_share", "top50_distinct_artists",
               "pool_known_artist_share", "pool_known_track_share", "playlist_known_artist_share",
               "playlist_known_track_share", "playlist_new_artist_ratio", "playlist_seed_artist_share",
               "novelty_actual", "w_user", "sec_total", "tracemalloc_peak_mb"]


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def demo_bundle():
    """scripts/run_pipeline_audit._demo_bundle 과 같은 규칙 (데모 경로, 페르소나는 sha256 순)."""
    from hamo.agent.settings import load_agent_settings
    from hamo.recommend.data import ParquetDataSource
    s = copy.deepcopy(load_agent_settings())
    s["data"]["processed_dir"] = "demo/data"
    ds = ParquetDataSource(ROOT, s["data"])
    prof = pd.read_parquet(ROOT / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "profile_version"])
    users = sorted(prof[prof.profile_version == s["data"]["profile_version"]].user_id,
                   key=lambda u: hashlib.sha256(u.encode()).hexdigest())
    return ds, s, users


def build_plan(ctx: ServiceContext, users: list[str], s: dict) -> list[tuple[str, str, object, str, RequestCase, PolicyCase]]:
    """(비교, 변형, user_id, 표시 이름, 요청, 정책) 목록."""
    personas = [(u, f"persona_{i}") for i, u in enumerate(users, 1)]
    everyone = personas + [(None, "no_profile")]
    moods = {"no_mood": {}, **{k: v["mood"] for k, v in s["context_moods"].items()}}
    req = {n: RequestCase(n, mood=m, duration_sec=DURATION) for n, m in moods.items()}
    legacy = PolicyCase("legacy")
    plan = []
    # 1) 프로필 유무 × 무드 유무
    for u, lab in everyone:
        for n in moods:
            plan.append(("profile_x_mood", f"{'profile' if u else 'no_profile'}|{n}", u, lab, req[n], legacy))
    # 2) 목적 (artist_focus 중심 = 페르소나의 가장 많이 들은 아티스트)
    for u, lab in personas:
        seed = ctx.top_known_artist(u)
        for p in ("everyday", "discovery", "replay", "artist_focus"):
            if p == "artist_focus" and seed is None:
                continue
            info = getattr(ctx, "seed_info", {}).get(u, {})
            name = f"no_mood|{p}" + (f"|seed_rank={info.get('seed_rank_in_known')}|seed_tag={info.get('seed_has_tag_vector')}"
                                     if p == "artist_focus" else "")
            rc = RequestCase(name, duration_sec=DURATION, purpose=p, seed_artist_keys=[seed] if p == "artist_focus" else [])
            plan.append(("purpose", p, u, lab, rc, legacy))
    # 3) 결측 후보 정책 ± 플레이리스트 결측 상한
    for u, lab in personas:
        for n in ("no_mood", "rainy"):
            for pol in ("s_only", "interleave", "cap_share"):
                for cap in (None, 0.2):
                    name = f"{pol}|missing_cap={cap}"
                    plan.append(("missing_policy", name, u, lab, req[n],
                                 PolicyCase(name, {"ranking": {"missing_p_policy": pol}, "playlist": {"missing_cap": cap}})))
    # 4) 동점 처리
    for u, lab in everyone:
        for tb in ("track_key", "popularity"):
            plan.append(("tie_break", tb, u, lab, req["no_mood"], PolicyCase(tb, {"ranking": {"tie_break": tb}})))
    # 5) 후보 풀 정책
    for u, lab in everyone:
        for n in ("no_mood", "rainy"):
            for name, ov in (("legacy", {"pool_policy": "legacy", "unobserved_reserve": 0.0}),
                             ("fill", {"pool_policy": "fill", "unobserved_reserve": 0.0}),
                             ("fill+reserve0.1", {"pool_policy": "fill", "unobserved_reserve": 0.1})):
                plan.append(("pool_policy", name, u, lab, req[n], PolicyCase(name, {"candidates": ov})))
    # 6) S 미관측 처리
    for u, lab in everyone:
        for pol in ("mu", "pop_substitute"):
            plan.append(("unobserved_S_policy", pol, u, lab, req["no_mood"],
                         PolicyCase(pol, {"ranking": {"unobserved_S_policy": pol}})))
    # 7) 개인 가중치 모드 (참고)
    for u, lab in personas:
        for mode in ("fixed", "confidence"):
            plan.append(("personal_mode", mode, u, lab, req["no_mood"], PolicyCase(mode, {"personal": {"mode": mode}})))
    return plan


LEGACY_VARIANT = {"purpose": "everyday", "missing_policy": "s_only|missing_cap=None", "tie_break": "track_key",
                  "pool_policy": "legacy", "unobserved_S_policy": "mu", "personal_mode": "fixed"}


def summarize(df: pd.DataFrame, recs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = df[df.run_status == "ok"]
    cols = [c for c in KEY_METRICS if c in ok.columns]
    rows = []
    for (cmp_, var), g in df.groupby(["comparison", "variant"], sort=False):
        okg = g[g.run_status == "ok"]
        lists = [r["_playlist_artists"] for r in recs if r.get("comparison") == cmp_ and r.get("variant") == var
                 and r.get("run_status") == "ok"]
        row = {"comparison": cmp_, "variant": var, "runs": len(g), "ok": len(okg),
               "feature_unavailable": int((g.run_status == "feature_unavailable").sum()),
               "errors": int((g.run_status == "error").sum()),
               "playlist_unmet": int((okg.playlist_status != "ok").sum()) if len(okg) else None,
               "validation_failed": int((~okg.validation_ok.astype(bool)).sum()) if len(okg) else None,
               "exposure_gini_all_playlists": exposure_gini(lists) if lists else None,
               "unavailable_reason": "; ".join(sorted(set(g.get("unavailable", pd.Series(dtype=str)).dropna())))[:300]}
        for c in cols:
            v = pd.to_numeric(okg[c], errors="coerce")
            row[c] = float(v.mean()) if v.notna().any() else None
        rows.append(row)
    summ = pd.DataFrame(rows)
    # 같은 (사용자, 요청) 에서 legacy 변형 대비 차이 (구조 지표만, 정답 없음)
    prs = []
    for cmp_, base in LEGACY_VARIANT.items():
        g = ok[ok.comparison == cmp_]
        if g.empty:
            continue
        key = ["user", "request"] if cmp_ != "purpose" else ["user"]
        b = g[g.variant == base].set_index(key)
        for var, gv in g[g.variant != base].groupby("variant"):
            gv = gv.set_index(key)
            idx = b.index.intersection(gv.index)
            if not len(idx):
                continue
            r = {"comparison": cmp_, "variant": var, "baseline": base, "pairs": len(idx)}
            for c in cols:
                a_, b_ = pd.to_numeric(gv.loc[idx, c], errors="coerce"), pd.to_numeric(b.loc[idx, c], errors="coerce")
                d = (a_ - b_).dropna()
                r[f"diff_{c}"] = float(d.mean()) if len(d) else None
            r["same_playlist_share"] = float(np.mean([gv.loc[i, "_pl"] == b.loc[i, "_pl"] for i in idx]))
            prs.append(r)
    return summ, pd.DataFrame(prs)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="비교 이름 (profile_x_mood purpose missing_policy tie_break "
                                                            "pool_policy unobserved_S_policy personal_mode)")
    ap.add_argument("--no-trace-memory", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ds, s, users = demo_bundle()
    ctx = ServiceContext(ds, s)
    load_sec = time.perf_counter() - t0
    plan = build_plan(ctx, users, s)
    if a.only:
        plan = [p for p in plan if p[0] in a.only]
    print(f"[{now()}] 데모 로드 {load_sec:.1f}s, 실행 {len(plan)}개")
    recs = []
    for i, (cmp_, var, u, lab, rc, pol) in enumerate(plan, 1):
        r = run_case(ctx, u, lab, rc, pol, trace_memory=not a.no_trace_memory, trace_id=f"p3-{i}")
        r = {"comparison": cmp_, "variant": var, **r}
        r["_pl"] = tuple(r.get("_playlist_tracks", ()))
        recs.append(r)
        if r["run_status"] != "ok" or i % 20 == 0:
            print(f"  [{i}/{len(plan)}] {cmp_}/{var}/{lab}/{rc.name}: {r['run_status']} "
                  f"{r.get('unavailable') or r.get('error') or ''}")
    df = records_frame(recs)
    # 동일 플레이리스트 비교용(곡 목록) — records_frame 에서 빠진 내부 열을 다시 붙인다
    df["_pl"] = [tuple(r.get("_pl", ())) for r in recs]
    summ, paired = summarize(df, recs)
    df.drop(columns=["_pl"]).to_csv(out / "phase3_compare_runs.csv", index=False, encoding="utf-8")
    summ.to_csv(out / "phase3_compare_summary.csv", index=False, encoding="utf-8")
    paired.to_csv(out / "phase3_compare_paired.csv", index=False, encoding="utf-8")
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    status = {
        "created": now(), "elapsed_sec": time.perf_counter() - t0, "load_sec": load_sec,
        "git_head": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
        "python": sys.version.split()[0], "platform": platform.platform(), "process_peak_mb": peak_memory_mb(),
        "config_version": s["config_version"], "data_version": str(ds.data_version),
        "demo_manifest_sha256": hashlib.sha256((ROOT / "demo/data/manifest.json").read_bytes()).hexdigest(),
        "personas": len(users), "runs": len(df), "run_status_counts": df.run_status.value_counts().to_dict(),
        "feature_checks": {".".join(k): {"available": v[0], "check": v[1]} for k, v in ctx.checks.items()},
        "truth": "none — 데모 묶음에는 미래 정답이 없어 구조 지표만 (정확도 주장 금지)",
        "legacy_variants": LEGACY_VARIANT,
        "summary": summ.replace({np.nan: None}).to_dict("records"),
        "paired_vs_legacy": paired.replace({np.nan: None}).to_dict("records"),
        "outputs": ["phase3_compare_runs.csv", "phase3_compare_summary.csv", "phase3_compare_paired.csv"],
    }
    tmp = out / "phase3_compare.json.tmp"
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out / "phase3_compare.json")
    print(f"[{now()}] 끝 {status['elapsed_sec']:.1f}s, 상태 {status['run_status_counts']} → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
