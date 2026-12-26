"""4차 E4 — 추천 보존 검사: 피드백·기억·멀티턴 없는 단발 요청에서 전체 오케스트레이터(규칙 해석, LLM 없음) 결과가
기준선(5fa4eb4 의 서비스 smoke)과 같은지 비교한다. 데모 묶음에는 미래 정답이 없어 정확도가 아니라 '동작 보존'만 본다 (REAL_DEMO).

    $env:PYTHONDONTWRITEBYTECODE=1
    .venv\\Scripts\\python.exe -B scripts\\run_agent_e2e_eval.py                       # 현재 작업 트리 (label=current)
    .venv\\Scripts\\python.exe -B scripts\\run_agent_e2e_eval.py --label post_integration
    # 기준 커밋 코드로 곡 목록 기준선 만들기 (곡 목록은 baseline CSV 에 없으므로 한 번 만들어 둔다)
    git archive 5fa4eb4 src configs | tar -x -C <임시폴더>
    .venv\\Scripts\\python.exe -B scripts\\run_agent_e2e_eval.py --code-root <임시폴더> --label base_5fa4eb4

요청 묶음은 scripts/run_service_smoke.py 와 같다 (페르소나 3 + 새 사용자, mood / no_mood / discovery / replay / 장르 5종 /
artist_focus / taste_chip). 세션마다 새 SessionState, 저장 설정 없음, 한 요청씩.

비교
1) 기준선 CSV(artifacts/agent_e2e/baseline/service_smoke_default_base.csv) 와 결정적 열(status, purpose, 곡 수, 길이, 후보 수 등)
2) 곡 목록: --tracks-ref 의 tracks CSV (기본: 같은 출력 폴더의 e2e_tracks_base_5fa4eb4.csv 가 있으면) 와 곡 순서까지 비교
3) 지연(초) 중앙값·최대, 최대 메모리 차이 (기준선 JSON)
출력: artifacts/agent_e2e/recommendation/ — e2e_eval_<label>.csv / e2e_tracks_<label>.csv / e2e_compare_<label>.csv /
e2e_eval_<label>.json, EVAL_STATUS.json 의 runs[<label>] 갱신 (다른 label 항목은 그대로 둔다).
같은 label 로 다시 돌리면 그 label 파일만 새로 쓴다.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUT = ROOT / "artifacts" / "agent_e2e" / "recommendation"
BASELINE_CSV = ROOT / "artifacts" / "agent_e2e" / "baseline" / "service_smoke_default_base.csv"
BASELINE_JSON = ROOT / "artifacts" / "agent_e2e" / "baseline" / "service_smoke_default_base.json"
# 기준선과 그대로 같아야 하는 열 (sec·user_message 제외). notes_in_explanation 은 설명 문구라 별도 표시만
EXACT_COLS = ["status", "purpose", "genre_tags_n", "n_tracks", "duration_min", "pool", "pool_tag_missing",
              "pool_S_unobserved", "pool_P_missing_share", "top50_P_missing_share", "playlist_P_missing_share",
              "playlist_known_track_share", "distinct_artists", "seed_share", "genre_purity", "validation_ok",
              "explanation_lists_only_playlist"]
SOFT_COLS = ["notes_in_explanation", "user_message"]
SRC_FILES = ["schemas.py", "config.py", "trace.py", "agent/orchestrator.py", "agent/curator.py", "agent/parser.py",
             "agent/state.py", "agent/settings.py", "agent/taste.py", "agent/router.py", "agent/memory.py",
             "agent/concierge.py", "agent/llm.py", "agent/briefing.py", "recommend/candidates.py", "recommend/ranker.py",
             "recommend/playlist.py", "recommend/explain.py", "recommend/data.py", "recommend/missing.py",
             "recommend/confidence.py", "recommend/validate.py"]


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_mb() -> float | None:
    """프로세스 최대 작업 집합(MB). Windows 외에는 resource 로 대신한다."""
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t)] + [(f"x{i}", ctypes.c_size_t) for i in range(6)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p
        f = k.K32GetProcessMemoryInfo; f.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        f(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2**20, 1)
    except Exception:
        try:
            import resource
            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        except Exception:
            return None


def git(code_root: Path, *a) -> str:
    try:
        return subprocess.run(["git", *a], cwd=code_root, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def provenance(code_root: Path, data_root: Path, s: dict) -> dict:
    src = code_root / "src" / "hamo"
    data_dir = data_root / s["data"]["processed_dir"]
    inside_repo = (code_root / ".git").exists()
    return {
        "code_root": code_root.as_posix(), "data_root": data_root.as_posix(),
        "git_head": git(code_root, "rev-parse", "HEAD") if inside_repo else None,
        "git_branch": git(code_root, "branch", "--show-current") if inside_repo else None,
        "git_dirty_files": git(code_root, "status", "--porcelain", "--", "src", "configs", "app").splitlines() if inside_repo else None,
        "configs_sha256": {p.name: sha256(p) for p in sorted((code_root / "configs").glob("*.yaml"))},
        "src_sha256": {f: sha256(src / f) for f in SRC_FILES if (src / f).exists()},
        "data_files_sha256": {p.relative_to(data_dir).as_posix(): sha256(p) for p in sorted(data_dir.rglob("*"))
                              if p.is_file()},
        "python": sys.version.split()[0], "platform": platform.platform(),
    }


def build_requests(ds, taste, users, names) -> list[tuple[str, str, str, str]]:
    """(사용자 id, 표시 이름, 요청 이름, 문장). run_service_smoke.py 와 같은 문장·순서."""
    out = []
    for pi, u in enumerate(users + ["__new_user__"], 1):
        uname = f"persona{pi}" if u != "__new_user__" else "new_user"
        reqs = {"mood": "비 오는 퇴근길 30분", "no_mood": "30분 추천해줘", "discovery": "새로운 음악 30분",
                "replay": "자주 듣던 노래 30분", "genre_ko": "재즈 음악 추천해줘", "genre_en_focus": "jazz 위주로 30분",
                "genre_kpop": "케이팝 30분", "genre_unavailable": "트로트 30분", "discovery_genre": "새로운 재즈 30분"}
        if u != "__new_user__":
            top = ds.listening_summary(u, 30)
            seed = next((names[a] for a in top.artist_key if a in names.index), None)
            if seed:
                reqs["artist_focus"] = f"{seed} 위주로 30분"
            card = taste.card(u) if taste else None
            if card and card.top_tags:
                reqs["taste_chip"] = f"{card.top_tags[0][0]} 위주로 30분"
        out += [(u, uname, k, v) for k, v in reqs.items()]
    return out


def run(code_root: Path, data_root: Path, out: Path, label: str) -> tuple[list[dict], list[dict], dict]:
    sys.path.insert(0, str(code_root / "src"))
    import pandas as pd  # noqa: F401
    from hamo.agent.orchestrator import Agent
    from hamo.agent.settings import load_agent_settings
    from hamo.agent.taste import TasteAgent
    from hamo.recommend.data import ParquetDataSource
    import hamo
    loaded_from = Path(hamo.__file__).resolve().parents[2]
    if loaded_from != code_root.resolve():
        raise RuntimeError(f"hamo 가 다른 위치에서 불러와짐: {loaded_from} (기대 {code_root})")

    t_load = time.perf_counter()
    s = copy.deepcopy(load_agent_settings())
    s["data"]["processed_dir"] = "demo/data"
    ds = ParquetDataSource(data_root, s["data"])
    prof = pd.read_parquet(data_root / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "profile_version"])
    users = sorted(prof[prof.profile_version == s["data"]["profile_version"]].user_id,
                   key=lambda u: hashlib.sha256(u.encode()).hexdigest())
    cat = ds.catalog()
    names = cat.drop_duplicates("artist_key").set_index("artist_key").artist_name
    tag_of = cat.set_index("track_key").tags
    taste = TasteAgent(ds, s)
    load_sec = time.perf_counter() - t_load

    trace = out / f"_trace_{label}.jsonl"
    if trace.exists():
        trace.unlink()
    agent = Agent(ds, s, None, trace)
    rows, trows = [], []
    t_all = time.perf_counter()
    for u, uname, rname, text in build_requests(ds, taste, users, names):
        st = agent.new_session(u)
        t = time.perf_counter()
        r = agent.handle(text, st)
        sec = time.perf_counter() - t
        logs = [json.loads(x) for x in trace.read_text(encoding="utf-8").splitlines()] if trace.exists() else []
        logs = [x for x in logs if x.get("request_id") == r.request_id]
        cand = next((x for x in logs if x.get("stage") == "candidates"), {})
        rank = next((x for x in logs if x.get("stage") == "rank"), {})
        tracks = r.tracks or []
        pers_ok = rank.get("personal_status") == "ok"
        seeds = set(r.spec.seed_artist_keys) if r.spec else set()
        gtags = set(r.spec.genre_tags) if r.spec else set()
        expl = r.explanation.text if r.explanation else ""
        exp_tracks_ok = all(any(t_.title in line for t_ in tracks) for line in expl.splitlines()
                            if line[:3].strip().rstrip(".").isdigit())
        me = (rank.get("missing_exposure") or {}).get("after") or {}
        attrs = ((cand.get("diagnostics") or {}).get("attributes") or {}).get("output") or {}

        def gp():
            if not (gtags and tracks):
                return None
            hit = 0
            for t_ in tracks:
                tg = tag_of[t_.track_key] if t_.track_key in tag_of.index else None
                hit += bool({str(x).lower() for x in (tg if tg is not None else [])} & gtags)
            return round(hit / len(tracks), 3)
        rows.append({
            "mode": "default", "user": uname, "request": rname, "text": text, "status": r.status,
            "purpose": r.spec.purpose if r.spec else None, "genre_tags_n": len(gtags),
            "n_tracks": len(tracks),
            "duration_min": round(r.playlist.duration_actual_sec / 60, 1) if r.playlist and tracks else None,
            "pool": cand.get("n"), "pool_tag_missing": attrs.get("tag_missing"), "pool_S_unobserved": attrs.get("s_unobserved"),
            "pool_P_missing_share": me.get("pool_share"), "top50_P_missing_share": me.get("top50_share"),
            "playlist_P_missing_share": round(sum(t_.P_norm is None for t_ in tracks) / len(tracks), 3) if tracks and pers_ok else None,
            "playlist_known_track_share": round(sum(t_.is_new_track is False for t_ in tracks) / len(tracks), 3) if tracks else None,
            "distinct_artists": len({t_.artist_key for t_ in tracks}),
            "seed_share": round(sum(t_.artist_key in seeds for t_ in tracks) / len(tracks), 3) if seeds and tracks else None,
            "genre_purity": gp(),
            "user_message": (r.errors[-1] if r.errors else "")[:60],
            "validation_ok": r.validation.ok if r.validation else None, "explanation_lists_only_playlist": exp_tracks_ok,
            "notes_in_explanation": sum(n in expl for n in ("요청하신 장르", "이미 들어 본 아티스트", "예전에 들어 본 곡", "중심으로",
                                                            "따로 맞추지 않았어요", "장르 곡이")),
            "sec": round(sec, 3)})
        trows.append({"user": uname, "request": rname, "status": r.status,
                      "track_keys": "|".join(t_.track_key for t_ in tracks),
                      "R": "|".join(f"{t_.R:.6f}" for t_ in tracks),
                      "explanation_sha256": hashlib.sha256(expl.encode("utf-8")).hexdigest()[:16]})
    total = time.perf_counter() - t_all
    try:
        trace.unlink()      # 추적 로그는 비교에 쓰고 지운다 (사용자 키 포함)
    except OSError:
        pass
    meta = {"load_sec": round(load_sec, 2), "total_sec": round(total, 2), "peak_memory_mb": peak_mb(),
            "data_version": ds.data_version, "config_version": s["config_version"],
            "profile_version": s["data"]["profile_version"], "n_personas": len(users),
            "n_catalog_tracks": int(len(cat)), "n_catalog_artists": int(cat.artist_key.nunique()),
            "provenance": provenance(code_root, data_root, s)}
    return rows, trows, meta


def _eq(a, b) -> bool:
    import pandas as pd
    if (a is None or (isinstance(a, float) and pd.isna(a))) and (b is None or (isinstance(b, float) and pd.isna(b))):
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return str(a) == str(b)
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a) == str(b)


def compare(df, base, tref) -> tuple[list[dict], dict]:
    import pandas as pd
    key = ["user", "request"]
    m = df.merge(base, on=key, how="outer", suffixes=("", "_base"), indicator=True)
    cmp_rows = []
    for d in m.to_dict("records"):
        row = {"user": d["user"], "request": d["request"], "present": d["_merge"]}
        diffs, soft = [], []
        if d["_merge"] == "both":
            diffs = [c for c in EXACT_COLS if c in base.columns and not _eq(d.get(c), d.get(f"{c}_base"))]
            soft = [c for c in SOFT_COLS if c in base.columns and not _eq(d.get(c), d.get(f"{c}_base"))]
        row.update({"diff_cols": ";".join(f"{c}:{d.get(c + '_base')}->{d.get(c)}" for c in diffs),
                    "soft_diff_cols": ";".join(f"{c}:{d.get(c + '_base')}->{d.get(c)}" for c in soft),
                    "sec": d.get("sec"), "sec_base": d.get("sec_base")})
        cmp_rows.append(row)
    c = pd.DataFrame(cmp_rows)
    summ = {"baseline_rows": int(len(base)), "rows": int(len(df)),
            "missing_in_current": int((c.present == "right_only").sum()), "new_in_current": int((c.present == "left_only").sum()),
            "exact_col_diff_rows": int((c.diff_cols != "").sum()), "soft_diff_rows": int((c.soft_diff_cols != "").sum())}
    if tref is not None:
        cur = {(a, b): k for a, b, k in zip(df.user, df.request, df["_track_keys"])}
        same = []
        for r in tref.itertuples(index=False):
            k = (r.user, r.request)
            ref = r.track_keys if isinstance(r.track_keys, str) else ""
            now_ = cur.get(k)
            same.append({"user": r.user, "request": r.request,
                         "tracks_identical": None if now_ is None else ref == now_,
                         "same_set": None if now_ is None else set(ref.split("|")) == set(now_.split("|"))})
        sd = pd.DataFrame(same)
        c = c.merge(sd, on=key, how="left")
        summ["tracks_ref_rows"] = int(len(tref))
        summ["tracks_identical_rows"] = int((sd.tracks_identical == True).sum())  # noqa: E712
        summ["tracks_same_set_diff_order_rows"] = int(((sd.tracks_identical == False) & (sd.same_set == True)).sum())  # noqa: E712
        summ["tracks_changed_rows"] = int((sd.same_set == False).sum())  # noqa: E712
    return c.to_dict("records"), summ


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="current")
    ap.add_argument("--code-root", default=str(ROOT), help="src/·configs/ 를 읽을 폴더 (기준 커밋 비교용 추출본 등)")
    ap.add_argument("--data-root", default=str(ROOT), help="demo/data 가 있는 폴더")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--baseline-csv", default=str(BASELINE_CSV))
    ap.add_argument("--baseline-json", default=str(BASELINE_JSON))
    ap.add_argument("--tracks-ref", default=None, help="곡 목록 기준 tracks CSV (기본: <out>/e2e_tracks_base_5fa4eb4.csv)")
    a = ap.parse_args(argv)
    import pandas as pd
    code_root, data_root, out = Path(a.code_root).resolve(), Path(a.data_root).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    started = now()
    rows, trows, meta = run(code_root, data_root, out, a.label)
    df = pd.DataFrame(rows)
    tdf = pd.DataFrame(trows)
    df.to_csv(out / f"e2e_eval_{a.label}.csv", index=False, encoding="utf-8")
    tdf.to_csv(out / f"e2e_tracks_{a.label}.csv", index=False, encoding="utf-8")

    base = pd.read_csv(a.baseline_csv)
    df_cmp = pd.read_csv(out / f"e2e_eval_{a.label}.csv")      # 기준선과 같은 CSV 왕복 후 비교 (반올림·자료형 맞춤)
    df_cmp["_track_keys"] = tdf.track_keys.fillna("").values
    tref_path = Path(a.tracks_ref) if a.tracks_ref else out / "e2e_tracks_base_5fa4eb4.csv"
    tref = None
    if tref_path.exists() and tref_path.resolve() != (out / f"e2e_tracks_{a.label}.csv").resolve():
        tref = pd.read_csv(tref_path, dtype={"track_keys": str})
    cmp_rows, csum = compare(df_cmp, base, tref)
    pd.DataFrame(cmp_rows).to_csv(out / f"e2e_compare_{a.label}.csv", index=False, encoding="utf-8")
    bj = json.loads(Path(a.baseline_json).read_text(encoding="utf-8")) if Path(a.baseline_json).exists() else {}
    lat = {"sec_median": float(df.sec.median()), "sec_p90": float(df.sec.quantile(.9)), "sec_max": float(df.sec.max()),
           "baseline_sec_median": bj.get("sec_median"), "baseline_sec_max": bj.get("sec_max"),
           "peak_memory_mb": meta["peak_memory_mb"], "baseline_peak_memory_mb": bj.get("peak_memory_mb")}
    if bj.get("sec_median"):
        lat["sec_median_delta"] = round(lat["sec_median"] - bj["sec_median"], 3)
    if bj.get("peak_memory_mb") and meta["peak_memory_mb"]:
        lat["peak_memory_delta_mb"] = round(meta["peak_memory_mb"] - bj["peak_memory_mb"], 1)
    summary = {"label": a.label, "verification": "REAL_DEMO", "started": started, "finished": now(),
               "llm": "off (rule parser, Agent(llm=None))", "seed": "결정적 경로 (난수 없음). 페르소나 순서 = sha256(user_id) 정렬",
               "runs": int(len(df)), "status": df.status.value_counts().to_dict(),
               "validation_fail_with_tracks": int(((df.validation_ok == False) & (df.n_tracks > 0)).sum()),  # noqa: E712
               "explanation_consistent": bool(df.explanation_lists_only_playlist.all()),
               "compare_vs_baseline_csv": {"baseline": Path(a.baseline_csv).as_posix(), **csum},
               "tracks_ref": tref_path.as_posix() if tref is not None else None,
               "latency_memory": lat, **{k: v for k, v in meta.items() if k != "provenance"}}
    (out / f"e2e_eval_{a.label}.json").write_text(json.dumps({**summary, "provenance": meta["provenance"]},
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
    sp = out / "EVAL_STATUS.json"
    status = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    status.setdefault("runs", {})[a.label] = {**summary, "provenance": meta["provenance"]}
    status["updated"] = now()
    sp.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
