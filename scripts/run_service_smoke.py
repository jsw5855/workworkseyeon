"""전체 서비스 경로 smoke: 실제 오케스트레이터(규칙 해석, LLM 없음)로 기본(새) 정책 vs 기존 정책을 데모 묶음에서 비교한다.
데모에는 미래 정답이 없어 구조·일관성 지표만 낸다(정확도 아님).

    .venv\Scripts\python.exe -B scripts\run_service_smoke.py default
    .venv\Scripts\python.exe -B scripts\run_service_smoke.py legacy
정책마다 별도 프로세스로 돌려 메모리를 비교한다. 출력: artifacts/pipeline_audit/phase3/results/ (git 제외)
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402

import run_pipeline_audit as rpa  # noqa: E402
from hamo.agent.orchestrator import Agent  # noqa: E402
from hamo.agent.taste import TasteAgent  # noqa: E402

OUT = ROOT / "artifacts" / "pipeline_audit" / "phase3" / "results"


def peak_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t)] + [(f"x{i}", ctypes.c_size_t) for i in range(6)]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p
    f = k.K32GetProcessMemoryInfo; f.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    f(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20, 1)


def main(mode: str):
    ds, s, users = rpa._demo_bundle()
    if mode == "legacy":
        s["candidates"]["pool_policy"] = "legacy"
        s["ranking"].update(missing_p_policy="s_only", tie_break="track_key")
    cat = ds.catalog()
    names = cat.drop_duplicates("artist_key").set_index("artist_key").artist_name
    tag_of = cat.set_index("track_key").tags
    trace = OUT / f"smoke_f2_trace_{mode}.jsonl"
    if trace.exists():
        trace.unlink()
    agent = Agent(ds, s, None, trace)
    taste = TasteAgent(ds, s) if "TasteAgent" in globals() else None
    rows = []
    t_all = time.perf_counter()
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
                reqs["taste_chip"] = f"{card.top_tags[0][0]} 위주로 30분"     # 취향 카드 제안 버튼과 같은 문장
        for rname, text in reqs.items():
            st = agent.new_session(u)
            t = time.perf_counter()
            r = agent.handle(text, st)
            sec = time.perf_counter() - t
            logs = [json.loads(x) for x in trace.read_text(encoding="utf-8").splitlines()]
            logs = [x for x in logs if x.get("request_id") == r.request_id]
            cand = next((x for x in logs if x["stage"] == "candidates"), {})
            rank = next((x for x in logs if x["stage"] == "rank"), {})
            tracks = r.tracks or []
            pers_ok = rank.get("personal_status") == "ok"
            seeds = set(r.spec.seed_artist_keys) if r.spec else set()
            gtags = set(r.spec.genre_tags) if r.spec else set()
            expl = r.explanation.text if r.explanation else ""
            exp_tracks_ok = all(any(t_.title in line for t_ in tracks) for line in expl.splitlines()
                                if line[:3].strip().rstrip(".").isdigit())
            me = (rank.get("missing_exposure") or {}).get("after") or {}
            attrs = ((cand.get("diagnostics") or {}).get("attributes") or {}).get("output") or {}
            rows.append({
                "mode": mode, "user": uname, "request": rname, "text": text, "status": r.status,
                "purpose": r.spec.purpose if r.spec else None, "genre_tags_n": len(gtags),
                "n_tracks": len(tracks), "duration_min": round(r.playlist.duration_actual_sec / 60, 1) if r.playlist and tracks else None,
                "pool": cand.get("n"), "pool_tag_missing": attrs.get("tag_missing"), "pool_S_unobserved": attrs.get("s_unobserved"),
                "pool_P_missing_share": me.get("pool_share"), "top50_P_missing_share": me.get("top50_share"),
                "playlist_P_missing_share": round(sum(t_.P_norm is None for t_ in tracks) / len(tracks), 3) if tracks and pers_ok else None,
                "playlist_known_track_share": round(sum(t_.is_new_track is False for t_ in tracks) / len(tracks), 3) if tracks else None,
                "distinct_artists": len({t_.artist_key for t_ in tracks}),
                "seed_share": round(sum(t_.artist_key in seeds for t_ in tracks) / len(tracks), 3) if seeds and tracks else None,
                "genre_purity": (round(sum(bool({str(x).lower() for x in (tag_of[t_.track_key] if tag_of[t_.track_key] is not None else [])} & gtags) for t_ in tracks) / len(tracks), 3)
                                 if gtags and tracks else None),
                "user_message": (r.errors[-1] if r.errors else "")[:60],
                "validation_ok": r.validation.ok if r.validation else None, "explanation_lists_only_playlist": exp_tracks_ok,
                "notes_in_explanation": sum(n in expl for n in ("요청하신 장르", "이미 들어 본 아티스트", "예전에 들어 본 곡", "중심으로",
                                                                "따로 맞추지 않았어요", "장르 곡이")),
                "sec": round(sec, 3)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"smoke_f2_{mode}.csv", index=False, encoding="utf-8")
    summ = {"mode": mode, "runs": len(df), "status": df.status.value_counts().to_dict(),
            "validation_fail_with_tracks": int(((df.validation_ok == False) & (df.n_tracks > 0)).sum()),  # noqa: E712
            "explanation_consistent": bool(df.explanation_lists_only_playlist.all()),
            "sec_median": float(df.sec.median()), "sec_p90": float(df.sec.quantile(.9)), "sec_max": float(df.sec.max()),
            "total_sec": round(time.perf_counter() - t_all, 1), "peak_memory_mb": peak_mb()}
    (OUT / f"smoke_f2_{mode}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "default")
