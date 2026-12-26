r"""4.5차 긍정 피드백 전후 비교 (REAL_DEMO 데모 사용자 3명 + SYNTH fixture).

실제 추천 결과(플레이리스트·랭킹)의 변화를 상태별로 비교한다. 지표는 '선호 노출'과 '요청 준수'이며 추천 정확도가 아니다.
출력에는 사용자 id·곡 목록을 넣지 않는다(@sparse/@normal/@rich 별칭, 집계 값만).

    $env:PYTHONDONTWRITEBYTECODE=1
    .venv\Scripts\python.exe -B scripts\run_positive_feedback_check.py [--out <폴더>]

필요: demo/data 묶음(저장소에 포함). 기억·trace 는 임시 폴더에만 쓴다. 약 80초.
출력(기본 artifacts/agent_e2e/positive_feedback/, git 에 올리지 않음): positive_feedback_states.csv / _exposure.csv / _summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hamo.agent.concierge import ConciergeAgent  # noqa: E402
from hamo.agent.settings import load_agent_settings  # noqa: E402
from hamo.recommend.data import FixtureDataSource, ParquetDataSource  # noqa: E402

OUT = ROOT / "artifacts" / "agent_e2e" / "positive_feedback"
REQS = {"everyday": "비 오는 퇴근길 30분", "discovery": "새로운 음악 위주로 30분"}
GENRE = ("재즈", "jazz")


def _tags(cat, k):
    v = cat.loc[k, "tags"] if k in cat.index else None
    return {str(x).lower() for x in v} if v is not None and not isinstance(v, float) else set()


class Probe:
    def __init__(self, data, settings, label):
        self.data, self.s, self.label = data, settings, label
        self.cat = data.catalog().drop_duplicates("track_key").set_index("track_key")

    def agent(self, root: Path):
        return ConciergeAgent(self.data, self.s, None, root / "trace.jsonl", root=root)

    def snap(self, turn, sess, pref_tags=frozenset(), pref_artists=frozenset()):
        ids = list(turn.response.playlist.selected_ids) if turn.response and turn.response.playlist else []
        ranked = sess.state.cache.get("ranked")
        rk = [x for x in ranked.items] if ranked else []
        is_pref = lambda k, a: bool(pref_tags & _tags(self.cat, k)) or a in pref_artists  # noqa: E731
        arts = {k: str(self.cat.loc[k, "artist_key"]) for k in ids if k in self.cat.index}
        pinfo = (turn.response.rank_summary or {}).get("preference", {}) if turn.response else {}
        return {"ids": ids, "rank": [x.track_key for x in rk],
                "raw": {x.track_key: (x.P_raw, x.S_raw) for x in rk}, "R": {x.track_key: x.R for x in rk},
                "pl_pref": (sum(is_pref(k, arts.get(k)) for k in ids) / len(ids)) if ids else None,
                "top10_pref": (sum(is_pref(x.track_key, x.artist_key) for x in rk[:10]) / min(10, len(rk))) if rk else None,
                "jazz_in_pl": sum("jazz" in _tags(self.cat, k) for k in ids),
                "status": turn.response.status if turn.response else turn.kind,
                "applied": bool(pinfo.get("applied")), "share": pinfo.get("share"),
                "skipped": pinfo.get("persistent_skipped"), "top10_pref_curator": pinfo.get("top10_pref_share")}


def _cmp(base, x):
    a, b = set(base["ids"]), set(x["ids"])
    common = set(base["raw"]) & set(x["raw"])
    return {"jaccard_vs_base": round(len(a & b) / len(a | b), 3) if a | b else None,
            "identical_to_base": base["ids"] == x["ids"] and base["rank"] == x["rank"],
            "raw_PS_unchanged": all(base["raw"][k] == x["raw"][k] for k in common),
            "R_unchanged": all(base["R"][k] == x["R"][k] for k in common),
            "same_candidate_set": set(base["rank"]) == set(x["rank"])}


def run_user(pr: Probe, user: str, tmp: Path, req_key: str) -> list[dict]:
    req = REQS[req_key]
    rows = []
    jazz = frozenset({GENRE[1]})

    def row(state, snap, base, **extra):
        r = {"data": pr.label, "user": user, "request": req_key, "state": state,
             **{k: snap[k] for k in ("pl_pref", "top10_pref", "top10_pref_curator", "jazz_in_pl", "status", "applied", "share", "skipped")},
             **(_cmp(base, snap) if base is not None else {}), **extra}
        for k in ("pl_pref", "top10_pref", "top10_pref_curator"):
            r[k] = None if r[k] is None else round(r[k], 3)
        rows.append(r)

    # 0) 저장 전
    c = pr.agent(tmp / "m0")
    s = c.start(user)
    B = pr.snap(c.handle(req, s), s, jazz)
    long_base = pr.snap(c.handle("10분 더 길게", s), s, jazz)
    row("0_before", B, None)
    # 1) 저장 후 (같은 대화) / 2) 새 대화
    c = pr.agent(tmp / "m1")
    s = c.start(user)
    c.handle(req, s)
    c.handle("나는 재즈를 좋아해", s)
    row("1_after_save", pr.snap(c.handle(req, s), s, jazz), B)
    s2 = c.start(user)
    row("2_new_session", pr.snap(c.handle(req, s2), s2, jazz), B)
    # 3) 일시 적용 (이번 대화만) → 새 대화에는 없음
    c = pr.agent(tmp / "m3")
    s = c.start(user)
    c.handle(req, s)
    row("3_temporary", pr.snap(c.handle("이번에는 재즈를 더 많이 넣어줘", s), s, jazz), B,
        saved=bool(c.memory.load(s.memory_id).get("like_genres")))
    rep = pr.snap(c.handle("이번에는 재즈를 더 많이 넣어줘", s), s, jazz)
    row("3b_temporary_repeat", rep, B)
    s2 = c.start(user)
    row("3c_temporary_new_session", pr.snap(c.handle(req, s2), s2, jazz), B)
    # 4) 아티스트 좋아요 + 장르 → 부분 삭제(장르만)
    c = pr.agent(tmp / "m4")
    s = c.start(user)
    c.handle(req, s)
    c.handle("나는 재즈를 좋아해", s)
    c.handle("첫 번째 곡 아티스트 좋아해", s)
    mem = c.memory.load(s.memory_id)
    from hamo.agent.state import resolve_artist_names
    art = frozenset(resolve_artist_names(mem.get("like_artist_names", []), pr.data.catalog())[0])
    row("4a_genre_and_artist", pr.snap(c.handle(req, s), s, jazz, art), B)
    c.handle("재즈 좋아하는 건 잊어줘", s)
    row("4b_partial_delete_genre", pr.snap(c.handle(req, s), s, frozenset(), art), B,
        genre_left=bool(c.memory.load(s.memory_id).get("like_genres")))
    # 5) 전체 삭제 → 원래대로 (같은 대화, 캐시 경로 포함)
    c.handle("기억 모두 지워줘", s)
    row("5_full_delete", pr.snap(c.handle(req, s), s, jazz), B)
    row("5b_full_delete_modify_cache", pr.snap(c.handle("10분 더 길게", s), s, jazz), long_base)
    # 6) 반대 선호
    c = pr.agent(tmp / "m6")
    s = c.start(user)
    c.handle("나는 재즈를 좋아해", s)
    c.handle("앞으로 재즈는 빼줘", s)
    row("6_opposite", pr.snap(c.handle(req, s), s, jazz), B,
        like_left=bool(c.memory.load(s.memory_id).get("like_genres")))
    # 7) 기억 vs 현재 요청 충돌: 록 위주 (기억 없는 경우와 비교)
    c0 = pr.agent(tmp / "m7a")
    s0 = c0.start(user)
    R0 = pr.snap(c0.handle("록 위주로 30분", s0), s0, jazz)
    c = pr.agent(tmp / "m7b")
    s = c.start(user)
    c.handle("나는 재즈를 좋아해", s)
    R1 = pr.snap(c.handle("록 위주로 30분", s), s, jazz)
    rock = lambda ids: (sum("rock" in " ".join(_tags(pr.cat, k)) for k in ids) / len(ids)) if ids else None  # noqa: E731
    row("7_conflict_explicit_rock", R1, R0, rock_share=None if rock(R1["ids"]) is None else round(rock(R1["ids"]), 3),
        rock_share_without_memory=None if rock(R0["ids"]) is None else round(rock(R0["ids"]), 3))
    # 8) 저장 → 삭제 → 저장 → 삭제 → 원래대로
    c = pr.agent(tmp / "m8")
    s = c.start(user)
    c.handle(req, s)
    for _ in range(2):
        c.handle("나는 재즈를 좋아해", s)
        c.handle(req, s)
        c.handle("재즈 좋아하는 건 잊어줘", s)
    row("8_save_delete_twice", pr.snap(c.handle(req, s), s, jazz), B)
    return rows


def main(out: Path = OUT):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s_demo = load_agent_settings()
    s_demo["data"]["processed_dir"] = "demo/data"
    demo = ParquetDataSource(ROOT, s_demo["data"])
    prof = pd.read_parquet(ROOT / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "n_valid_artist_days"])
    users = list(prof.sort_values("n_valid_artist_days").user_id)[:3]
    alias = dict(zip(users, ["@sparse", "@normal", "@rich"]))
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pd_demo = Probe(demo, s_demo, "REAL_DEMO")
        for u in users:
            for rk in REQS:
                for r in run_user(pd_demo, u, tmp / f"{alias[u][1:]}_{rk}", rk):
                    r["user"] = alias[u]
                    rows.append(r)
        fx = Probe(FixtureDataSource(), copy.deepcopy(load_agent_settings()), "SYNTH")
        for rk in REQS:
            rows += run_user(fx, "u_rich", tmp / f"fx_{rk}", rk)
    df = pd.DataFrame(rows)
    df.to_csv(out / "positive_feedback_states.csv", index=False, encoding="utf-8")
    checks = {
        "after_save_changes_ranking": int((df[df.state == "1_after_save"].identical_to_base == False).sum()),  # noqa: E712
        "n_after_save": int((df.state == "1_after_save").sum()),
        "raw_PS_unchanged_all": bool(df.raw_PS_unchanged.dropna().astype(bool).all()),
        "R_unchanged_genre_states": bool(df[df.state.isin(["1_after_save", "2_new_session", "3_temporary", "3b_temporary_repeat"])]
                                         .R_unchanged.astype(bool).all()),
        "R_changed_states": sorted(df[df.R_unchanged == False].state.unique().tolist()),  # noqa: E712
        "temporary_not_saved": bool((df[df.state == "3_temporary"].saved.astype(bool) == False).all()),  # noqa: E712
        "temporary_new_session_identical": bool(df[df.state == "3c_temporary_new_session"].identical_to_base.all()),
        "repeat_equal_share": bool((df[df.state == "3b_temporary_repeat"].share == 0.5).all()),
        "full_delete_identical": bool(df[df.state == "5_full_delete"].identical_to_base.all()),
        "full_delete_cache_identical": bool(df[df.state == "5b_full_delete_modify_cache"].identical_to_base.all()),
        "save_delete_twice_identical": bool(df[df.state == "8_save_delete_twice"].identical_to_base.all()),
        "opposite_jazz_in_playlist_max": int(df[df.state == "6_opposite"].jazz_in_pl.max()),
        "conflict_identical_to_no_memory": bool(df[df.state == "7_conflict_explicit_rock"].identical_to_base.all()),
        "conflict_skipped_explicit": bool((df[df.state == "7_conflict_explicit_rock"].skipped == "explicit_request").all()),
        "partial_delete_genre_removed_artist_kept": bool((df[df.state == "4b_partial_delete_genre"].genre_left.astype(bool) == False).all()  # noqa: E712
                                                          and df[df.state == "4b_partial_delete_genre"].applied.astype(bool).all()),
    }
    exposure = (df.groupby(["data", "request", "state"])[["pl_pref", "top10_pref", "top10_pref_curator", "jaccard_vs_base"]]
                .mean(numeric_only=True).round(3).reset_index())
    exposure.to_csv(out / "positive_feedback_exposure.csv", index=False, encoding="utf-8")
    summary = {"level": "REAL_DEMO(3명) + SYNTH(fixture u_rich)", "metric_note": "선호 노출·요청 준수 (정확도 아님). pl_pref/top10_pref = 'jazz' 태그 또는 좋아한 아티스트 곡 비율(스크립트 계산), top10_pref_curator = 큐레이터가 실제로 쓴 선호 태그(재즈 하위 장르 포함) 기준",
               "shares": {"session": 0.5, "persistent": 0.3, "optimized": False}, "checks": checks,
               "n_rows": len(df), "elapsed_sec": round(time.time() - t0, 1)}
    (out / "positive_feedback_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(exposure.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    main(Path(ap.parse_args().out))
