"""에이전트 백엔드 데모: 요청 한 줄 → PlaylistResult + 설명 + trace JSONL.

    uv run python scripts/demo_agent.py                                  # fixture, LLM 자동(자격증명 없으면 규칙 폴백)
    uv run python scripts/demo_agent.py --no-llm --user u_sparse
    uv run python scripts/demo_agent.py --text "집중 300분" --then "왜 이 곡들이야?"
    uv run python scripts/demo_agent.py --data parquet                   # W3/W4 산출물이 생긴 뒤 (지금은 명확한 오류)

--data fixture 결과는 합성 데이터이며 실제 추천 성능이 아니다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamo.agent.llm import make_default_llm  # noqa: E402
from hamo.agent.orchestrator import Agent  # noqa: E402
from hamo.agent.settings import load_agent_settings  # noqa: E402
from hamo.config import PROJECT_ROOT  # noqa: E402
from hamo.recommend.data import FixtureDataSource, ParquetDataSource  # noqa: E402


def show(r) -> None:
    print(f"\n=== request {r.request_id} | status={r.status} | parse={r.parse_source} | rerun_from={r.rerun_from}")
    if r.fallbacks:
        print("폴백:", ", ".join(r.fallbacks))
    if r.errors:
        print("오류/경고:", *r.errors, sep="\n  ")
    if r.clarification_question:
        print("확인 질문:", r.clarification_question)
    if r.spec:
        m = r.spec.mood
        print(f"조건: context={r.spec.context} mood=(v={m.valence}, e={m.energy}, a={m.acousticness}) "
              f"duration={r.spec.duration_sec // 60}분 novelty={r.spec.novelty} 제외={r.spec.exclude_artist_keys} "
              f"기본값={r.spec.defaulted_fields}")
    if r.playlist:
        p = r.playlist
        print(f"길이 목표 {p.duration_target_sec}s / 실제 {p.duration_actual_sec}s, novelty 목표 {p.novelty_target} / "
              f"실제 {p.novelty_actual} (unknown {p.novelty_unknown})")
        for c in p.constraints:
            print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: target={c.target} actual={c.actual}")
        for i, t in enumerate(r.tracks, 1):
            print(f"  {i:2d}. {t.track_key} {t.title} — {t.artist_name} ({t.duration_sec}s) "
                  f"R={t.R} S*={t.S_norm} P*={t.P_norm} w={t.w} prior={t.prior_status} new={t.is_new_track}")
    if r.explanation:
        print(f"--- 설명 (source={r.explanation.source})\n{r.explanation.text}")
    if r.llm_calls:
        print("LLM 호출:", json.dumps(r.llm_calls, ensure_ascii=False))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="비 오는 퇴근길 30분")
    ap.add_argument("--then", action="append", default=[], help="같은 세션의 후속 요청 (여러 번 가능)")
    ap.add_argument("--user", default="u_rich", help="fixture: u_rich | u_sparse | u_notag")
    ap.add_argument("--data", choices=["fixture", "parquet"], default="fixture")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--trace", default=str(PROJECT_ROOT / "runs" / "agent_trace.jsonl"))
    a = ap.parse_args()

    s = load_agent_settings()
    data = FixtureDataSource() if a.data == "fixture" else ParquetDataSource(PROJECT_ROOT, s["data"])
    llm = None if a.no_llm else make_default_llm(s["llm"], s["timeout_sec"])
    print(f"data={a.data} llm={'off' if llm is None else llm.model} config={s['config_version']}")
    agent = Agent(data, s, llm, a.trace)
    state = agent.new_session(a.user)
    for text in [a.text, *a.then]:
        print(f"\n>>> {text}")
        show(agent.handle(text, state))
    print(f"\ntrace: {a.trace}")


if __name__ == "__main__":
    main()
