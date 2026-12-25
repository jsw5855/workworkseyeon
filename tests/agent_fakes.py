"""에이전트 테스트용 가짜 LLM·공용 헬퍼. 실제 API 호출 없음 (합성 fixture 전용, 실제 성능 아님)."""

from __future__ import annotations

import json
from pathlib import Path

from hamo.agent.llm import LLMError, LLMReply
from hamo.agent.orchestrator import Agent
from hamo.agent.settings import load_agent_settings
from hamo.recommend.data import FixtureDataSource

RAINY_JSON = {
    "intent": "recommend", "mood": {"valence": 0.3, "energy": 0.4, "acousticness": 0.6},
    "context": "비 오는 퇴근길", "duration_min": 30, "novelty": None, "exclude_artist_names": [],
    "explicitly_set_fields": ["context", "duration_min"], "requires_clarification": False,
    "clarification_question": None,
}


class FakeLLM:
    """purpose 별 응답 큐. 항목이 Exception 이면 raise, dict 면 JSON 문자열로, str 이면 그대로 반환.

    parse 호출은 json_schema 가 있는 호출, explain 은 없는 호출로 구분한다.
    """

    model = "fake-llm"

    def __init__(self, parse=(), explain=()):
        self.queues = {"parse": list(parse), "explain": list(explain)}
        self.calls: list[dict] = []

    def complete(self, *, system, user, max_tokens, json_schema=None):
        purpose = "parse" if json_schema is not None else "explain"
        self.calls.append({"purpose": purpose, "user": user})
        q = self.queues[purpose]
        if not q:
            raise LLMError("connection", f"no fake response for {purpose}")
        item = q.pop(0)
        if isinstance(item, Exception):
            raise item
        text = json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else item
        return LLMReply(text=text, model=self.model, usage={"input_tokens": 1, "output_tokens": 1})


def make_agent(tmp_path: Path, llm=None, data=None, settings=None) -> Agent:
    return Agent(data or FixtureDataSource(), settings or load_agent_settings(), llm, tmp_path / "trace.jsonl")


def read_trace(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
