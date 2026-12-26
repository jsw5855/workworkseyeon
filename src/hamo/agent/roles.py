"""역할별 하위 에이전트 중 LLM 을 쓰는 두 개.

- RequestAgent: 자연어 → ParsedRequest (구조화 출력, 실패 시 규칙 파서) → 세션 조건과 병합(RequestSpec).
- ExplainerAgent: 근거 필드 → 템플릿 설명 (+ 선택적 LLM 문장 다듬기, 숫자·고지 대조).

각 에이전트는 자기 모델 클라이언트를 가질 수 있고(agents.<role>.model), 호출 상한·기록은 요청 단위로 공유한다.
"""

from __future__ import annotations

import pandas as pd

from hamo.agent.llm import CallBudget, LLMClient, RoleBudget
from hamo.agent.parser import ParseOutcome, parse_request
from hamo.agent.state import MergeResult, SessionState, validate_merge
from hamo.recommend.explain import build_evidence, explain
from hamo.schemas import Explanation


class RequestAgent:
    name = "request"

    def __init__(self, settings: dict, llm: LLMClient | None):
        self.s = settings
        self.llm = llm

    def parse(self, text: str, state: SessionState, budget: CallBudget) -> ParseOutcome:
        return parse_request(text, state.summary_for_llm(), RoleBudget(budget, self.llm, self.name), self.s,
                             max_retry=self.s["parse_retry"])

    def merge(self, parsed, state: SessionState, catalog: pd.DataFrame) -> MergeResult:
        return validate_merge(parsed, state, catalog, self.s["defaults"]["duration_min"], self.s["novelty_default"],
                              genres=self.s.get("genres"))


class ExplainerAgent:
    name = "explainer"

    def __init__(self, settings: dict, llm: LLMClient | None):
        self.s = settings
        self.llm = llm

    def evidence(self, cur, spec, catalog, mu, fallbacks) -> dict:
        ev = build_evidence(cur.result, cur.ranked, spec, catalog, mu, cur.rank_summary, fallbacks,
                            self.s["min_support_display"], self.s["explain"]["max_tracks_listed"])
        ev["purpose_notes"] = list(getattr(cur, "purpose_notes", []) or [])
        return ev

    def explain(self, ev: dict, budget: CallBudget, use_llm: bool) -> tuple[Explanation, dict]:
        return explain(ev, RoleBudget(budget, self.llm, self.name), self.s["llm"]["max_tokens_explain"], use_llm)
