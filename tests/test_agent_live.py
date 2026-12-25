"""실제 Claude 호출 (선택). HAMO_LIVE_LLM=1 이고 자격증명이 있을 때만 실행 — 비용이 든다."""

import os

import pytest

from hamo.agent.llm import CallBudget, make_default_llm
from hamo.agent.parser import parse_request
from hamo.agent.settings import load_agent_settings

pytestmark = pytest.mark.skipif(os.environ.get("HAMO_LIVE_LLM") != "1",
                                reason="실제 API 테스트는 HAMO_LIVE_LLM=1 일 때만")


def test_live_parse_rainy_commute():
    s = load_agent_settings()
    llm = make_default_llm(s["llm"], s["timeout_sec"])
    assert llm is not None
    out = parse_request("비 오는 퇴근길 30분", None, CallBudget(llm, 3), s, max_retry=1)
    assert out.source == "llm", out.fallback_reason
    assert out.parsed.duration_min == 30
