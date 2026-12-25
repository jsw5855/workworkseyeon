"""근거 설명: 템플릿 기본, LLM 다듬기 검증, 실패 시 템플릿 폴백 (T10)."""

from agent_fakes import FakeLLM, RAINY_JSON, make_agent
from hamo.agent.llm import LLMError
from hamo.recommend.explain import check_polished


def test_t10_explain_api_failure_uses_template(tmp_path):
    agent = make_agent(tmp_path, llm=FakeLLM(parse=[RAINY_JSON], explain=[LLMError("timeout")]))
    r = agent.handle("비 오는 퇴근길 30분", agent.new_session("u_rich"))
    assert r.explanation.source == "template"
    assert "explain:template" in r.fallbacks
    assert r.validation.ok and r.playlist.selected_ids        # 설명 실패가 추천을 막지 않음
    assert "확률이 아니라" in r.explanation.text


def test_polish_accepted_when_grounded(tmp_path):
    agent = make_agent(tmp_path, llm=FakeLLM(parse=[RAINY_JSON], explain=["placeholder"]))
    st = agent.new_session("u_rich")
    # 템플릿을 먼저 얻어 숫자를 그대로 쓰는 다듬은 문장을 만든다
    agent_no = make_agent(tmp_path / "x", llm=FakeLLM(parse=[RAINY_JSON]))
    tmpl = agent_no.handle("비 오는 퇴근길 30분", agent_no.new_session("u_rich")).explanation.text
    agent.llm.queues["explain"] = ["다듬은 설명입니다.\n" + tmpl]
    r = agent.handle("비 오는 퇴근길 30분", st)
    assert r.explanation.source == "llm"
    assert "explain:template" not in r.fallbacks


def test_check_polished_rules():
    tmpl = "목표 30분 → 실제 29분. 개인 취향 프로필을 쓸 수 없어 전체 기반(폴백). 점수는 확률이 아니라 상대 비교입니다."
    assert check_polished(tmpl, "30분 목표, 실제 29분. 폴백으로 골랐어요. 점수는 확률이 아니라 상대 비교예요.") == []
    assert any("숫자" in p for p in check_polished(tmpl, "실제 31분, 폴백"))
    assert any("고지" in p for p in check_polished(tmpl, "목표 30분, 실제 29분."))
    assert any("ID" in p for p in check_polished(tmpl, "폴백 tr:x1 목표 30분"))
    assert any("확률" in p for p in check_polished(tmpl, "폴백. 좋아할 확률이 높아요"))
