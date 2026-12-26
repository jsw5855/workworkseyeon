"""Streamlit 화면 경로 테스트 (AppTest, 브라우저·서버 없이 headless). 실제 API 호출 없음.

데이터: 공개 데모 묶음(demo/data, REAL_DEMO) 또는 합성(fixture, SYNTH). trace·기억은 HAMO_RUNS_DIR 로 임시 폴더에만 쓴다.
LLM 은 HAMO_LLM_DISABLED=1 로 끄거나, make_default_llm 을 가짜(MOCK_LLM)로 바꿔 '켜짐' 표시를 검증한다.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "hamo_app.py")
DEMO_OK = (ROOT / "demo" / "data" / "listenbrainz" / "catalog.parquet").exists()
needs_demo = pytest.mark.skipif(not DEMO_OK, reason="demo/data 묶음 없음")


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HAMO_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("HAMO_LLM_DISABLED", "1")
    monkeypatch.setenv("HAMO_DATA_MODES", "demo")
    st.cache_resource.clear()
    st.cache_data.clear()
    yield tmp_path
    st.cache_resource.clear()
    st.cache_data.clear()


def start(timeout=120) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=timeout).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def say(at) -> list[str]:
    return [m.value for m in at.markdown if m.value.startswith('<div class="say">')]


def send(at, text) -> AppTest:
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def chips(at) -> list:
    return [b for b in at.button if (b.key or "").startswith("chip-")]


def captions(at) -> list[str]:
    return [c.value for c in at.caption]


@needs_demo
def test_welcome_chips_and_llm_off_indicator(app_env):
    at = start()
    assert len(at.chat_message) == 1 and "음악 비서" in say(at)[0]
    assert chips(at), "인사 제안 칩이 있어야 함"
    assert "Claude 꺼짐 — 요청을 규칙으로 해석해요." in captions(at)
    assert at.selectbox[0].options == ["기록 많은 사용자", "기록 보통 사용자", "기록 적은 사용자", "처음 온 사용자"]


@needs_demo
def test_playlist_render_llm_off_is_not_shown_as_degraded(app_env):
    at = send(start(), "비 오는 퇴근길 30분")
    html = "".join(m.value for m in at.markdown)
    assert "PLAYLIST BY 하모" in html and "조건 충족 · 규칙 해석" in html
    assert "일부는 대체 경로로" not in say(at)[-1]            # 사용자가 끈 Claude 를 '장애'처럼 말하지 않음
    assert any(c.startswith("요청 해석: 규칙 기반 (Claude 꺼짐)") for c in captions(at))
    assert (app_env / "runs" / "agent_trace.jsonl").exists()


@needs_demo
def test_every_followup_chip_works(app_env):
    at = send(start(), "집중 작업 50분, 잔잔하게")
    labels = [b.label for b in chips(at)]
    assert labels
    for lab in labels:                                       # 칩을 누를 때마다 칩이 새로 그려지므로 매번 다시 찾는다
        n = len(at.chat_message)
        b = next(b for b in chips(at) if b.label == lab) if any(b.label == lab for b in chips(at)) else None
        if b is None:
            continue
        b.click().run()
        assert not at.exception, (lab, [e.value for e in at.exception])
        assert len(at.chat_message) == n + 1, lab
        assert "만들지 못했어요" not in say(at)[-1], lab


@needs_demo
def test_why_chip_opens_explanation(app_env):
    at = send(start(), "비 오는 퇴근길 30분")
    at = send(at, "왜 이 곡들이야?")
    ex = [e for e in at.expander if e.label.startswith("🔎")]
    assert ex[-1].proto.expanded is True
    assert ex[0].proto.expanded is False


@needs_demo
def test_taste_card_and_its_chips(app_env):
    at = start()
    at.selectbox[0].set_value("기록 적은 사용자").run()       # 데모 묶음: 카탈로그에 없는 아티스트 이름이 nm: 키로 오는 사용자
    at = send(at, "내 취향 알려줘")
    html = "".join(m.value for m in at.markdown)
    assert 'class="taste"' in html
    assert "nm:" not in say(at)[-1] and "nm:" not in html
    for lab in [b.label for b in chips(at)]:
        b = next(b for b in chips(at) if b.label == lab)
        b.click().run()
        assert not at.exception
        at = send(at, "내 취향 알려줘")


@needs_demo
def test_memory_save_and_delete_ui(app_env):
    at = send(start(), "앞으로 메탈은 빼줘")
    side = "".join(m.value for m in at.sidebar.markdown)
    assert "빼는 장르: 메탈" in side
    files = list((app_env / "runs" / "memory").glob("*.json"))
    assert len(files) == 1 and "metal" in json.loads(files[0].read_text(encoding="utf-8"))["exclude_tags"]
    btn = next(b for b in at.button if b.key == "mem-clear")
    btn.click().run()
    assert not at.exception
    assert "기억해 둔 선호를 모두 지웠어요" in say(at)[-1]
    assert not list((app_env / "runs" / "memory").glob("*.json"))
    assert "아직 없어요" in "".join(m.value for m in at.sidebar.markdown)
    assert not any(b.key == "mem-clear" for b in at.button)


@needs_demo
def test_unmet_and_unapplied_conditions_are_visible(app_env):
    at = send(start(), "트로트 30분")
    assert "장르 정보가 지금 데이터에 없어" in say(at)[-1]
    assert "PLAYLIST BY 하모" not in say(at)[-1]
    at = send(at, "없는가수XYZ 위주로 30분")
    # 플레이리스트는 만들었지만 아티스트는 못 찾음 → 성공 문장만 보여 주지 않고 채팅 문장(또는 경고)으로 알린다
    shown = [say(at)[-1]] + [w.value for w in at.warning]
    assert any("찾지 못한 중심 아티스트" in s_ and "없는가수XYZ" in s_ for s_ in shown)


@needs_demo
def test_persona_switch_and_session_reset(app_env):
    at = send(start(), "비 오는 퇴근길 30분")
    assert len(at.chat_message) == 2
    at.selectbox[0].set_value("처음 온 사용자").run()
    assert not at.exception and len(at.chat_message) == 1
    assert "기록이 없어요" in "".join(m.value for m in at.sidebar.markdown)
    at = send(at, "비 오는 퇴근길 30분")
    next(b for b in at.button if b.label == "대화 새로 시작").click().run()
    assert not at.exception and len(at.chat_message) == 1


@needs_demo
def test_llm_toggle_without_client_is_honest(app_env):
    at = start()
    at.toggle[0].set_value(True).run()
    assert "⚠️ Claude 연결을 만들지 못해 지금은 규칙 기반으로 동작해요." in captions(at)
    at = send(at, "비 오는 퇴근길 30분")
    html = "".join(m.value for m in at.markdown)
    assert "대체 경로 포함" in html                         # 켜 달라고 했는데 못 썼다 → 폴백으로 표시
    assert any(c.startswith("요청 해석: 규칙 기반 (Claude 연결 안 됨)") for c in captions(at))


class _MockLLM:
    """MOCK_LLM: 해석은 고정 JSON, 설명 다듬기는 실패 (템플릿으로 돌아가는지)."""
    model = "mock-llm"

    def complete(self, *, system, user, max_tokens, json_schema=None):
        from hamo.agent.llm import LLMError, LLMReply
        if json_schema is None:
            raise LLMError("connection", "mock")
        body = {"intent": "recommend", "mood": {"valence": 0.3, "energy": 0.4, "acousticness": 0.6},
                "context": "비 오는 퇴근길", "duration_min": 30, "novelty": None, "exclude_artist_names": [],
                "explicitly_set_fields": ["context", "duration_min"], "requires_clarification": False,
                "clarification_question": None}
        return LLMReply(text=json.dumps(body, ensure_ascii=False), model=self.model, usage={})


@needs_demo
def test_llm_toggle_with_mock_client(app_env, monkeypatch):
    import hamo.agent.llm as llm_mod
    monkeypatch.setattr(llm_mod, "make_default_llm", lambda cfg, t: _MockLLM())
    import hamo.agent.concierge as conc
    monkeypatch.setattr(conc, "role_llms", lambda s: {})       # 역할별 실제 클라이언트를 만들지 않음
    at = start()
    at.toggle[0].set_value(True).run()
    assert "Claude 연결됨 — 응답마다 실제로 썼는지 표시해요." in captions(at)
    at = send(at, "비 오는 퇴근길 30분")
    assert any(c.startswith("요청 해석: Claude · 설명: 근거 템플릿") for c in captions(at))


@needs_demo
def test_data_load_failure_is_reported_not_crashed(app_env, monkeypatch):
    import hamo.recommend.data as data_mod

    class Broken(data_mod.ParquetDataSource):
        def artist_prior(self):
            raise data_mod.DataUnavailableError("artist_prior.parquet 없음")
    monkeypatch.setattr(data_mod, "ParquetDataSource", Broken)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("불러오지 못해 추천을 할 수 없어요" in e.value for e in at.error)
    assert not at.chat_input                                  # 멈춤: 성공처럼 입력을 받지 않는다


@needs_demo
def test_unexpected_backend_error_becomes_failed_turn(app_env, monkeypatch):
    import hamo.agent.concierge as conc

    def boom(self, text, sess, use_llm_explain=None):
        raise RuntimeError("boom")
    monkeypatch.setattr(conc.ConciergeAgent, "handle", boom)
    at = send(start(), "비 오는 퇴근길 30분")
    assert "만들지 못했어요(실패)" in say(at)[-1]


def test_fixture_personas_labelled_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("HAMO_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("HAMO_LLM_DISABLED", "1")
    monkeypatch.setenv("HAMO_DATA_MODES", "fixture")
    st.cache_resource.clear()
    st.cache_data.clear()
    at = start()
    opts = at.selectbox[0].options
    assert all("(합성)" in o for o in opts) and "처음 온 사용자 (합성)" in opts
    at.selectbox[0].set_value("처음 온 사용자 (합성)").run()
    at = send(at, "자주 듣던 노래 30분")
    assert "들은 기록이 없어" in say(at)[-1]
    st.cache_resource.clear()


def test_app_does_not_write_repo_runs_dir(tmp_path, monkeypatch):
    """HAMO_RUNS_DIR 를 주면 저장소 runs/ 에 아무것도 쓰지 않는다 (fixture 데이터로 빠르게)."""
    before = sorted(p.name for p in (ROOT / "runs").rglob("*")) if (ROOT / "runs").exists() else None
    monkeypatch.setenv("HAMO_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("HAMO_LLM_DISABLED", "1")
    monkeypatch.setenv("HAMO_DATA_MODES", "fixture")
    st.cache_resource.clear()
    at = send(start(), "앞으로 재즈는 빼줘")
    at = send(at, "비 오는 퇴근길 30분")
    after = sorted(p.name for p in (ROOT / "runs").rglob("*")) if (ROOT / "runs").exists() else None
    assert before == after
    assert (tmp_path / "runs" / "agent_trace.jsonl").exists()
    st.cache_resource.clear()


@needs_demo
def test_positive_feedback_flow_in_app(app_env):
    """4.5차: 앱에서 좋아요 저장 → 사이드바 표시(실제 반영 문구) → 추천 이유에 반영 안내 → 새 대화 유지 → 삭제."""
    at = send(start(), "비 오는 퇴근길 30분")
    at = send(at, "나는 재즈를 좋아해")
    side = "".join(m.value for m in at.sidebar.markdown)
    assert "좋아하는 장르: 재즈" in side and "앞쪽에 섞어요" in side and "자동 반영하지 않음" not in side
    at = send(at, "비 오는 퇴근길 30분")
    last = lambda a: " ".join(m.value for m in a.chat_message[-1].markdown)      # noqa: E731  마지막 답변만
    assert "기억해 둔 좋아하는 재즈" in last(at)
    next(b for b in at.button if b.label == "대화 새로 시작").click().run()
    at = send(at, "비 오는 퇴근길 30분")
    assert "기억해 둔 좋아하는 재즈" in last(at)
    at = send(at, "재즈 좋아하는 건 잊어줘")
    assert "좋아하는 장르" not in "".join(m.value for m in at.sidebar.markdown)
    at = send(at, "비 오는 퇴근길 30분")
    assert "PLAYLIST" in last(at) or "곡을 골랐어요" in last(at)
    assert "기억해 둔 좋아하는" not in last(at)
