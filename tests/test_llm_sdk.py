"""AnthropicLLM 의 SDK 오류·응답 처리 (C5). 가짜 HTTP 전송(MockTransport)만 쓴다 — 네트워크·실제 키 없음 (MOCK_LLM).

실제 anthropic SDK 가 HTTP 응답을 예외로 바꾸는 경로까지 그대로 통과시키므로, 예외 종류 매핑·재시도 횟수·
응답 블록 처리를 실제 SDK 코드로 확인한다. 실제 API 동작(모델 응답 품질, 서버측 폴백 beta 실동작)은 확인하지 않는다.
"""

from __future__ import annotations

import json

import pytest

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx2")      # anthropic 2.x 가 쓰는 HTTP 라이브러리

from hamo.agent.llm import AnthropicLLM, CallBudget, LLMError  # noqa: E402

CFG = {"default_model": "claude-opus-5-5", "effort": "low", "server_side_fallback": True}
DUMMY = "mock-transport-only-not-a-key"      # MockTransport 밖으로 나가지 않는 자리표시 문자열


def _msg(content, stop="end_turn", model="claude-opus-5-5", usage=True):
    body = {"id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop, "stop_sequence": None}
    if usage:
        body["usage"] = {"input_tokens": 11, "output_tokens": 7}
    return body


class Recorder:
    def __init__(self, responder):
        self.responder = responder
        self.requests: list = []

    def __call__(self, request):
        self.requests.append(request)
        return self.responder(request, len(self.requests))


def _llm(responder, server_side_fallback=True, max_retries=1):
    rec = Recorder(responder)
    client = anthropic.Anthropic(api_key=DUMMY, max_retries=max_retries, timeout=2.0,
                                 http_client=httpx.Client(transport=httpx.MockTransport(rec)))
    llm = AnthropicLLM({**CFG, "server_side_fallback": server_side_fallback}, 2.0, client=client)
    return llm, rec


def _call(llm, schema=None):
    return llm.complete(system="s", user="u", max_tokens=64, json_schema=schema)


def _err(status, retry_after_ms="1"):
    return lambda req, n: httpx.Response(status, headers={"retry-after-ms": retry_after_ms},
                                         json={"type": "error", "error": {"type": "x", "message": f"status {status}"}})


def test_success_records_text_usage_stop_reason_and_request_shape():
    llm, rec = _llm(lambda req, n: httpx.Response(200, json=_msg([{"type": "text", "text": '{"intent":"music"}'}])))
    r = _call(llm, schema={"type": "object"})
    assert r.text == '{"intent":"music"}' and r.stop_reason == "end_turn"
    assert r.usage == {"input_tokens": 11, "output_tokens": 7}
    body = json.loads(rec.requests[0].content)
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"]["format"]["type"] == "json_schema" and body["output_config"]["effort"] == "low"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in rec.requests[0].headers.get("anthropic-beta", "")


def test_without_server_side_fallback_uses_plain_endpoint():
    llm, rec = _llm(lambda req, n: httpx.Response(200, json=_msg([{"type": "text", "text": "ok"}])),
                    server_side_fallback=False)
    assert _call(llm).text == "ok"
    body = json.loads(rec.requests[0].content)
    assert "fallbacks" not in body and "format" not in body["output_config"]


def test_fallback_model_name_is_recorded():
    """서버측 폴백으로 다른 모델이 답하면 응답의 model 을 그대로 기록한다 (요청 모델로 위장하지 않음)."""
    llm, _ = _llm(lambda req, n: httpx.Response(200, json=_msg([{"type": "text", "text": "ok"}], model="fallback-m")))
    b = CallBudget(llm, 3)
    b.complete("explain", system="s", user="u", max_tokens=8)
    assert b.calls[0]["model"] == "fallback-m" and b.calls[0]["ok"] and "latency_ms" in b.calls[0]


@pytest.mark.parametrize("status,kind,expected_http_calls", [
    (401, "auth", 1),           # 인증 오류: 재시도 안 함
    (403, "auth", 1),
    (400, "api_error", 1),
    (429, "rate_limit", 2),     # SDK max_retries=1 → 총 2회, 그 이상 없음
    (500, "server_error", 2),
    (529, "server_error", 2),   # overloaded
])
def test_http_errors_map_to_kinds_with_bounded_retries(status, kind, expected_http_calls):
    llm, rec = _llm(_err(status))
    with pytest.raises(LLMError) as ei:
        _call(llm)
    assert ei.value.kind == kind
    assert len(rec.requests) == expected_http_calls
    assert DUMMY not in str(ei.value)          # 오류 메시지에 자격증명 문자열이 나오지 않음


def test_timeout_and_connection_errors():
    def timeout(req, n):
        raise httpx.ReadTimeout("read timed out", request=req)

    def refused(req, n):
        raise httpx.ConnectError("connection refused", request=req)
    for responder, kind in ((timeout, "timeout"), (refused, "connection")):
        llm, rec = _llm(responder)
        with pytest.raises(LLMError) as ei:
            _call(llm)
        assert ei.value.kind == kind and len(rec.requests) == 2    # 1회 재시도 후 중단


@pytest.mark.parametrize("content,stop,kind", [
    ([], "end_turn", "empty"),
    ([{"type": "text", "text": "   "}], "end_turn", "empty"),
    ([{"type": "thinking", "thinking": "...", "signature": "x"}], "end_turn", "empty"),   # 텍스트 블록 없음
    ([{"type": "text", "text": "부분"}], "max_tokens", "max_tokens"),
    ([{"type": "text", "text": "x"}], "model_context_window_exceeded", "max_tokens"),
    ([], "refusal", "refusal"),
    ([{"type": "text", "text": "x"}], "pause_turn", "incomplete"),
    ([{"type": "tool_use", "id": "t", "name": "run", "input": {}}], "tool_use", "incomplete"),   # 도구 실행 안 함
])
def test_response_content_and_stop_reasons(content, stop, kind):
    llm, _ = _llm(lambda req, n: httpx.Response(200, json=_msg(content, stop=stop)))
    with pytest.raises(LLMError) as ei:
        _call(llm)
    assert ei.value.kind == kind


def test_mixed_blocks_keep_only_text():
    content = [{"type": "thinking", "thinking": "생각", "signature": "x"}, {"type": "text", "text": "A"},
               {"type": "text", "text": "B"}]
    llm, _ = _llm(lambda req, n: httpx.Response(200, json=_msg(content)))
    assert _call(llm).text == "AB"


def test_missing_usage_does_not_crash():
    llm, _ = _llm(lambda req, n: httpx.Response(200, json=_msg([{"type": "text", "text": "ok"}], usage=False)))
    r = _call(llm)
    assert r.text == "ok" and r.usage == {"input_tokens": None, "output_tokens": None}


@pytest.mark.parametrize("body", [b"<html>bad gateway</html>", b"{not json", b"[]", b'{"type": "message"}'])
def test_malformed_200_bodies_become_llm_error(body):
    llm, _ = _llm(lambda req, n: httpx.Response(200, content=body, headers={"content-type": "application/json"}))
    b = CallBudget(llm, 3)
    with pytest.raises(LLMError) as ei:
        b.complete("parse", system="s", user="u", max_tokens=8, json_schema={})
    assert ei.value.kind in ("malformed", "empty", "unexpected")
    assert b.calls[-1]["ok"] is False


def test_no_credentials_is_auth_error_before_any_http(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    rec = Recorder(lambda req, n: httpx.Response(200, json=_msg([{"type": "text", "text": "x"}])))
    try:
        client = anthropic.Anthropic(max_retries=1, http_client=httpx.Client(transport=httpx.MockTransport(rec)))
    except Exception as e:      # noqa: BLE001 — SDK 버전에 따라 생성 단계에서 실패할 수도 있음 (make_default_llm → None)
        pytest.skip(f"SDK 가 생성 단계에서 실패: {type(e).__name__}")
    if getattr(client, "api_key", None) or getattr(client, "auth_token", None):
        pytest.skip("이 환경에 SDK 가 찾는 자격증명 프로필이 있음")
    llm = AnthropicLLM(CFG, 2.0, client=client)
    with pytest.raises(LLMError) as ei:
        _call(llm)
    assert ei.value.kind == "auth"
    assert rec.requests == []                  # 네트워크 전송 없음


def test_non_auth_type_error_is_not_reported_as_auth():
    class Broken:
        class beta:                            # noqa: N801
            class messages:                    # noqa: N801
                @staticmethod
                def create(**kw):
                    raise TypeError("create() got an unexpected keyword argument 'fallbacks'")
    llm = AnthropicLLM(CFG, 2.0, client=Broken())
    with pytest.raises(LLMError) as ei:
        _call(llm)
    assert ei.value.kind == "client_error"
