"""Claude API 래퍼. 런타임에서 LLM 이 하는 일은 (1) 자연어 → ParsedRequest 해석, (2) 템플릿 설명 문장 다듬기뿐이다.
(agents.router.use_llm=true 일 때만 (3) 규칙이 확신하지 못한 의도 분류 1회가 더해진다.)

- 테스트는 `LLMClient` Protocol 을 만족하는 가짜 객체로 대체한다 (API 호출 없음).
- 키/인증이 없거나 장애면 `LLMError` 를 던지고, 호출자는 폴백 경로임을 결과에 명시한다 (성공 위장 금지).
- 요청당 호출 수 상한은 `CallBudget` 이 강제한다. 성공 호출 기록에는 토큰 사용량·stop_reason·latency_ms 를 남긴다.
- 재시도: HTTP 수준은 SDK max_retries=1 (429·5xx·연결 오류만 SDK 가 1회 더 시도), 내용 수준(스키마 위반)은
  parser 의 parse_retry. 인증·거절·빈 응답은 재시도하지 않는다.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Protocol


class LLMError(RuntimeError):
    def __init__(self, kind: str, detail: str = "", status_code: int | None = None):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        # auth | connection | timeout | rate_limit | server_error | api_error | malformed | client_error | refusal |
        # max_tokens | incomplete | empty | budget_exceeded | disabled | unexpected
        self.kind = kind
        self.detail = detail
        self.status_code = status_code


@dataclass
class LLMReply:
    text: str
    model: str
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None


class LLMClient(Protocol):
    model: str

    def complete(self, *, system: str, user: str, max_tokens: int, json_schema: dict | None = None) -> LLMReply: ...


# 정상 종료로 보는 stop_reason. 서버 도구를 쓰지 않으므로 tool_use·pause_turn 등은 미완성 응답으로 본다.
_OK_STOP = {"end_turn", "stop_sequence", None}
_TRUNCATED_STOP = {"max_tokens", "model_context_window_exceeded"}


class AnthropicLLM:
    """Anthropic Messages API 구현. 자격증명은 SDK 기본 해석(ANTHROPIC_API_KEY / ant auth login 프로필 등)을 따른다.

    client: 테스트용 주입 (가짜 HTTP 전송을 붙인 anthropic.Anthropic). 없으면 SDK 기본 클라이언트를 만든다.
    """

    def __init__(self, llm_cfg: dict, timeout_sec: float, client=None):
        import anthropic

        self._anthropic = anthropic
        self.model = os.environ.get("HAMO_LLM_MODEL") or llm_cfg["default_model"]
        self.effort = llm_cfg.get("effort", "low")
        self.server_side_fallback = bool(llm_cfg.get("server_side_fallback", True))
        self.client = client if client is not None else anthropic.Anthropic(timeout=timeout_sec, max_retries=1)

    def complete(self, *, system: str, user: str, max_tokens: int, json_schema: dict | None = None) -> LLMReply:
        a = self._anthropic
        output_config: dict = {"effort": self.effort}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        kwargs = dict(model=self.model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user}], output_config=output_config)
        try:
            if self.server_side_fallback:
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        # 하위 클래스를 먼저 잡는다 (RateLimit/Auth/Permission ⊂ APIStatusError, APITimeout ⊂ APIConnection)
        except (a.AuthenticationError, a.PermissionDeniedError) as e:
            raise LLMError("auth", _short(e), getattr(e, "status_code", None)) from e
        except a.RateLimitError as e:
            raise LLMError("rate_limit", _short(e), 429) from e
        except a.APITimeoutError as e:
            raise LLMError("timeout", _short(e)) from e
        except a.APIConnectionError as e:
            raise LLMError("connection", _short(e)) from e
        except a.APIStatusError as e:
            kind = "server_error" if e.status_code >= 500 else "api_error"
            raise LLMError(kind, f"{e.status_code}: {_short(e)}", e.status_code) from e
        except a.APIResponseValidationError as e:     # 200 이지만 응답 본문이 Message 형식이 아님
            raise LLMError("malformed", _short(e)) from e
        except a.AnthropicError as e:                  # CredentialsError 등 SDK 의 나머지 오류
            raise LLMError("auth" if "credential" in type(e).__name__.lower() else "api_error", _short(e)) from e
        except TypeError as e:
            # 자격증명을 전혀 찾지 못하면 SDK 가 요청 전에 TypeError ("Could not resolve authentication method").
            # 그 밖의 TypeError(인자 오류 등)는 인증 문제로 위장하지 않는다.
            kind = "auth" if "authentication" in str(e).lower() else "client_error"
            raise LLMError(kind, _short(e)) from e
        stop = getattr(resp, "stop_reason", None)
        if stop == "refusal":
            raise LLMError("refusal", str(getattr(resp, "stop_details", "") or ""))
        if stop in _TRUNCATED_STOP:
            raise LLMError("max_tokens", str(stop))
        if stop not in _OK_STOP:
            raise LLMError("incomplete", f"stop_reason={stop}")
        blocks = getattr(resp, "content", None) or []
        text = "".join(getattr(b, "text", "") or "" for b in blocks if getattr(b, "type", None) == "text")
        if not text.strip():
            raise LLMError("empty", f"blocks={[getattr(b, 'type', None) for b in blocks]}")
        u = getattr(resp, "usage", None)
        usage = {"input_tokens": getattr(u, "input_tokens", None), "output_tokens": getattr(u, "output_tokens", None)}
        return LLMReply(text=text, model=str(getattr(resp, "model", None) or self.model), usage=usage, stop_reason=stop)


def _short(e: Exception, n: int = 300) -> str:
    """오류 메시지를 짧게. SDK 메시지에는 키가 들어가지 않지만, 혹시 모를 헤더 값 노출을 막기 위해 길이도 자른다."""
    return str(getattr(e, "message", None) or e)[:n]


class CallBudget:
    """요청당 최대 LLM 호출 수 (default.yaml agent.max_llm_calls_per_request). 모든 호출 기록을 남긴다.

    기록: 성공 {"purpose","ok":True,"model",input_tokens,output_tokens,"stop_reason","latency_ms"},
    실패 {"purpose","ok":False,"error"}, 상한 초과로 보내지 않은 호출 {"purpose","ok":False,"error":"budget_exceeded","skipped":True}.
    실패 호출의 지연시간은 기록 형식을 바꾸지 않도록 `latencies_ms` (실제로 시도한 호출 순서) 에 따로 둔다.
    """

    def __init__(self, llm: LLMClient | None, max_calls: int):
        self.llm = llm
        self.max_calls = max_calls
        self.calls: list[dict] = []
        self.latencies_ms: list[float] = []

    @property
    def model(self) -> str | None:
        return getattr(self.llm, "model", None)

    @property
    def attempted(self) -> int:
        """실제로 클라이언트에 보낸 호출 수 (disabled·budget_exceeded 제외)."""
        return len(self.latencies_ms)

    def complete(self, purpose: str, llm: LLMClient | None = None, **kw) -> LLMReply:
        """llm: 역할별 에이전트가 자기 모델 클라이언트를 넘길 때 사용 (없으면 기본 클라이언트). 호출 상한은 요청 전체에 공통."""
        client = llm or self.llm
        if client is None:
            self.calls.append({"purpose": purpose, "ok": False, "error": "disabled"})
            raise LLMError("disabled", "LLM 클라이언트 없음 (키 미설정 또는 --no-llm)")
        if self.attempted >= self.max_calls:
            self.calls.append({"purpose": purpose, "ok": False, "error": "budget_exceeded", "skipped": True})
            raise LLMError("budget_exceeded", f"max {self.max_calls}")
        t0 = time.perf_counter()
        try:
            reply = client.complete(**kw)
            if not isinstance(getattr(reply, "text", None), str):
                raise LLMError("malformed", f"reply.text 형식 오류: {type(getattr(reply, 'text', None)).__name__}")
        except LLMError as e:
            self.latencies_ms.append(round((time.perf_counter() - t0) * 1000, 1))
            self.calls.append({"purpose": purpose, "ok": False, "error": e.kind})
            raise
        except Exception as e:     # noqa: BLE001 — 예상 못한 장애도 폴백으로 처리하고 기록
            self.latencies_ms.append(round((time.perf_counter() - t0) * 1000, 1))
            self.calls.append({"purpose": purpose, "ok": False, "error": f"unexpected:{type(e).__name__}"})
            raise LLMError("unexpected", repr(e)[:300]) from e
        ms = round((time.perf_counter() - t0) * 1000, 1)
        self.latencies_ms.append(ms)
        self.calls.append({"purpose": purpose, "ok": True, "model": reply.model, **(reply.usage or {}),
                           "stop_reason": getattr(reply, "stop_reason", None), "latency_ms": ms})
        return reply


def make_default_llm(llm_cfg: dict, timeout_sec: float) -> LLMClient | None:
    """SDK 가 없거나 생성 자체가 실패하면 None (→ 규칙 기반 폴백, 결과에 명시).

    주의: 키가 없어도 SDK 클라이언트 생성은 성공한다 — 그때는 첫 호출이 요청 전에 LLMError('auth') 로 끝나고
    (네트워크 전송 없음) 해석·설명은 규칙/템플릿 폴백으로 표시된다.
    """
    if os.environ.get("HAMO_LLM_DISABLED") == "1":
        return None
    try:
        return AnthropicLLM(llm_cfg, timeout_sec)
    except Exception:  # noqa: BLE001
        return None


class RoleBudget:
    """한 역할(에이전트)용 보기: 자기 모델 클라이언트를 쓰되 호출 기록·상한은 요청 전체 CallBudget 과 공유한다."""

    def __init__(self, parent: CallBudget, llm: LLMClient | None, role: str):
        self.parent = parent
        self._llm = llm
        self.role = role

    @property
    def llm(self) -> LLMClient | None:
        return self._llm if self._llm is not None else self.parent.llm

    @property
    def model(self) -> str | None:
        return getattr(self.llm, "model", None)

    @property
    def calls(self) -> list[dict]:
        return self.parent.calls

    def complete(self, purpose: str, **kw) -> LLMReply:
        n = len(self.parent.calls)
        try:
            return self.parent.complete(purpose, llm=self.llm, **kw)
        finally:
            for c in self.parent.calls[n:]:
                c["agent"] = self.role
