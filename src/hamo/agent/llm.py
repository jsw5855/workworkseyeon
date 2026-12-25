"""Claude API 래퍼. 런타임에서 LLM 이 하는 일은 (1) 자연어 → ParsedRequest 해석, (2) 템플릿 설명 문장 다듬기뿐이다.

- 테스트는 `LLMClient` Protocol 을 만족하는 가짜 객체로 대체한다 (API 호출 없음).
- 키/인증이 없거나 장애면 `LLMError` 를 던지고, 호출자는 폴백 경로임을 결과에 명시한다 (성공 위장 금지).
- 요청당 호출 수 상한은 `CallBudget` 이 강제한다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


class LLMError(RuntimeError):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind          # auth | connection | timeout | rate_limit | api_error | refusal | budget_exceeded | empty | disabled
        self.detail = detail


@dataclass
class LLMReply:
    text: str
    model: str
    usage: dict = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    def complete(self, *, system: str, user: str, max_tokens: int, json_schema: dict | None = None) -> LLMReply: ...


class AnthropicLLM:
    """Anthropic Messages API 구현. 자격증명은 SDK 기본 해석(ANTHROPIC_API_KEY / ant auth login 프로필 등)을 따른다."""

    def __init__(self, llm_cfg: dict, timeout_sec: float):
        import anthropic

        self._anthropic = anthropic
        self.model = os.environ.get("HAMO_LLM_MODEL") or llm_cfg["default_model"]
        self.effort = llm_cfg.get("effort", "low")
        self.server_side_fallback = bool(llm_cfg.get("server_side_fallback", True))
        self.client = anthropic.Anthropic(timeout=timeout_sec, max_retries=1)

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
        except a.AuthenticationError as e:
            raise LLMError("auth", str(e)) from e
        except a.RateLimitError as e:
            raise LLMError("rate_limit", str(e)) from e
        except a.APITimeoutError as e:
            raise LLMError("timeout", str(e)) from e
        except a.APIConnectionError as e:
            raise LLMError("connection", str(e)) from e
        except a.APIStatusError as e:
            raise LLMError("api_error", f"{e.status_code}: {e.message}") from e
        except TypeError as e:          # 자격증명을 전혀 찾지 못하면 SDK 가 요청 전에 TypeError
            raise LLMError("auth", str(e)) from e
        if resp.stop_reason == "refusal":
            raise LLMError("refusal", str(getattr(resp, "stop_details", "")))
        if resp.stop_reason == "max_tokens":
            raise LLMError("max_tokens")
        text = "".join(b.text for b in resp.content if b.type == "text")
        if not text.strip():
            raise LLMError("empty")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return LLMReply(text=text, model=resp.model, usage=usage)


class CallBudget:
    """요청당 최대 LLM 호출 수 (default.yaml agent.max_llm_calls_per_request). 모든 호출 기록을 남긴다."""

    def __init__(self, llm: LLMClient | None, max_calls: int):
        self.llm = llm
        self.max_calls = max_calls
        self.calls: list[dict] = []

    @property
    def model(self) -> str | None:
        return getattr(self.llm, "model", None)

    def complete(self, purpose: str, llm: LLMClient | None = None, **kw) -> LLMReply:
        """llm: 역할별 에이전트가 자기 모델 클라이언트를 넘길 때 사용 (없으면 기본 클라이언트). 호출 상한은 요청 전체에 공통."""
        client = llm or self.llm
        if client is None:
            self.calls.append({"purpose": purpose, "ok": False, "error": "disabled"})
            raise LLMError("disabled", "LLM 클라이언트 없음 (키 미설정 또는 --no-llm)")
        if len(self.calls) >= self.max_calls:
            raise LLMError("budget_exceeded", f"max {self.max_calls}")
        try:
            reply = client.complete(**kw)
        except LLMError as e:
            self.calls.append({"purpose": purpose, "ok": False, "error": e.kind})
            raise
        except Exception as e:     # noqa: BLE001 — 예상 못한 장애도 폴백으로 처리하고 기록
            self.calls.append({"purpose": purpose, "ok": False, "error": f"unexpected:{type(e).__name__}"})
            raise LLMError("unexpected", repr(e)) from e
        self.calls.append({"purpose": purpose, "ok": True, "model": reply.model, **reply.usage})
        return reply


def make_default_llm(llm_cfg: dict, timeout_sec: float) -> LLMClient | None:
    """SDK 가 없거나 생성 자체가 실패하면 None (→ 규칙 기반 폴백, 결과에 명시)."""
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
