"""런타임 객체 계약 (로드맵 §5.1, §8.2). W0 승인 전까지 PROPOSED.

LLM은 ParsedRequest만 만든다. ID·점수·순위·제약 판정은 Python 코드가 결정한다.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Status(str, Enum):
    OK = "ok"
    FALLBACK = "fallback"      # 폴백 경로로 성공 (예: 프로필 없음 → 전체 기반)
    UNMET = "unmet"            # 제약 미충족을 명시하고 반환
    FAILED = "failed"          # 기능 중단. 임의 결과로 위장 금지


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Mood(Strict):
    valence: float | None = Field(None, ge=0, le=1)
    energy: float | None = Field(None, ge=0, le=1)
    acousticness: float | None = Field(None, ge=0, le=1)


class ParsedRequest(Strict):
    """LLM 파서 출력. 변경 요청이면 바뀐 필드만 채운다."""
    intent: Literal["recommend", "modify_playlist", "explain"]
    mood: Mood | None = None
    context: str | None = None
    duration_min: float | None = Field(None, gt=0, le=600)
    novelty: float | None = Field(None, ge=0, le=1)
    exclude_artist_names: list[str] = Field(default_factory=list)
    explicitly_set_fields: list[str] = Field(default_factory=list)
    requires_clarification: bool = False
    clarification_question: str | None = None


class SessionVersions(Strict):
    user_id: str
    as_of: str
    profile_version: str | None
    request_version: int
    data_version: str
    model_version: str | None
    config_version: str


class RequestSpec(Strict):
    """validate_merge 결과: 새 명시 > 이전 유지 > 저장 설정 > 표시된 기본값."""
    intent: Literal["recommend", "modify_playlist", "explain"]
    mood: Mood
    context: str | None
    duration_sec: int
    novelty: float
    exclude_artist_keys: list[str]
    defaulted_fields: list[str]       # 기본값이 쓰인 필드 (UI에 표시)
    versions: SessionVersions


class Candidate(Strict):
    track_key: str
    artist_key: str
    duration_sec: int
    M_raw: float | None


class CandidateSet(Strict):
    status: Status
    candidates: list[Candidate]
    rejected_counts: dict[str, int] = Field(default_factory=dict)
    relaxations: list[str] = Field(default_factory=list)


class RankedCandidate(Strict):
    track_key: str
    artist_key: str
    S_raw: float
    P_raw: float | None              # 프로필/태그 없으면 null (0 대체 금지)
    M_raw: float | None
    S_norm: float
    P_norm: float | None
    w: float = Field(ge=0, le=1)
    R: float
    prior_support: dict              # {"n": int, "k": int, "status": "observed"|"unobserved"}
    tag_overlap: list[str] = Field(default_factory=list)
    is_new_track: bool | None = None
    is_new_artist: bool | None = None
    reason: str | None = None


class RankedCandidates(Strict):
    status: Status
    items: list[RankedCandidate]
    config_version: str


class ConstraintCheck(Strict):
    name: str
    target: float | int | str | None
    actual: float | int | str | None
    passed: bool


class PlaylistResult(Strict):
    status: Status
    selected_ids: list[str]
    duration_target_sec: int
    duration_actual_sec: int
    novelty_target: float
    novelty_actual: float | None
    novelty_unknown: int
    constraints: list[ConstraintCheck]
    relaxations: list[str] = Field(default_factory=list)
    trace_id: str


class ValidationReport(Strict):
    ok: bool
    errors: list[str]
    checks: list[ConstraintCheck]


class Explanation(Strict):
    text: str
    source: Literal["template", "llm"]
    grounded_fields: list[str]


class SustainPrediction(Strict):
    """F06 전용. 초기 관찰창이 끝난 (user, artist) 쌍에만 제공."""
    status: Status
    user_id: str
    artist_key: str
    p_sustain: float | None = Field(None, ge=0, le=1)
    calibrated: bool = False
    model_version: str
    reason: str | None = None
