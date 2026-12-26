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
    # 3차: 추천 목적 (None = 말하지 않음 → everyday). seed_artist_names 는 artist_focus 의 중심 아티스트 이름
    purpose: Literal["everyday", "discovery", "replay", "artist_focus", "genre_focus"] | None = None
    seed_artist_names: list[str] = Field(default_factory=list)
    # 장르 중심 요청에서 사용자가 말한 장르 표현(예: "재즈", "jazz"). 태그 확정은 Python(장르 사전 + 카탈로그 태그)이 한다
    genre_names: list[str] = Field(default_factory=list)
    # ---- 에이전트 E2E 감사(4차) 공통 계약. 모두 기본값 = 기존 동작 ----
    # 멀티턴: 이전 조건 중 기본값으로 되돌릴 항목 ("all" | "mood" | "genre" | "purpose" | "seed_artists" |
    #   "exclude_artists" | "exclude_tags" | "exclude_tracks" | "novelty" | "duration")
    clear_fields: list[str] = Field(default_factory=list)
    # 지시 대상: 현재 대화의 직전 플레이리스트에서만 찾는다 ("first" | "last" | "index:N" | "current"). 곡 ID 는 받지 않는다
    track_refs: list[str] = Field(default_factory=list)
    # 피드백: like | dislike | replace(다른 곡으로 바꿔줘). 대상 범위: track | artist | genre | playlist
    feedback: Literal["like", "dislike", "replace"] | None = None
    feedback_scope: Literal["track", "artist", "genre", "playlist"] | None = None
    # 적용 범위: session(이번 대화/오늘만) | persistent(앞으로 계속). None = 말하지 않음(→ session 으로 처리)
    scope: Literal["session", "persistent"] | None = None
    # 이번 요청에 섞을 아티스트, 이번 대화에서만 뺄 장르 표현
    add_artist_names: list[str] = Field(default_factory=list)
    exclude_genre_names: list[str] = Field(default_factory=list)
    # 4.5차: 이번 대화에서 '더 많이 넣어 달라'는 긍정 선호 (필터가 아니라 일부를 앞쪽에 섞음). 장기 선호는 기억(remember) 경로
    prefer_more: bool = False
    prefer_genre_names: list[str] = Field(default_factory=list)
    prefer_target: Literal["style", "artist", "track"] | None = None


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
    # 3차: 추천 목적. everyday 가 기존 동작과 같다. seed_artist_keys 는 artist_focus 의 중심 아티스트
    purpose: Literal["everyday", "discovery", "replay", "artist_focus", "genre_focus"] = "everyday"
    seed_artist_keys: list[str] = Field(default_factory=list)
    # genre_focus: 카탈로그에 실제로 있는 태그만 (genre_names 는 화면 표시용 장르 이름)
    genre_tags: list[str] = Field(default_factory=list)
    genre_names: list[str] = Field(default_factory=list)
    # 4차: 이번 대화에서만 적용하는 제외 (장기 기억 saved_settings.exclude_tags 와 별개). 기본 = 없음
    exclude_track_keys: list[str] = Field(default_factory=list)
    exclude_tags: list[str] = Field(default_factory=list)
    # 4.5차: 이번 대화의 긍정 선호 (곡·아티스트·장르 태그를 서로 구분). 카탈로그 근거로만 확정. 기본 = 없음
    prefer_tags: list[str] = Field(default_factory=list)
    prefer_artist_keys: list[str] = Field(default_factory=list)
    prefer_track_keys: list[str] = Field(default_factory=list)
    prefer_labels: list[str] = Field(default_factory=list)       # 화면 표시용 (예: "재즈", "Velvet Hours")


class Candidate(Strict):
    track_key: str
    artist_key: str
    duration_sec: int
    M_raw: float | None
    # 3차: 후보가 들어온 경로 (예: popularity, taste, fill, unobserved_reserve, seed_artist). None = 기존 경로/미기록
    source: str | None = None


class CandidateSet(Strict):
    status: Status
    candidates: list[Candidate]
    rejected_counts: dict[str, int] = Field(default_factory=dict)
    relaxations: list[str] = Field(default_factory=list)
    # 3차: 단계별 후보 수 추적 {"stages": [{"stage", "before", "after", "removed", "reason"}], "policy": ..., ...}
    diagnostics: dict = Field(default_factory=dict)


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
    # 3차: 결측 상태를 서로 다른 키로 보존 (profile / tag / S / mood / corrupt). 값은 상태 문자열
    missing: dict = Field(default_factory=dict)
    # 3차: S 값의 출처. observed = 실제 관측 S_a, prior_mu = 근거 없음 → 전체 평균, substitute = 대체 신호(측정값 아님)
    S_source: Literal["observed", "prior_mu", "substitute"] | None = None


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
