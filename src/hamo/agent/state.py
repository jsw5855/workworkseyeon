"""세션 상태와 변경 요청 병합 (로드맵 §5.1).

필드 우선순위: 새 명시 조건 > 이전 유지 조건(변경/설명 요청일 때) > 저장 설정 > 표시된 기본값.
사용자 ID·기준 시점·버전은 Python 세션이 확정한다 (LLM 이 정하지 않음).
변경 필드별 재실행 단계: 무드·상황·제외 → 후보부터, 가중치 → 랭킹, 길이·새 곡 비율 → 구성, 설명 → 근거 조회.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import pandas as pd

from hamo.recommend.data import UserProfile, normalize_name
from hamo.schemas import Mood, ParsedRequest, RequestSpec, SessionVersions


class Stage(IntEnum):
    CANDIDATES = 1
    RANK = 2
    PLAYLIST = 3
    EXPLAIN = 4


FIELD_STAGE = {
    "mood": Stage.CANDIDATES, "context": Stage.CANDIDATES, "exclude_artist_keys": Stage.CANDIDATES,
    "weights": Stage.RANK, "duration_sec": Stage.PLAYLIST, "novelty": Stage.PLAYLIST,
}


@dataclass
class SessionState:
    user_id: str
    as_of: str
    profile_version: str | None
    data_version: str
    config_version: str
    model_version: str | None = None
    saved_settings: dict = field(default_factory=dict)   # 저장 설정: duration_min, novelty, exclude_artist_names
    request_version: int = 0
    spec: RequestSpec | None = None
    cache: dict = field(default_factory=dict)            # 마지막 candidates/ranked/rank_summary/result (재실행 단계 결정용)
    snapshots: list[dict] = field(default_factory=list)  # 지난 결과는 생성 당시 snapshot 으로 보존
    w_override: float | None = None                      # 화면의 '오래 듣는 곡 ↔ 내 취향' 조절값 (None 이면 설정값)
    seed_profile: UserProfile | None = None              # 처음 온 사용자가 고른 아티스트로 만든 임시 취향 (데이터 프로필 대신)

    def summary_for_llm(self) -> dict:
        """파서에 넘기는 이전 상태 요약. ID·점수는 넣지 않는다."""
        if self.spec is None:
            return {}
        s = self.spec
        return {"spec": {"mood": s.mood.model_dump(), "context": s.context, "duration_min": s.duration_sec / 60,
                         "novelty": s.novelty, "excluded_artist_count": len(s.exclude_artist_keys)}}


@dataclass
class MergeResult:
    spec: RequestSpec
    changed_fields: list[str]
    rerun_from: Stage
    unresolved_exclusions: list[str]


_NAME_INDEX: dict[int, tuple[pd.DataFrame, dict]] = {}


def _name_index(catalog: pd.DataFrame) -> dict:
    """정규화 이름 → artist_key 목록. 카탈로그 객체별로 한 번만 만든다 (실데이터에서 매 요청 재계산하면 십수 초)."""
    hit = _NAME_INDEX.get(id(catalog))
    if hit is not None and hit[0] is catalog:
        return hit[1]
    pairs = catalog[["artist_name", "artist_key"]].drop_duplicates()
    idx: dict[str, set] = {}
    for name, key in zip(pairs["artist_name"].astype(str), pairs["artist_key"].astype(str)):
        idx.setdefault(normalize_name(name), set()).add(key)
    _NAME_INDEX.clear()
    _NAME_INDEX[id(catalog)] = (catalog, idx)
    return idx


def resolve_artist_names(names: list[str], catalog: pd.DataFrame) -> tuple[list[str], list[str]]:
    """이름 → artist_key (I01 정규화 일치). 카탈로그에 없는 이름은 unresolved 로 돌려준다 (추측 매칭 금지)."""
    if not names:
        return [], []
    idx = _name_index(catalog)
    keys, unresolved = [], []
    for n in names:
        hit = idx.get(normalize_name(n))
        if hit is None:
            unresolved.append(n)
        else:
            keys.extend(str(k) for k in hit)
    return sorted(set(keys)), unresolved


def validate_merge(parsed: ParsedRequest, state: SessionState, catalog: pd.DataFrame,
                   default_duration_min: float, default_novelty: float) -> MergeResult:
    prev = state.spec if parsed.intent in ("modify_playlist", "explain") else None
    saved = state.saved_settings
    defaulted: list[str] = []

    mood = {}
    for d in ("valence", "energy", "acousticness"):
        new = getattr(parsed.mood, d) if parsed.mood else None
        mood[d] = new if new is not None else (getattr(prev.mood, d) if prev else None)
    if all(v is None for v in mood.values()):
        defaulted.append("mood(필터 미적용)")

    context = parsed.context if parsed.context is not None else (prev.context if prev else None)

    if parsed.duration_min is not None:
        duration_sec = round(parsed.duration_min * 60)
    elif prev:
        duration_sec = prev.duration_sec
    elif saved.get("duration_min") is not None:
        duration_sec = round(saved["duration_min"] * 60)
    else:
        duration_sec = round(default_duration_min * 60)
        defaulted.append("duration_min")

    if parsed.novelty is not None:
        novelty = parsed.novelty
    elif prev:
        novelty = prev.novelty
    elif saved.get("novelty") is not None:
        novelty = saved["novelty"]
    else:
        novelty = default_novelty
        defaulted.append("novelty")

    new_keys, unresolved = resolve_artist_names(parsed.exclude_artist_names, catalog)
    saved_keys, saved_unres = resolve_artist_names(saved.get("exclude_artist_names", []), catalog)
    excl = set(new_keys) | set(saved_keys) | (set(prev.exclude_artist_keys) if prev else set())

    state_versions = SessionVersions(
        user_id=state.user_id, as_of=state.as_of, profile_version=state.profile_version,
        request_version=state.request_version + 1, data_version=state.data_version,
        model_version=state.model_version, config_version=state.config_version,
    )
    spec = RequestSpec(intent=parsed.intent, mood=Mood(**mood), context=context, duration_sec=duration_sec,
                       novelty=novelty, exclude_artist_keys=sorted(excl), defaulted_fields=defaulted,
                       versions=state_versions)

    old = state.spec
    changed: list[str] = []
    if old is not None:
        if spec.mood != old.mood:
            changed.append("mood")
        if spec.context != old.context:
            changed.append("context")
        if spec.exclude_artist_keys != old.exclude_artist_keys:
            changed.append("exclude_artist_keys")
        if spec.duration_sec != old.duration_sec:
            changed.append("duration_sec")
        if spec.novelty != old.novelty:
            changed.append("novelty")

    if parsed.intent == "explain" and old is not None and not changed:
        rerun = Stage.EXPLAIN
    elif old is None or parsed.intent == "recommend" or not state.cache:
        rerun = Stage.CANDIDATES
    elif changed:
        rerun = min(FIELD_STAGE[f] for f in changed)
    else:
        rerun = Stage.PLAYLIST
    return MergeResult(spec, changed, rerun, unresolved + saved_unres)
