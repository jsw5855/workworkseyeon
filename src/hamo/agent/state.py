"""세션 상태와 변경 요청 병합 (로드맵 §5.1).

필드 우선순위: 새 명시 조건 > 이전 유지 조건(변경/설명 요청일 때) > 저장 설정 > 표시된 기본값.
사용자 ID·기준 시점·버전은 Python 세션이 확정한다 (LLM 이 정하지 않음).
변경 필드별 재실행 단계: 무드·상황·제외·목적·중심 아티스트 → 후보부터, 가중치 → 랭킹, 길이·새 곡 비율 → 구성, 설명 → 근거 조회.
목적(purpose): 새 명시 > 이전 조건(변경/설명 요청일 때) > everyday. 중심 아티스트 이름은 제외 아티스트와 같은 정규화 일치만 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import pandas as pd

from hamo.recommend.data import normalize_name
from hamo.schemas import Mood, ParsedRequest, RequestSpec, SessionVersions


class Stage(IntEnum):
    CANDIDATES = 1
    RANK = 2
    PLAYLIST = 3
    EXPLAIN = 4


FIELD_STAGE = {
    "mood": Stage.CANDIDATES, "context": Stage.CANDIDATES, "exclude_artist_keys": Stage.CANDIDATES,
    "weights": Stage.RANK, "duration_sec": Stage.PLAYLIST, "novelty": Stage.PLAYLIST,
    "purpose": Stage.CANDIDATES, "seed_artist_keys": Stage.CANDIDATES, "genre_tags": Stage.CANDIDATES,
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

    def summary_for_llm(self) -> dict:
        """파서에 넘기는 이전 상태 요약. ID·점수는 넣지 않는다."""
        if self.spec is None:
            return {}
        s = self.spec
        return {"spec": {"mood": s.mood.model_dump(), "context": s.context, "duration_min": s.duration_sec / 60,
                         "novelty": s.novelty, "excluded_artist_count": len(s.exclude_artist_keys),
                         "purpose": s.purpose, "seed_artist_count": len(s.seed_artist_keys)}}


@dataclass
class MergeResult:
    spec: RequestSpec
    changed_fields: list[str]
    rerun_from: Stage
    unresolved_exclusions: list[str]
    unresolved_seeds: list[str] = field(default_factory=list)   # 카탈로그에서 찾지 못한 중심 아티스트 이름 (적용 안 됨)
    unresolved_genres: list[str] = field(default_factory=list)  # 장르 사전·카탈로그 태그로 확정하지 못한 장르 표현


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
                   default_duration_min: float, default_novelty: float, genres: list[dict] | None = None) -> MergeResult:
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

    # 목적: 새 명시 > 이전 유지 > everyday. 중심 아티스트는 artist_focus 일 때만 (명시 제외가 우선)
    if parsed.purpose is not None:
        purpose = parsed.purpose
    elif prev:
        purpose = prev.purpose
    else:
        purpose = "everyday"
    seed_keys, unresolved_seeds = resolve_artist_names(parsed.seed_artist_names, catalog)
    if not parsed.seed_artist_names and prev and purpose == "artist_focus":
        seed_keys = list(prev.seed_artist_keys)
    seed_keys = sorted(set(seed_keys) - excl) if purpose == "artist_focus" else []

    # 장르 (3차 보완): 말한 장르 + '<이름> 위주' 에서 아티스트로 못 찾은 이름 중 장르/태그인 것. 카탈로그 태그로만 확정
    genre_tags: list[str] = []
    genre_names: list[str] = []
    unresolved_genres: list[str] = []
    if "tags" in catalog.columns:
        from hamo.recommend.genre import catalog_tags, detect_genres, resolve
        avail = catalog_tags(catalog)
        g_in = list(parsed.genre_names)
        still_unresolved = []
        for n in unresolved_seeds:                   # 아티스트가 아니면 장르 표현인지 본다
            hit = detect_genres(n, genres or []) or ([n] if n.strip().lower() in avail else [])
            if hit:
                g_in += hit
            else:
                still_unresolved.append(n)
        unresolved_seeds = still_unresolved
        if g_in:
            genre_tags, genre_names, unresolved_genres, _ = resolve(g_in, genres or [], avail)
            if not genre_tags:                       # 장르를 말했지만 데이터에 그 태그가 없음 → 숨기지 않고 미충족으로
                genre_names = list(dict.fromkeys(g_in))
        elif prev and not parsed.genre_names and parsed.purpose is None:
            genre_tags, genre_names = list(prev.genre_tags), list(prev.genre_names)
    if (genre_tags or genre_names) and purpose in ("everyday", "artist_focus") and not seed_keys:
        purpose = "genre_focus"
    if purpose == "artist_focus" and not seed_keys:
        purpose = "everyday"
        defaulted.append("purpose(중심 아티스트 없음 → everyday)")
    if purpose == "artist_focus":
        genre_tags, genre_names = [], []

    state_versions = SessionVersions(
        user_id=state.user_id, as_of=state.as_of, profile_version=state.profile_version,
        request_version=state.request_version + 1, data_version=state.data_version,
        model_version=state.model_version, config_version=state.config_version,
    )
    spec = RequestSpec(intent=parsed.intent, mood=Mood(**mood), context=context, duration_sec=duration_sec,
                       novelty=novelty, exclude_artist_keys=sorted(excl), defaulted_fields=defaulted,
                       versions=state_versions, purpose=purpose, seed_artist_keys=seed_keys,
                       genre_tags=genre_tags, genre_names=genre_names)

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
        if spec.purpose != old.purpose:
            changed.append("purpose")
        if spec.seed_artist_keys != old.seed_artist_keys:
            changed.append("seed_artist_keys")
        if spec.genre_tags != old.genre_tags:
            changed.append("genre_tags")

    if parsed.intent == "explain" and old is not None and not changed:
        rerun = Stage.EXPLAIN
    elif old is None or parsed.intent == "recommend" or not state.cache:
        rerun = Stage.CANDIDATES
    elif changed:
        rerun = min(FIELD_STAGE[f] for f in changed)
    else:
        rerun = Stage.PLAYLIST
    return MergeResult(spec, changed, rerun, unresolved + saved_unres, unresolved_seeds, unresolved_genres)
