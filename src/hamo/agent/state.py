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
    "prefer": Stage.CANDIDATES,
    "exclude_track_keys": Stage.CANDIDATES, "exclude_tags": Stage.CANDIDATES,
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
    # 4차: 이번 대화의 피드백 기록 [{"request_id", "feedback", "scope", "track_keys", "artist_keys"}] (장기 기억 아님)
    feedback_log: list[dict] = field(default_factory=list)

    def summary_for_llm(self) -> dict:
        """파서에 넘기는 이전 상태 요약. ID·점수는 넣지 않는다."""
        if self.spec is None:
            return {}
        s = self.spec
        res = self.cache.get("result") if self.cache else None
        return {"spec": {"mood": s.mood.model_dump(), "context": s.context, "duration_min": s.duration_sec / 60,
                         "novelty": s.novelty, "excluded_artist_count": len(s.exclude_artist_keys),
                         "purpose": s.purpose, "seed_artist_count": len(s.seed_artist_keys),
                         # 4차: 장르 이름(사용자 표현)·제외 개수·직전 플레이리스트 곡 수 (곡 지시 확인용, ID 없음)
                         "genre_names": list(s.genre_names), "excluded_track_count": len(s.exclude_track_keys),
                         "excluded_tag_count": len(s.exclude_tags),
                         "playlist_track_count": len(res.selected_ids) if res is not None else 0}}


@dataclass
class MergeResult:
    spec: RequestSpec
    changed_fields: list[str]
    rerun_from: Stage
    unresolved_exclusions: list[str]
    unresolved_seeds: list[str] = field(default_factory=list)   # 카탈로그에서 찾지 못한 중심 아티스트 이름 (적용 안 됨)
    unresolved_genres: list[str] = field(default_factory=list)  # 장르 사전·카탈로그 태그로 확정하지 못한 장르 표현
    # 4차 멀티턴 (모두 기본값 = 기존 동작)
    unresolved_refs: list[str] = field(default_factory=list)    # 직전 플레이리스트에서 찾지 못한 곡 지시 (first/last/index:N/current)
    clarification: str | None = None                            # 결과가 지시 대상·모순 해석에 달려 있어 먼저 물어야 함 (state 변경 없음)
    notes: list[str] = field(default_factory=list)              # 사용자에게 보여 줄 병합 안내 (조건 취소·교체·피드백 반영 내용)
    feedback_entry: dict | None = None                          # 성공 시 state.feedback_log 에 추가할 항목 (request_id 는 오케스트레이터가 채움)
    deactivate_feedback: list[str] = field(default_factory=list)  # 성공 시 비활성화할 이번 대화 '별로' 종류 (track/artist)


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


_REF_DESC = {"first": "첫 번째 곡", "last": "마지막 곡", "current": "이 곡"}
_PURPOSE_KO = {"everyday": "평소 추천", "discovery": "새로운 음악", "replay": "다시 듣기", "artist_focus": "아티스트 중심",
               "genre_focus": "장르 중심"}
_CLEAR_KO = {"mood": "분위기", "genre": "장르", "purpose": "추천 목적", "seed_artists": "중심 아티스트",
             "exclude_artists": "뺀 아티스트", "exclude_tags": "뺀 장르", "exclude_tracks": "뺀 곡", "novelty": "새 곡 비율",
             "duration": "길이"}


def ref_desc(ref: str) -> str:
    return _REF_DESC.get(ref) or (f"{ref.split(':', 1)[1]}번째 곡" if ref.startswith("index:") else ref)


def playlist_ids(state: SessionState) -> list[str]:
    """현재 대화의 직전 플레이리스트 곡 (곡 지시는 여기서만 찾는다. 다른 대화·장기 기록은 보지 않음)."""
    res = state.cache.get("result") if state.cache else None
    return list(res.selected_ids) if res is not None else []


def _top_tags(track_keys: list[str], catalog: pd.DataFrame, n: int = 3) -> list[str]:
    """곡들의 (아티스트) 태그 중 자주 나온 태그 — 곡 단위 장르가 아니라 아티스트 태그 근거."""
    if not track_keys or "tags" not in catalog.columns:
        return []
    sub = catalog[catalog["track_key"].isin(track_keys)].drop_duplicates("track_key")
    cnt: dict[str, int] = {}
    for tg in sub["tags"]:
        if tg is None or isinstance(tg, float):
            continue
        for x in list(tg)[:5]:
            cnt[str(x).lower()] = cnt.get(str(x).lower(), 0) + 1
    return [t for t, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def _artists_of(track_keys: list[str], catalog: pd.DataFrame) -> list[str]:
    if not track_keys:
        return []
    sub = catalog[catalog["track_key"].isin(track_keys)].drop_duplicates("track_key")
    by = dict(zip(sub["track_key"].astype(str), sub["artist_key"].astype(str)))
    return list(dict.fromkeys(by[k] for k in track_keys if k in by))


def _label(track_keys: list[str], catalog: pd.DataFrame, col: str = "title", key: str = "track_key") -> str:
    sub = catalog[catalog[key].isin(track_keys)].drop_duplicates(key)
    names = [str(x) for x in sub[col]][:3]
    return ", ".join(f"'{n}'" for n in names) + (" 등" if len(track_keys) > 3 else "")


def resolve_track_refs(refs: list[str], state: SessionState) -> tuple[list[str], list[str]]:
    """위치 표현 → 직전 플레이리스트의 track_key. 찾지 못한 표현은 unresolved (추측 금지).

    current('이 곡'): 채팅에는 '지금 재생 중' 정보가 없으므로 플레이리스트가 1곡이거나, 이번 대화에서 바로 앞에 한 곡을
    지시한 피드백이 있고 그 곡이 지금 목록에 있을 때만 확정한다.
    """
    ids = playlist_ids(state)
    last_one = None
    for e in reversed(state.feedback_log):
        tk = e.get("track_keys") or []
        if e.get("scope") == "track" and len(tk) == 1:
            last_one = tk[0] if tk[0] in ids else None
            break
    keys, bad = [], []
    for r in refs:
        k = None
        if ids:
            if r == "first":
                k = ids[0]
            elif r == "last":
                k = ids[-1]
            elif r == "current":
                k = ids[0] if len(ids) == 1 else last_one
            elif r.startswith("index:") and r.split(":", 1)[1].isdigit():
                n = int(r.split(":", 1)[1])
                k = ids[n - 1] if 1 <= n <= len(ids) else None
        if k is None:
            bad.append(r)
        elif k not in keys:
            keys.append(k)
    return keys, bad


def session_dislikes(state: SessionState, skip_kinds: set[str] = frozenset()) -> tuple[set[str], set[str], set[str]]:
    """이번 대화의 '별로' 피드백 → (뺄 곡, 뺄 아티스트, 뺄 장르 태그). 대화가 끝나면 사라진다 (장기 기억은 MemoryAgent)."""
    tracks, artists, tags = set(), set(), set()
    for e in state.feedback_log:
        if e.get("feedback") != "dislike" or not e.get("active", True):
            continue
        if "track" not in skip_kinds:
            tracks |= set(e.get("track_keys") or [])
        if "artist" not in skip_kinds and e.get("scope") == "artist":
            artists |= set(e.get("artist_keys") or [])
        if "tag" not in skip_kinds and e.get("scope") == "genre":
            tags |= set(e.get("tags") or [])
    return tracks, artists, tags


def validate_merge(parsed: ParsedRequest, state: SessionState, catalog: pd.DataFrame,
                   default_duration_min: float, default_novelty: float, genres: list[dict] | None = None) -> MergeResult:
    """조건 병합. 4차 멀티턴 규칙:

    - 변경 요청(modify/explain)은 이전 조건을 유지하고 말한 것만 바꾼다. clear_fields 로 지정한 항목은 기본값으로 되돌린다
      ("all" = 이번 대화에서 정한 조건 전부 + 이번 대화 피드백 제외. 저장 설정(장기 기억)은 그대로).
    - 새 추천은 이전 요청의 조건(무드·장르·목적·제외·곡 교체)을 물려받지 않는다. 단, 이번 대화의 '별로' 피드백(곡·아티스트)은
      대화가 끝날 때까지 모든 요청에 적용한다.
    - 곡 지시(track_refs)는 현재 대화의 직전 플레이리스트에서만 찾는다. 결과가 지시 대상에 달려 있는데 찾지 못하면 clarification.
    - 상대 변경은 직전 '성공한' 조건(state.spec) 기준이다. 실패·확인 질문 턴은 state 를 바꾸지 않으므로 다시 보내도 한 번만 적용된다.
    """
    clear = set(parsed.clear_fields)
    clear_all = "all" in clear
    prev = state.spec if parsed.intent in ("modify_playlist", "explain") else None

    def keep(f: str) -> bool:
        return prev is not None and not clear_all and f not in clear

    saved = state.saved_settings
    defaulted: list[str] = []
    notes: list[str] = []
    clarification: str | None = None
    deactivate = ["track", "artist", "tag"] if clear_all else (
        (["track"] if "exclude_tracks" in clear else []) + (["artist"] if "exclude_artists" in clear else [])
        + (["tag"] if "exclude_tags" in clear else []))

    # ---- 곡 지시·피드백 (직전 플레이리스트에서만)
    ids = playlist_ids(state)
    fb, fscope = parsed.feedback, parsed.feedback_scope
    uses_refs = bool(parsed.track_refs) and (fb is not None or parsed.purpose == "artist_focus" or parsed.prefer_more)
    ref_tracks, unresolved_refs = resolve_track_refs(parsed.track_refs, state) if uses_refs else ([], [])
    if fb == "dislike" and fscope == "artist" and unresolved_refs == ["current"] and ids:
        # '이 아티스트/방금 추천한 아티스트': 아티스트 중심 추천이면 그 중심 아티스트, 한 명뿐이면 그 아티스트
        artists_now = _artists_of(ids, catalog)
        if state.spec is not None and state.spec.purpose == "artist_focus" and state.spec.seed_artist_keys:
            ref_artists, unresolved_refs = list(state.spec.seed_artist_keys), []
        elif len(artists_now) == 1:
            ref_artists, unresolved_refs = artists_now, []
        else:
            ref_artists = []
            clarification = (f"지금 플레이리스트에 아티스트가 {len(artists_now)}명 있어요. 어느 곡의 아티스트인지 "
                             "'첫 번째 곡 아티스트 빼줘'처럼 알려 주세요.")
    else:
        ref_artists = _artists_of(ref_tracks, catalog)
    like_unresolved = fb == "like" and unresolved_refs == ["current"] and bool(ids)
    if like_unresolved:
        unresolved_refs = []          # '이 곡 좋아' 는 조건을 바꾸지 않으므로 묻지 않고 기록만 (어느 곡인지는 미확정으로 남김)
    if clarification is None and uses_refs and unresolved_refs:
        r = unresolved_refs[0]
        if not ids:
            clarification = (f"이번 대화에서 아직 추천한 플레이리스트가 없어 '{ref_desc(r)}'을 찾을 수 없어요. "
                             "먼저 상황이나 길이를 말해 추천을 받아 주세요.")
        elif r == "current":
            clarification = (f"지금 플레이리스트에 {len(ids)}곡이 있어요. 어느 곡인지 '첫 번째 곡', '3번째 곡'처럼 알려 주세요. "
                             "전부 바꾸려면 '다른 곡으로 바꿔줘'라고 해 주세요.")
        else:
            clarification = f"지금 플레이리스트는 {len(ids)}곡이라 '{ref_desc(r)}'은 없어요. 1~{len(ids)}번째 중에서 알려 주세요."
    if clarification is None and fb is not None and not ids and fscope != "genre":
        clarification = "이번 대화에서 아직 추천한 곡이 없어요. 먼저 상황이나 길이를 말해 추천을 받아 주세요."
    if clarification is None and fb == "dislike" and fscope in (None, "track") and not ref_tracks:
        clarification = ("어느 곡이 별로였나요? '첫 번째 곡 별로야'처럼 알려 주시거나, 전부 바꾸려면 "
                         "'다른 곡으로 바꿔줘'라고 해 주세요.")

    entry: dict | None = None
    new_chain_tracks: set[str] = set()                   # 이 요청 흐름에서만 뺄 곡 (교체 요청)
    new_dislike_tracks: set[str] = set()
    new_dislike_artists: set[str] = set()
    if clarification is None and fb is not None:
        if fb == "replace":
            targets = ref_tracks or ids
            new_chain_tracks |= set(targets)
            notes.append("같은 조건으로, 방금 목록의 곡은 빼고 다시 골랐어요." if not ref_tracks
                         else f"{_label(ref_tracks, catalog)} 대신 다른 곡을 골랐어요. 나머지 조건은 그대로예요.")
            entry = {"feedback": "replace", "scope": "track" if ref_tracks else "playlist", "track_keys": list(targets),
                     "artist_keys": []}
        elif fb == "dislike" and fscope == "artist":
            new_dislike_artists |= set(ref_artists)
            names = _label(ref_artists, catalog, "artist_name", "artist_key")
            notes.append(f"{names}의 곡은 이번 대화에서 빼요. 앞으로도 계속 빼려면 '앞으로 (아티스트 이름) 빼줘'라고 말해 주세요.")
            entry = {"feedback": "dislike", "scope": "artist", "track_keys": [], "artist_keys": list(ref_artists)}
        elif fb == "dislike" and fscope == "genre":
            entry = {"feedback": "dislike", "scope": "genre", "track_keys": [], "artist_keys": []}
        elif fb == "dislike":
            targets = ref_tracks or (ids if fscope == "playlist" else [])
            new_dislike_tracks |= set(targets)
            notes.append(f"{_label(targets, catalog)} 곡은 이번 대화에서 다시 추천하지 않을게요. "
                         "곡 하나로 그 장르·아티스트 전체를 싫어하신다고 보지는 않았어요.")
            entry = {"feedback": "dislike", "scope": "playlist" if not ref_tracks else "track",
                     "track_keys": list(targets), "artist_keys": []}
        elif fb == "like":
            if fscope == "playlist" and parsed.purpose != "artist_focus":
                new_chain_tracks |= set(ids)                 # '이런 음악 더' = 같은 조건의 새 곡
                notes.append("좋아하신 조건 그대로, 방금 목록에 없던 곡을 더 골랐어요.")
            elif parsed.purpose != "artist_focus":
                notes.append(("좋아하신 곡은 이번 대화에서 목록을 다시 만들 때도 유지할게요. 곡 하나로 그 아티스트·장르 전체를 "
                              "좋아하신다고 보지는 않았어요." if ref_tracks and fscope in (None, "track")
                              else "좋아요를 이번 대화 기록에 남겼어요. 추천 조건은 바꾸지 않았어요.")
                             + (" 어느 곡인지 '3번째 곡 좋아'처럼 알려 주시면 그 곡 기준으로 비슷하게 골라 드릴 수 있어요."
                                if like_unresolved else ""))
            entry = {"feedback": "like", "scope": fscope or "track", "track_keys": list(ref_tracks or
                                                                                      (ids if fscope == "playlist" else [])),
                     "artist_keys": list(ref_artists)}
        if entry is not None:
            entry.update(applies=parsed.scope or "session", active=True)

    # ---- 무드·상황
    mood = {}
    for d in ("valence", "energy", "acousticness"):
        new = getattr(parsed.mood, d) if parsed.mood else None
        mood[d] = new if new is not None else (getattr(prev.mood, d) if keep("mood") else None)
    if all(v is None for v in mood.values()):
        defaulted.append("mood(필터 미적용)")

    context = parsed.context if parsed.context is not None else (prev.context if keep("mood") else None)

    if parsed.duration_min is not None:
        duration_sec = round(parsed.duration_min * 60)
    elif keep("duration"):
        duration_sec = prev.duration_sec
    elif saved.get("duration_min") is not None:
        duration_sec = round(saved["duration_min"] * 60)
    else:
        duration_sec = round(default_duration_min * 60)
        defaulted.append("duration_min")

    if parsed.novelty is not None:
        novelty = parsed.novelty
    elif keep("novelty"):
        novelty = prev.novelty
    elif saved.get("novelty") is not None:
        novelty = saved["novelty"]
    else:
        novelty = default_novelty
        defaulted.append("novelty")

    # ---- 제외 아티스트: 새 명시 ∪ 저장 설정 ∪ 이전(변경 요청) ∪ 이번 대화 '별로' 아티스트
    sess_tracks, sess_artists, sess_tags = session_dislikes(state, set(deactivate))
    new_keys, unresolved = resolve_artist_names(parsed.exclude_artist_names, catalog)
    saved_keys, saved_unres = resolve_artist_names(saved.get("exclude_artist_names", []), catalog)
    prev_excl = set(prev.exclude_artist_keys) if keep("exclude_artists") else set()
    excl = set(new_keys) | set(saved_keys) | prev_excl | sess_artists | new_dislike_artists

    # ---- 제외 곡: 이전 흐름(변경 요청) ∪ 이번 교체 ∪ 이번 대화 '별로' 곡
    chain = set(prev.exclude_track_keys) if keep("exclude_tracks") else set()
    excl_tracks = chain | new_chain_tracks | sess_tracks | new_dislike_tracks

    # 목적: 새 명시 > 이전 유지 > everyday. 중심 아티스트는 artist_focus 일 때만 (명시 제외가 우선)
    if parsed.purpose is not None:
        purpose = parsed.purpose
    elif keep("purpose"):
        purpose = prev.purpose
    else:
        purpose = "everyday"
    if prev is not None and parsed.purpose == "everyday" and parsed.novelty is not None \
            and prev.purpose in ("discovery", "replay"):
        notes.append(f"'{_PURPOSE_KO[prev.purpose]}' 목적은 새 곡 비율을 고정하므로, 요청대로 섞기 위해 평소 추천 + "
                     f"새 곡 비율 {round(parsed.novelty * 100)}%로 바꿨어요.")
    seed_keys, unresolved_seeds = resolve_artist_names(parsed.seed_artist_names, catalog)
    # 동명이인: 중심 아티스트 이름 하나가 여러 아티스트에 해당하면 조용히 모두 쓰지 않고 묻는다 (제외는 모두 빼는 편이 안전해 그대로)
    if parsed.seed_artist_names and clarification is None:
        _idx = _name_index(catalog)
        homonyms = [n for n in parsed.seed_artist_names if len(_idx.get(normalize_name(n)) or ()) > 1]
        if homonyms:
            clarification = (f"'{homonyms[0]}' 이름의 아티스트가 데이터에 여러 명 있어요. 함께 아는 곡 제목이나 "
                             "다른 아티스트 이름을 알려 주시면 그 아티스트로 맞출게요.")
    if parsed.purpose == "artist_focus" and not parsed.seed_artist_names and ref_artists:
        seed_keys = list(ref_artists)                    # '마지막 곡과 비슷하게' → 그 곡의 아티스트 (직전 플레이리스트에서만)
        if ref_tracks:
            notes.append("곡 단위 유사도 정보가 없어, 그 곡의 아티스트와 장르 태그가 비슷한 아티스트 기준으로 골랐어요.")
    elif not parsed.seed_artist_names and keep("seed_artists") and purpose == "artist_focus":
        seed_keys = list(prev.seed_artist_keys)
    add_keys, add_unres = resolve_artist_names(parsed.add_artist_names, catalog)
    unresolved_seeds = unresolved_seeds + add_unres
    if add_keys:
        if purpose in ("everyday", "artist_focus"):
            purpose = "artist_focus"
            seed_keys = sorted(set(seed_keys) | set(add_keys))
        else:
            notes.append(f"{', '.join(parsed.add_artist_names)}을(를) 섞는 건 지금 추천 목적({_PURPOSE_KO[purpose]})과 함께 "
                         "적용할 수 없어 반영하지 않았어요. '이름 위주로'라고 하면 그 아티스트 중심으로 바꿔요.")
    seed_keys = sorted(set(seed_keys) - excl) if purpose == "artist_focus" else []

    # 장르 (3차 보완): 말한 장르 + '<이름> 위주' 에서 아티스트로 못 찾은 이름 중 장르/태그인 것. 카탈로그 태그로만 확정
    genre_tags: list[str] = []
    genre_names: list[str] = []
    unresolved_genres: list[str] = []
    ex_tags: set[str] = (set(prev.exclude_tags) if keep("exclude_tags") else set()) | sess_tags
    new_ex_tags: set[str] = set()
    genre_dropped = ("genre" in clear or clear_all) and not parsed.genre_names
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
        elif keep("genre") and not parsed.genre_names and parsed.purpose is None:
            genre_tags, genre_names = list(prev.genre_tags), list(prev.genre_names)
        if parsed.exclude_genre_names:
            et, _, eu, _ = resolve(list(parsed.exclude_genre_names), genres or [], avail)
            new_ex_tags = set(et)
            unresolved_genres += [n for n in eu if n not in unresolved_genres]
            if not et:
                notes.append(f"'{', '.join(parsed.exclude_genre_names)}' 장르 정보가 지금 데이터에 없어 뺄 곡을 찾지 못했어요.")
    if new_ex_tags and parsed.genre_names and new_ex_tags & set(genre_tags) and clarification is None:
        clarification = "같은 장르를 빼 달라는 말과 위주로 해 달라는 말이 함께 있어요. 그 장르를 뺄까요, 그 장르 위주로 할까요?"
    if parsed.genre_names:
        ex_tags -= set(genre_tags)                   # 새로 요청한 장르가 예전 제외보다 우선
    ex_tags |= new_ex_tags
    if entry is not None and entry["scope"] == "genre":
        entry["tags"] = sorted(new_ex_tags)          # '재즈 별로야' = 장르를 직접 말한 경우만 (이번 대화 동안 제외)
    if new_ex_tags and genre_tags and not parsed.genre_names:
        genre_tags = [g for g in genre_tags if g not in new_ex_tags]   # 새로 뺀 장르가 예전 장르 조건보다 우선
        if not genre_tags:
            notes.append(f"{', '.join(genre_names)} 장르를 빼 달라고 하셔서 장르 조건도 해제했어요.")
            genre_names, genre_dropped = [], True
    if genre_dropped and purpose == "genre_focus" and not genre_tags and not genre_names:
        purpose = "everyday"
    if (genre_tags or genre_names) and purpose in ("everyday", "artist_focus") and not seed_keys:
        purpose = "genre_focus"
    if purpose == "artist_focus" and not seed_keys:
        purpose = "everyday"
        defaulted.append("purpose(중심 아티스트 없음 → everyday)")
    if purpose == "artist_focus":
        genre_tags, genre_names = [], []

    if clear_all and prev is not None:
        notes.append("이번 대화에서 정한 조건을 모두 취소하고 기본 설정으로 다시 골랐어요."
                     + (" 기억해 둔 설정(앞으로 적용)은 그대로예요." if saved else ""))
    elif clear and prev is not None:
        notes.append(f"{', '.join(_CLEAR_KO[c] for c in parsed.clear_fields if c in _CLEAR_KO)} 조건을 뺐어요. "
                     "나머지 조건은 그대로예요.")

    state_versions = SessionVersions(
        user_id=state.user_id, as_of=state.as_of, profile_version=state.profile_version,
        request_version=state.request_version + 1, data_version=state.data_version,
        model_version=state.model_version, config_version=state.config_version,
    )
    # ---- 4.5차: 이번 대화의 긍정 선호 (곡·아티스트·장르를 구분, 카탈로그 근거로만 확정)
    pv = state.spec if (prev is not None and not clear_all) else None
    p_tags = list(pv.prefer_tags) if pv else []
    p_artists = list(pv.prefer_artist_keys) if pv else []
    p_tracks = list(pv.prefer_track_keys) if pv else []
    p_labels = list(pv.prefer_labels) if pv else []
    if parsed.prefer_more and clarification is None:
        tgt = parsed.prefer_target
        names = {k: str(v) for k, v in catalog.drop_duplicates("artist_key").set_index("artist_key")["artist_name"].items()}             if "artist_name" in catalog.columns else {}
        if parsed.prefer_genre_names and "tags" in catalog.columns:
            from hamo.recommend.genre import catalog_tags, resolve
            g_tags, g_labels, g_unres, _ = resolve(parsed.prefer_genre_names, genres or [], catalog_tags(catalog))
            if g_tags:
                p_tags = list(dict.fromkeys(p_tags + g_tags)); p_labels = list(dict.fromkeys(p_labels + g_labels))
            else:
                notes.append(f"'{', '.join(parsed.prefer_genre_names)}' 장르 정보가 데이터에 없어 더 넣지 못했어요.")
        elif tgt == "artist":
            arts = ref_artists or (list(dict.fromkeys(_artists_of(ids, catalog))) if len(set(_artists_of(ids, catalog))) == 1 else [])
            if arts:
                p_artists = list(dict.fromkeys(p_artists + arts)); p_labels = list(dict.fromkeys(p_labels + [names.get(a, a) for a in arts]))
            elif ids:
                clarification = "어느 곡의 아티스트를 더 넣을까요? '첫 번째 곡 아티스트 더 넣어줘'처럼 알려 주세요."
        elif tgt in ("track", "style"):
            src = ref_tracks or (ids if tgt == "style" else [])
            tags_now = _top_tags(src, catalog)
            if tags_now:
                p_tags = list(dict.fromkeys(p_tags + tags_now)); p_labels = list(dict.fromkeys(p_labels + tags_now))
                if tgt == "track" or ref_tracks:
                    notes.append("곡 단위 유사도 정보가 없어, 그 곡 아티스트의 장르 태그 기준으로 비슷한 곡을 더 넣었어요.")
            elif not ids:
                clarification = "아직 이번 대화에 추천한 곡이 없어요. 먼저 추천을 받은 뒤 '이런 스타일 더 많이'라고 해 주세요."
    if fb == "like" and fscope == "track" and ref_tracks:
        p_tracks = list(dict.fromkeys(p_tracks + list(ref_tracks)))      # 좋아한 곡만 이번 대화에서 유지 (아티스트·장르로 넓히지 않음)
    if fb == "dislike":
        p_tracks = [x for x in p_tracks if x not in set(ref_tracks)]
    p_tags = [x for x in p_tags if x not in set(ex_tags)]                # 제외가 선호보다 먼저
    p_artists = [x for x in p_artists if x not in excl]
    p_tracks = [x for x in p_tracks if x not in set(excl_tracks)]

    spec = RequestSpec(intent=parsed.intent, mood=Mood(**mood), context=context, duration_sec=duration_sec,
                       novelty=novelty, exclude_artist_keys=sorted(excl), defaulted_fields=defaulted,
                       versions=state_versions, purpose=purpose, seed_artist_keys=seed_keys,
                       genre_tags=genre_tags, genre_names=genre_names,
                       exclude_track_keys=sorted(excl_tracks), exclude_tags=sorted(ex_tags),
                       prefer_tags=p_tags, prefer_artist_keys=p_artists, prefer_track_keys=p_tracks, prefer_labels=p_labels)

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
        if (spec.prefer_tags, spec.prefer_artist_keys, spec.prefer_track_keys) !=                 (old.prefer_tags, old.prefer_artist_keys, old.prefer_track_keys):
            changed.append("prefer")
        if spec.exclude_track_keys != old.exclude_track_keys:
            changed.append("exclude_track_keys")
        if spec.exclude_tags != old.exclude_tags:
            changed.append("exclude_tags")

    if parsed.intent == "explain" and old is not None and not changed:
        rerun = Stage.EXPLAIN
    elif old is None or parsed.intent == "recommend" or not state.cache:
        rerun = Stage.CANDIDATES
    elif changed:
        rerun = min(FIELD_STAGE[f] for f in changed)
    else:
        rerun = Stage.PLAYLIST
    return MergeResult(spec, changed, rerun, unresolved + saved_unres, unresolved_seeds, unresolved_genres,
                       unresolved_refs=unresolved_refs, clarification=clarification, notes=notes, feedback_entry=entry,
                       deactivate_feedback=deactivate)
