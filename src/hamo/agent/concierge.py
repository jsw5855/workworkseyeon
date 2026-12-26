"""ConciergeAgent — 비서형 진입점. 사용자 한 마디를 라우터가 분류하고 알맞은 하위 에이전트에 맡긴다.

    사용자 ─▶ RouterAgent ─┬─ music    ─▶ RecommendationAgent (RequestAgent → CuratorAgent → ExplainerAgent)
                           ├─ taste    ─▶ TasteAgent (취향 카드 + 기억해 둔 선호)
                           ├─ remember ─▶ MemoryAgent (선호 저장) ─▶ 제외가 바뀌었고 플레이리스트가 있으면 같은 조건으로 다시 구성
                           ├─ forget   ─▶ MemoryAgent (전부 또는 한 항목 삭제) ─▶ 제외가 바뀌었으면 다시 구성
                           ├─ recall   ─▶ MemoryAgent (기억 보기)
                           ├─ history  ─▶ 세션 스냅샷
                           └─ help     ─▶ BriefingAgent (인사·제안)
    모든 응답에는 다음 행동 제안(칩)이 붙는다 (BriefingAgent).

하위 에이전트는 서로 직접 부르지 않고 Concierge 를 통해서만 이어진다. 모든 단계는 같은 trace 파일에 agent 이름과 함께 남는다.

기억(장기)과 이번 대화(세션)의 관계 (4차, 작업 B):
- sess.memory 가 이 세션이 아는 장기 기억이다. state.saved_settings 는 매 턴 sess.memory 에서 다시 만든다(_sync) —
  기억을 지우면 살아 있는 세션의 saved_settings 와 재사용 캐시(ranked)에서도 바로 효과가 사라진다.
- 우선순위: 지금 요청에 명시한 조건 > 이번 대화의 명시 제외 > 장기 기억 > 청취 프로필 > 시스템 기본값.
  기억 '메탈 제외' + 지금 '메탈 위주로 30분' → 이번 요청(과 그 요청을 이어 고치는 턴)에만 기억의 메탈 제외를 풀고 알린다.
  기억은 지우지 않는다. 다음 새 요청에서는 다시 제외된다.
- '아까 제외한 장르를 다시 넣어줘': 이번 대화에서 뺀 장르면 music(세션 병합, 작업 A), 기억에만 있는 제외라면 —
  이번 대화에서 기억시킨 것이면 기억에서 지우고, 예전부터 있던 기억이면 이번 대화에서만 풀고(기억은 유지) 그렇게 알린다.
- 기억 파일이 손상·쓰기 불가면 멈추지 않고, 기존 파일을 덮어쓰지 않으며, 이번 대화에만 적용한다고 정직하게 알린다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from hamo.agent.briefing import BriefingAgent
from hamo.agent.llm import CallBudget, LLMClient, make_default_llm
from hamo.agent.memory import MemoryAgent, MemoryStoreError, MemoryUpdate, same_memory
from hamo.agent.orchestrator import DEFAULT_TRACE, Agent, AgentResponse
from hamo.agent.router import Route, RouterAgent
from hamo.agent.state import SessionState, resolve_artist_names
from hamo.agent.taste import TasteAgent, TasteCard
from hamo.config import PROJECT_ROOT
from hamo.recommend.data import DataContractError, DataSource, DataUnavailableError, normalize_name
from hamo.schemas import Mood, ParsedRequest
from hamo.trace import Tracer

_ERR_TEXT = {
    "corrupt": "기억 파일이 손상되어 읽을 수 없어요. 기존 파일은 지우거나 덮어쓰지 않았어요",
    "unreadable": "기억 파일을 읽지 못했어요. 기존 파일은 그대로 두었어요",
    "write_failed": "기억을 저장하지 못했어요(쓰기 실패). 기존 기억 파일은 그대로예요",
}
_ORDINAL = {"첫": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10}


@dataclass
class AssistantTurn:
    kind: str                                    # playlist | clarification | taste | memory | history | help | error
    text: str
    route: Route
    response: AgentResponse | None = None
    taste: TasteCard | None = None
    memory: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    agents: list[str] = field(default_factory=list)   # 이 턴에 일한 하위 에이전트 (UI 표시용)


@dataclass
class AssistantSession:
    user_id: str
    state: SessionState
    turns: list[AssistantTurn] = field(default_factory=list)
    memory_key: str = ""                         # 기억 저장 키. 비면 user_id (공유 데모에서는 브라우저 세션별로 분리)
    memory: dict = field(default_factory=dict)   # 이 세션이 아는 장기 기억 (저장 실패 시에는 이번 대화용 사본)
    memory_error: str | None = None              # corrupt | unreadable | write_failed (마지막 읽기/쓰기 문제)
    lifted_tags: set = field(default_factory=set)        # 이번 대화에서만 풀어 둔 기억 제외 태그 (기억은 그대로)
    added_genres: set = field(default_factory=set)       # 이번 대화에서 기억시킨 제외 장르 (genre key)
    request_lift: set = field(default_factory=set)       # 직전 음악 턴에 '지금 요청 우선'으로 푼 태그
    excl_sig: tuple | None = None                        # 캐시(ranked)를 만들 때 쓴 제외 조건

    @property
    def memory_id(self) -> str:
        return self.memory_key or self.user_id


def role_llms(settings: dict) -> dict[str, LLMClient | None]:
    """agents.<role>.model/effort 로 역할별 클라이언트를 만든다. 지정이 없으면 None (기본 클라이언트 사용)."""
    out: dict[str, LLMClient | None] = {}
    for role, cfg in settings.get("agents", {}).items():
        if cfg and (cfg.get("model") or cfg.get("effort") not in (None, settings["llm"].get("effort"))):
            llm_cfg = {**settings["llm"], **({"default_model": cfg["model"]} if cfg.get("model") else {}),
                       "effort": cfg.get("effort", settings["llm"].get("effort"))}
            out[role] = make_default_llm(llm_cfg, settings["timeout_sec"])
    return out


class ConciergeAgent:
    def __init__(self, data: DataSource, settings: dict, llm: LLMClient | None,
                 trace_path: str | Path = DEFAULT_TRACE, root: Path = PROJECT_ROOT,
                 role_clients: dict[str, LLMClient | None] | None = None):
        self.s = settings
        self.data = data
        self.llm = llm
        rl = role_clients if role_clients is not None else ({} if llm is None else role_llms(settings))
        self.recommender = Agent(data, settings, llm, trace_path, role_llms=rl)
        self.router = RouterAgent(settings, rl.get("router"))
        self.memory = MemoryAgent(settings, root)
        self.taste = TasteAgent(data, settings)
        self.briefing = BriefingAgent(settings)
        self.trace_path = Path(trace_path)
        self._avail_cache: tuple | None = None

    # ------------------------------------------------------------------ session
    def start(self, user_id: str, as_of: str | None = None, memory_scope: str | None = None) -> AssistantSession:
        """memory_scope 를 주면 기억을 (user_id, scope) 단위로 따로 둔다 — 여러 사람이 같은 페르소나를 쓰는 공유 데모용."""
        key = f"{user_id}@{memory_scope}" if memory_scope else user_id
        mem, err = self.memory.read(key)
        st = self.recommender.new_session(user_id, as_of, saved_settings=MemoryAgent.as_saved_settings(mem))
        return AssistantSession(user_id, st, memory_key=key, memory=mem, memory_error=err)

    def memory_lines(self, sess: AssistantSession) -> list[str]:
        lines = MemoryAgent.describe(sess.memory)
        if sess.lifted_tags:
            lines.append("이번 대화에서만 제외를 풀어 둔 태그: " + f"{len(sess.lifted_tags)}개 (기억은 그대로)")
        if sess.memory_error:
            lines.append(_ERR_TEXT.get(sess.memory_error, "기억 파일 문제") + " — 이번 대화에서만 적용 중")
        return lines

    def welcome(self, sess: AssistantSession, now: datetime | None = None) -> AssistantTurn:
        try:
            card = self.taste.card(sess.user_id, memory=sess.memory)
        except (DataUnavailableError, DataContractError):
            card = None
        b = self.briefing.greet(now, card)
        chips = self._like_chips(sess) + b.chips
        return AssistantTurn("help", b.greeting, Route("help", "system"), taste=card, suggestions=chips[:max(len(b.chips), 1)],
                             memory=self.memory_lines(sess), agents=["briefing", "taste"])

    # ------------------------------------------------------------------ main
    def handle(self, text: str, sess: AssistantSession, use_llm_explain: bool | None = None) -> AssistantTurn:
        tr = Tracer(self.trace_path)
        budget = CallBudget(self.llm, self.s["max_llm_calls"])
        tr.budget = budget            # 이 턴의 공유 예산 (Tracer 는 턴마다 새로 만들므로 세션 간에 섞이지 않는다)
        route = self.router.route(text, budget)
        try:
            route = self._refine_route(text, route, sess)
            tr.log("route", agent="router", intent=route.intent, source=route.source, matched=route.matched,
                   text_chars=len(text))
            turn = {"music": self._music, "taste": self._taste, "remember": self._remember, "forget": self._forget,
                    "recall": self._recall, "history": self._history, "help": self._help}[route.intent](
                text, sess, route, tr, use_llm_explain)
        except (DataUnavailableError, DataContractError) as e:
            tr.log("done", agent="concierge", status="failed", error=str(e))
            from hamo.agent.orchestrator import data_error_message
            turn = AssistantTurn("error", data_error_message(e), route, suggestions=[])
        sess.turns.append(turn)
        return turn

    # ------------------------------------------------------------------ helpers
    def _avail(self) -> list[str]:
        """기억 추출에 쓰는 태그 집합 = 태그 어휘 ∪ 카탈로그 tags 열 (curator 는 카탈로그 tags 로 제외하므로 둘 다 본다)."""
        tags = self.data.tag_space()
        vocab = list(tags.vocab) if tags else []
        try:
            cat = self.data.catalog()
        except (DataUnavailableError, DataContractError):
            cat = None
        key = (id(tags), id(cat))
        if self._avail_cache and self._avail_cache[0] == key:
            return self._avail_cache[1]
        s = {str(v).lower() for v in vocab}
        if cat is not None and "tags" in cat.columns:
            from hamo.recommend.genre import catalog_tags
            s |= set(catalog_tags(cat))
        out = sorted(s)
        self._avail_cache = (key, out)
        return out

    def _sync(self, sess: AssistantSession, extra_lift: set | frozenset = frozenset()) -> None:
        """장기 기억 → 이번 턴의 saved_settings. 이번 대화에서 풀어 둔 태그·지금 요청이 우선하는 태그는 뺀다."""
        saved = MemoryAgent.as_saved_settings(sess.memory)
        lift = set(sess.lifted_tags) | set(extra_lift)
        if lift and saved.get("exclude_tags"):
            saved["exclude_tags"] = [t for t in saved["exclude_tags"] if t not in lift]
        sess.state.saved_settings = saved

    @staticmethod
    def _sig(sess: AssistantSession) -> tuple:
        s = sess.state.saved_settings      # 좋아하는 장르·아티스트도 재랭킹에 쓰이므로 서명에 포함 (삭제한 선호가 캐시에 남지 않게)
        return (tuple(sorted(s.get("exclude_tags", []))), tuple(sorted(normalize_name(n) for n in s.get("exclude_artist_names", []))),
                tuple(sorted(s.get("like_genres", []))), tuple(sorted(normalize_name(n) for n in s.get("like_artist_names", []))))

    def _invalidate_if_changed(self, sess: AssistantSession) -> None:
        """제외 조건이 캐시를 만들 때와 다르면 재사용 랭킹을 버린다 (설명용 근거는 남겨 '왜?' 질문은 계속 된다)."""
        sig = self._sig(sess)
        if sess.excl_sig is not None and sig != sess.excl_sig:
            sess.state.cache.pop("ranked", None)

    def _like_chips(self, sess: AssistantSession) -> list[str]:
        return [f"{g} 위주로 30분" for g in sess.memory.get("like_genres", [])[:2]]

    def _refine_route(self, text: str, route: Route, sess: AssistantSession) -> Route:
        """'아까 제외한 장르 다시 넣어줘'(계속 표현 없음): 그 제외가 이번 대화의 것이면 music, 기억에만 있으면 forget(되돌리기)."""
        if route.matched != "undo_session":
            return route
        spec = sess.state.spec
        sess_tags = set(getattr(spec, "exclude_tags", []) or []) if spec else set()
        mem_tags = set(sess.memory.get("exclude_tags", [])) - sess.lifted_tags
        named = self.memory.genres_in(text, self._avail())
        if named:
            tags = {t for _, _, ts in named for t in ts}
            if tags & sess_tags or not tags & mem_tags:
                return route
            return Route("forget", "rule", "undo_memory_exclusion")
        if sess_tags or not mem_tags:
            return route
        return Route("forget", "rule", "undo_memory_exclusion")

    def _store(self, sess: AssistantSession, new: dict) -> str | None:
        """기억 저장. 성공 None, 실패하면 오류 종류 (sess.memory 는 이번 대화용으로 갱신된다)."""
        err = sess.memory_error if sess.memory_error in ("corrupt", "unreadable") else None
        if err is None:
            try:
                self.memory.save(sess.memory_id, new)
            except MemoryStoreError as e:
                err = e.kind
        sess.memory = new
        sess.memory_error = err
        return err

    def _rebuild(self, sess, route, tr, use_llm_explain, msg: str, agents: list[str]) -> AssistantTurn:
        """저장 설정(제외)이 바뀌었으므로 같은 조건으로 후보부터 다시 구성."""
        sess.state.cache = {}
        self._sync(sess)
        # 수정 요청으로 다시 구성하면 병합 단계가 이전 조건(길이·장르·목적·제외 등)을 모두 유지한다 (무드만 넘기던 문제 수정)
        parsed = ParsedRequest(intent="modify_playlist")
        r = self.recommender.handle("(기억 변경 후 다시 구성)", sess.state, use_llm_explain, tracer=tr, parsed_override=parsed,
                                    budget=getattr(tr, "budget", None))
        sess.excl_sig = self._sig(sess)
        t = self._playlist_turn(r, route, agents)
        t.text = msg + " 지금 플레이리스트도 다시 만들었어요. " + t.text
        t.memory = self.memory_lines(sess)
        return t

    def _deictic_artist(self, text: str, sess: AssistantSession) -> str | None:
        """'이 아티스트'/'두 번째 곡 아티스트' → 지금 플레이리스트의 실제 아티스트 이름. 확실하지 않으면 None (되묻기)."""
        tracks = list(sess.state.cache.get("tracks") or [])
        if not tracks:
            return None
        idx = None
        if re.search(r"마지막", text):
            idx = len(tracks) - 1
        elif m := re.search(r"(\d+)\s*번", text):
            idx = int(m.group(1)) - 1
        else:
            for w, n in _ORDINAL.items():
                if re.search(rf"(?<!\w){w}\s*(번째|번|곡|노래)", text):
                    idx = n - 1
                    break
        if idx is not None:
            return tracks[idx].artist_name if 0 <= idx < len(tracks) else None
        for fb in reversed(sess.state.feedback_log):        # 이번 대화에서 방금 피드백한 곡의 아티스트 (작업 A 기록)
            keys = fb.get("artist_keys") or []
            if len(keys) == 1:
                names = {t.artist_name for t in tracks if t.artist_key == keys[0]}
                if len(names) == 1:
                    return names.pop()
        names = {t.artist_name for t in tracks}
        return names.pop() if len(names) == 1 else None

    # ------------------------------------------------------------------ routes
    def _music(self, text, sess, route, tr, use_llm_explain) -> AssistantTurn:
        lift, labels = self._request_lift(text, sess)
        self._sync(sess, lift)
        self._invalidate_if_changed(sess)
        if lift:
            tr.log("memory_priority", agent="memory", lifted_tag_count=len(lift), genres=labels,
                   rule="explicit_request_over_memory")
        r = self.recommender.handle(text, sess.state, use_llm_explain, tracer=tr, budget=getattr(tr, "budget", None))
        sess.excl_sig = self._sig(sess)
        sess.request_lift = set(lift) if r.spec is not None and set(lift) & set(r.spec.genre_tags or []) else set()
        self._sync(sess)                     # 다음 턴의 기본 = 기억 그대로 (지금 요청 우선은 이번 턴만)
        turn = self._playlist_turn(r, route, ["router", "request", "curator", "explainer"])
        if lift and turn.kind in ("playlist", "error") and r.spec is not None:
            turn.text = (f"기억해 둔 '{', '.join(labels)} 제외'보다 지금 요청을 먼저 따랐어요(이번 요청에만, 기억은 그대로). "
                         + turn.text)
        if route.matched == "persistent_track_scope":
            turn.text += (" 곡 하나에 대한 의견은 앞으로 계속 기억하지 않고 이번 대화에서만 반영해요. 계속 빼려면 "
                          "'앞으로 이 아티스트 빼줘'처럼 아티스트나 장르로 말해 주세요.")
        return turn

    def _request_lift(self, text: str, sess: AssistantSession) -> tuple[set, list[str]]:
        """지금 요청이 기억된 제외 장르를 직접 원하면(예: '메탈 위주로') 이번 요청에만 그 제외를 푼다 (B5 우선순위)."""
        excl = set(sess.memory.get("exclude_tags", [])) - sess.lifted_tags
        if not excl:
            return set(), []
        lift: set = set()
        labels: list[str] = []
        for _, label, tags in self.memory.positive_genres(text, self._avail()):
            hit = excl & set(tags)
            if hit:
                lift |= hit
                labels.append(label)
        spec = sess.state.spec
        if not lift and sess.request_lift and spec is not None and not self.memory.genres_in(text, self._avail()):
            # 같은 장르 요청을 이어서 고치는 턴('좀 더 신나게')이면 계속 우선. 새 추천이면 다시 기억대로 제외
            try:
                from hamo.agent.parser import rule_parse
                intent = rule_parse(text, sess.state.summary_for_llm(), self.s).intent
            except Exception:                # noqa: BLE001 — 미리 보기 실패 시 기억대로 제외(안전한 쪽)
                intent = "recommend"
            if intent != "recommend":
                lift = set(sess.request_lift) & excl
                labels = list(spec.genre_names)
        return lift, labels

    # LLM 을 쓰지 않도록 설정했거나 키가 없어 생기는 폴백만 있으면 '대체 경로' 문구를 붙이지 않는다 (상태 표시는 그대로)
    _LLM_OFF_FALLBACKS = {"parser:rule_fallback(llm_unavailable:disabled)", "explain:template"}

    def _playlist_turn(self, r: AgentResponse, route: Route, agents: list[str]) -> AssistantTurn:
        notes = " ".join(getattr(r, "notes", None) or [])      # 해석 한계 안내 (예: 템포 데이터 없음) — 숨기지 않는다
        if r.status == "clarification":
            q = r.clarification_question or "조금 더 알려 주세요."
            return AssistantTurn("clarification", f"{q} {notes}".strip(), route, response=r,
                                 suggestions=self.briefing.greet().chips, agents=agents[:2])
        if r.status == "failed":
            msg = "플레이리스트를 만들지 못했어요. " + "; ".join(r.errors[:2])
            return AssistantTurn("error", msg, route, response=r, agents=agents)
        p = r.playlist
        if r.status == "unmet" and not r.tracks:          # 후보 자체가 없음: 이유만 쉽게 안내
            msg = r.errors[-1] if r.errors else "조건에 맞는 곡을 찾지 못했어요(미충족)."
            return AssistantTurn("error", msg, route, response=r, agents=agents,
                                 suggestions=["30분 추천해줘", "새로운 음악 30분"])
        head = f"{round(p.duration_actual_sec / 60)}분짜리 {len(p.selected_ids)}곡을 골랐어요."
        if r.status == "unmet":
            head = "조건을 다 맞추지는 못했어요(미충족). " + head
        elif r.status == "fallback" and not set(r.fallbacks) <= self._LLM_OFF_FALLBACKS:
            head += " 일부는 대체 경로로 계산했어요(아래 '근거'에 표시)."
        extra = [e for e in r.errors if e not in head]
        if extra:                                         # 찾지 못한 아티스트 등 — 성공 문장 뒤에 숨기지 않는다
            head += " " + " ".join(extra)
        if notes:
            head += " " + notes
        return AssistantTurn("playlist", head, route, response=r, agents=agents,
                             suggestions=self.briefing.follow_ups(r.status, p.novelty_actual, p.novelty_target))

    def _taste(self, text, sess, route, tr, _):
        card = self.taste.card(sess.user_id, memory=sess.memory)
        tr.log("taste", agent="taste", available=card.available, personal_status=card.personal_status,
               n_valid_artist_days=card.n_valid_artist_days, top_tags=[t for t, _ in card.top_tags[:5]])
        chips = self._like_chips(sess) + ([f"{card.top_tags[0][0]} 위주로 30분"] if card.top_tags else [])
        chips += ["새로운 곡 위주로 30분", "익숙한 곡 위주로 20분"]
        return AssistantTurn("taste", card.text, route, taste=card, suggestions=chips[:4], agents=["router", "taste"],
                             memory=self.memory_lines(sess))

    def _remember(self, text, sess, route, tr, use_llm_explain):
        up = self.memory.extract(text, self._avail())
        notes: list[str] = []
        if up.deictic:                                   # '이 아티스트' → 지금 플레이리스트의 실제 아티스트
            name = self._deictic_artist(text, sess)
            if name is None:
                tr.log("memory", agent="memory", added={}, note="deictic_unresolved")
                return AssistantTurn("clarification", "어느 아티스트인지 확실하지 않아 기억하지 않았어요. 아티스트 이름이나 "
                                     "'앞으로 두 번째 곡 아티스트는 빼줘'처럼 알려 주세요.", route, memory=self.memory_lines(sess),
                                     suggestions=["앞으로 첫 번째 곡 아티스트는 빼줘"], agents=["router", "memory"])
            up.added["exclude_artist_names" if up.deictic == "exclude_artist" else "like_artist_names"] = [name]
        for k in ("exclude_artist_names", "like_artist_names"):   # 카탈로그에서 찾은 이름만 기억 (추측 매칭 금지)
            if up.added.get(k):
                keys, unres = resolve_artist_names(up.added[k], self.data.catalog())
                if unres:
                    notes.append(f"카탈로그에서 '{', '.join(unres)}'을(를) 찾지 못해 기억하지 않았어요")
                    up.added[k] = [n for n in up.added[k] if n not in unres]
                if not up.added[k]:
                    up.added.pop(k)
        if not up.added:
            tr.log("memory", agent="memory", added={}, note=up.scope_note or ("ambiguous" if up.ambiguous else "nothing_extracted"))
            msg = " ".join(notes + ([up.message] if up.message else [])) or (
                "무엇을 기억하면 될지 잘 모르겠어요. 예: '앞으로 메탈은 빼줘', '기본 길이는 40분으로 해줘', '나는 재즈를 좋아해'.")
            kind = "clarification" if up.ambiguous else "memory"
            return AssistantTurn(kind, msg, route, memory=self.memory_lines(sess),
                                 suggestions=["앞으로 메탈은 빼줘", "기본 길이는 40분으로 해줘", "새로운 곡 위주로 기억해줘"],
                                 agents=["router", "memory"])
        with self.memory.lock(sess.memory_id):            # 읽기-합치기-저장 사이에 다른 탭이 끼어들지 않게 (4.5차)
            return self._remember_locked(text, sess, route, tr, use_llm_explain, up, notes)

    def _remember_locked(self, text, sess, route, tr, use_llm_explain, up, notes):
        base, err = self.memory.read(sess.memory_id)       # 다른 탭이 저장한 내용을 잃지 않게 파일 기준으로 합친다
        if err or sess.memory_error in ("corrupt", "unreadable"):
            base, err = sess.memory, err or sess.memory_error
            sess.memory_error = err
        new, conflict_notes = self.memory.merged(base, up)
        old_saved = dict(sess.state.saved_settings)
        said = MemoryAgent.describe(up.added)
        if same_memory(new, base) and same_memory(new, sess.memory):
            tr.log("memory", agent="memory", added_keys=sorted(up.added), note="duplicate")
            return AssistantTurn("memory", "이미 기억하고 있어요: " + " / ".join(said) + ".", route,
                                 memory=self.memory_lines(sess), suggestions=self._like_chips(sess) + self.briefing.greet().chips[:2],
                                 agents=["router", "memory"])
        store_err = self._store(sess, new)
        if up.added.get("exclude_tags"):
            for k, _, _ in self.memory.genres_in(" ".join(up.added.get("exclude_genres", [])), self._avail()):
                sess.added_genres.add(k)
            sess.lifted_tags -= set(up.added["exclude_tags"])     # 다시 빼 달라고 했으면 '이번만 풀기'도 끝
        tr.log("memory", agent="memory", added_keys=sorted(up.added),
               n_exclude_tags=len(up.added.get("exclude_tags", [])), conflicts=len(conflict_notes),
               store_error=store_err)
        msg = "기억했어요. " + " / ".join(said) + "."
        if conflict_notes:
            msg += " " + "; ".join(conflict_notes) + "."
        msg += (" " + _ERR_TEXT[store_err] + " — 이번 대화에서만 적용할게요.") if store_err else " 앞으로 추천에 계속 적용할게요."
        if up.added.get("like_genres") or up.added.get("like_artist_names"):
            msg += (" 평소 추천과 새로운 음악 추천에서 좋아하는 곡을 일부 앞쪽에 섞을게요."
                    " 장르나 아티스트를 직접 요청하면 그 요청이 먼저예요.")
        if "duration_min" in up.added or "novelty" in up.added:
            if sess.state.spec is not None:
                msg += " 기본값은 다음 새 추천부터 적용돼요."
        if notes:
            msg += " " + " ".join(notes) + "."
        if up.message:
            msg += " " + up.message
        self._sync(sess)
        new_saved = sess.state.saved_settings
        excl_changed = any(old_saved.get(k, []) != new_saved.get(k, []) for k in ("exclude_tags", "exclude_artist_names"))
        if sess.state.spec is not None and excl_changed:
            return self._rebuild(sess, route, tr, use_llm_explain, msg, ["router", "memory", "curator", "explainer"])
        return AssistantTurn("memory", msg, route, memory=self.memory_lines(sess),
                             suggestions=self._like_chips(sess) + self.briefing.greet().chips, agents=["router", "memory"])

    def _forget(self, text, sess, route, tr, use_llm_explain):
        with self.memory.lock(sess.memory_id):            # 4.5차: 지우기도 파일 기준 + 잠금 (다른 탭이 방금 저장한 항목을 잃지 않게)
            fresh, ferr = self.memory.read(sess.memory_id)
            if not ferr and sess.memory_error not in ("corrupt", "unreadable"):
                sess.memory = fresh
            return self._forget_locked(text, sess, route, tr, use_llm_explain)

    def _forget_locked(self, text, sess, route, tr, use_llm_explain):
        mem = sess.memory
        mode, items = self.memory.removal_targets(text, mem, self._avail())
        if route.matched == "undo_memory_exclusion" and mode != "items":
            mode, items = "items", {"exclude_genres": list(mem.get("exclude_genres", []))}
        old_saved = dict(sess.state.saved_settings)          # 이번 턴 직전에 실제로 적용되던 저장 설정
        if mode == "missing":
            tr.log("memory", agent="memory", forgot=False, note="target_not_in_memory")
            what = ", ".join(items.get("genres", [])) or "말씀하신 항목"
            return AssistantTurn("memory", f"{what}은(는) 기억해 둔 내용에 없어서 지운 게 없어요. 지금 기억하고 있는 것은 아래와 같아요.",
                                 route, memory=self.memory_lines(sess) or ["(기억해 둔 선호 없음)"],
                                 suggestions=["기억한 거 보여줘"], agents=["router", "memory"])
        lifted_now: list[str] = []
        if mode == "all":
            err = None
            try:
                self.memory.forget(sess.memory_id)
            except MemoryStoreError as e:
                err = e.kind
            sess.memory, sess.memory_error = {}, (err if err else None)
            sess.lifted_tags, sess.added_genres, sess.request_lift = set(), set(), set()
            msg = "기억해 둔 선호를 모두 지웠어요." if not err else (_ERR_TEXT[err] + ". 이번 대화에서는 기억 없이 추천할게요.")
            said = ["전체"]
        else:
            if route.matched == "undo_memory_exclusion":
                # 예전부터 있던 기억은 이번 대화에서만 풀고 유지, 이번 대화에서 기억시킨 것은 기억에서 지운다
                keep = []
                for label in items.get("exclude_genres", []):
                    key = self.memory.genre_key(label)
                    if key in sess.added_genres:
                        keep.append(label)
                    else:
                        tags = (mem.get("exclude_genre_tags", {}).get(label)
                                or [t for _, _, ts in self.memory.genres_in(label, self._avail()) for t in ts])
                        sess.lifted_tags |= set(tags) & set(mem.get("exclude_tags", []))
                        lifted_now.append(label)
                items = {**items, "exclude_genres": keep}
            new, said = self.memory.without(mem, items)
            err = None
            if not same_memory(new, mem):
                err = self._store(sess, new)
            msg_parts = []
            if said:
                msg_parts.append("기억에서 지웠어요: " + ", ".join(said) + ".")
            if lifted_now:
                msg_parts.append(f"'{', '.join(lifted_now)}' 제외는 오래 기억해 둔 것이라 지우지 않고 이번 대화에서만 풀었어요. "
                                 f"아예 지우려면 '{lifted_now[0]} 제외는 잊어줘'라고 해 주세요.")
            if err:
                msg_parts.append(_ERR_TEXT[err] + " — 이번 대화에서만 지운 상태로 추천할게요.")
            msg = " ".join(msg_parts) or "지운 게 없어요."
            for name in items.get("exclude_artist_names", []):      # 이전 조건에 남은 기억 제외 아티스트 키도 뺀다
                self._drop_spec_artist(sess, name)
        tr.log("memory", agent="memory", forgot=mode, n_items=len(said), lifted=len(lifted_now))
        self._sync(sess)
        if mode == "all":
            for name in old_saved.get("exclude_artist_names", []):
                self._drop_spec_artist(sess, name)
        new_saved = sess.state.saved_settings
        excl_changed = any(old_saved.get(k, []) != new_saved.get(k, []) for k in ("exclude_tags", "exclude_artist_names"))
        if sess.state.spec is not None and excl_changed:
            return self._rebuild(sess, route, tr, use_llm_explain, msg, ["router", "memory", "curator", "explainer"])
        self._invalidate_if_changed(sess)
        return AssistantTurn("memory", msg, route, memory=self.memory_lines(sess),
                             suggestions=self.briefing.greet().chips, agents=["router", "memory"])

    def _drop_spec_artist(self, sess: AssistantSession, name: str) -> None:
        """기억에서 지운 제외 아티스트를 이전 조건(spec.exclude_artist_keys)에서도 뺀다. 이번 대화 피드백으로 뺀 키는 유지."""
        spec = sess.state.spec
        if spec is None or not spec.exclude_artist_keys:
            return
        keys, _ = resolve_artist_names([name], self.data.catalog())
        fb_keys = {k for fb in sess.state.feedback_log if fb.get("feedback") in ("dislike", None)
                   for k in fb.get("artist_keys") or []}
        drop = set(keys) - fb_keys
        if drop & set(spec.exclude_artist_keys):
            sess.state.spec = spec.model_copy(update={"exclude_artist_keys": sorted(set(spec.exclude_artist_keys) - drop)})

    def _recall(self, text, sess, route, tr, _):
        lines = self.memory_lines(sess)
        tr.log("memory", agent="memory", recall=True, n_lines=len(lines))
        msg = ("기억해 둔 선호예요. 지금 요청에 직접 말한 조건이 기억보다 먼저예요. 지우려면 '메탈 제외는 잊어줘'처럼 말해 주세요."
               if lines else "아직 기억해 둔 선호가 없어요. 예: '앞으로 메탈은 빼줘', '나는 재즈를 좋아해'.")
        return AssistantTurn("memory", msg, route, memory=lines or [], suggestions=self._like_chips(sess) + self.briefing.greet().chips,
                             agents=["router", "memory"])

    def _history(self, text, sess, route, tr, _):
        snaps = sess.state.snapshots[-5:]
        if not snaps:
            return AssistantTurn("history", "이번 대화에서 아직 만든 플레이리스트가 없어요.", route,
                                 suggestions=self.briefing.greet().chips, agents=["router"])
        return AssistantTurn("history", f"이번 대화에서 만든 플레이리스트 {len(snaps)}개예요 (만든 당시 그대로).", route,
                             history=list(reversed(snaps)), suggestions=["마지막 걸로 다시 보여줘", "더 잔잔하게"],
                             agents=["router"])

    def _help(self, text, sess, route, tr, _):
        b = self.briefing.greet()
        msg = (b.greeting + " 이렇게 말해 보세요: 상황과 길이('비 오는 퇴근길 30분'), 바꾸기('좀 더 신나게'), "
               "이유 묻기('왜 이 곡들이야?'), 취향 보기('내 취향 알려줘'), 기억시키기('앞으로 메탈은 빼줘'), "
               "기억 보기('기억한 거 보여줘').")
        return AssistantTurn("help", msg, route, suggestions=b.chips, agents=["router", "briefing"])


__all__ = ["AssistantSession", "AssistantTurn", "ConciergeAgent", "MemoryUpdate", "role_llms"]
