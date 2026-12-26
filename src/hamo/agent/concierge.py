"""ConciergeAgent — 비서형 진입점. 사용자 한 마디를 라우터가 분류하고 알맞은 하위 에이전트에 맡긴다.

    사용자 ─▶ RouterAgent ─┬─ music    ─▶ RecommendationAgent (RequestAgent → CuratorAgent → ExplainerAgent)
                           ├─ taste    ─▶ TasteAgent (취향 카드)
                           ├─ remember ─▶ MemoryAgent (선호 저장) ─▶ 플레이리스트가 있으면 같은 조건으로 다시 구성
                           ├─ forget   ─▶ MemoryAgent (삭제)
                           ├─ history  ─▶ 세션 스냅샷
                           └─ help     ─▶ BriefingAgent (인사·제안)
    모든 응답에는 다음 행동 제안(칩)이 붙는다 (BriefingAgent).

하위 에이전트는 서로 직접 부르지 않고 Concierge 를 통해서만 이어진다. 모든 단계는 같은 trace 파일에 agent 이름과 함께 남는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from hamo.agent.briefing import BriefingAgent
from hamo.agent.llm import CallBudget, LLMClient, make_default_llm
from hamo.agent.memory import MemoryAgent
from hamo.agent.orchestrator import DEFAULT_TRACE, Agent, AgentResponse
from hamo.agent.router import Route, RouterAgent
from hamo.agent.state import SessionState
from hamo.agent.taste import TasteAgent, TasteCard
from hamo.config import PROJECT_ROOT
from hamo.recommend.data import DataContractError, DataSource, DataUnavailableError
from hamo.schemas import Mood, ParsedRequest
from hamo.trace import Tracer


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

    # ------------------------------------------------------------------ session
    def start(self, user_id: str, as_of: str | None = None, memory_scope: str | None = None) -> AssistantSession:
        """memory_scope 를 주면 기억을 (user_id, scope) 단위로 따로 둔다 — 여러 사람이 같은 페르소나를 쓰는 공유 데모용."""
        key = f"{user_id}@{memory_scope}" if memory_scope else user_id
        mem = self.memory.load(key)
        st = self.recommender.new_session(user_id, as_of, saved_settings=MemoryAgent.as_saved_settings(mem))
        return AssistantSession(user_id, st, memory_key=key)

    def welcome(self, sess: AssistantSession, now: datetime | None = None) -> AssistantTurn:
        try:
            card = self.taste.card(sess.user_id)
        except (DataUnavailableError, DataContractError):
            card = None
        b = self.briefing.greet(now, card)
        return AssistantTurn("help", b.greeting, Route("help", "system"), taste=card, suggestions=b.chips,
                             memory=MemoryAgent.describe(self.memory.load(sess.memory_id)), agents=["briefing", "taste"])

    # ------------------------------------------------------------------ main
    def handle(self, text: str, sess: AssistantSession, use_llm_explain: bool | None = None) -> AssistantTurn:
        tr = Tracer(self.trace_path)
        budget = CallBudget(self.llm, self.s["max_llm_calls"])
        route = self.router.route(text, budget)
        tr.log("route", agent="router", intent=route.intent, source=route.source, matched=route.matched,
               text_chars=len(text))
        try:
            turn = {"music": self._music, "taste": self._taste, "remember": self._remember, "forget": self._forget,
                    "history": self._history, "help": self._help}[route.intent](text, sess, route, tr, use_llm_explain)
        except (DataUnavailableError, DataContractError) as e:
            tr.log("done", agent="concierge", status="failed", error=str(e))
            turn = AssistantTurn("error", f"데이터를 불러오지 못했어요: {e}", route, suggestions=[])
        sess.turns.append(turn)
        return turn

    # ------------------------------------------------------------------ routes
    def _music(self, text, sess, route, tr, use_llm_explain) -> AssistantTurn:
        r = self.recommender.handle(text, sess.state, use_llm_explain, tracer=tr)
        return self._playlist_turn(r, route, ["router", "request", "curator", "explainer"])

    def _playlist_turn(self, r: AgentResponse, route: Route, agents: list[str]) -> AssistantTurn:
        if r.status == "clarification":
            return AssistantTurn("clarification", r.clarification_question or "조금 더 알려 주세요.", route, response=r,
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
        elif r.status == "fallback":
            head += " 일부는 대체 경로로 계산했어요(아래 '근거'에 표시)."
        return AssistantTurn("playlist", head, route, response=r, agents=agents,
                             suggestions=self.briefing.follow_ups(r.status, p.novelty_actual, p.novelty_target))

    def _taste(self, text, sess, route, tr, _):
        card = self.taste.card(sess.user_id)
        tr.log("taste", agent="taste", available=card.available, personal_status=card.personal_status,
               n_valid_artist_days=card.n_valid_artist_days, top_tags=[t for t, _ in card.top_tags[:5]])
        chips = [f"{card.top_tags[0][0]} 위주로 30분"] if card.top_tags else []
        chips += ["새로운 곡 위주로 30분", "익숙한 곡 위주로 20분"]
        return AssistantTurn("taste", card.text, route, taste=card, suggestions=chips, agents=["router", "taste"])

    def _remember(self, text, sess, route, tr, use_llm_explain):
        tags = self.data.tag_space()
        up = self.memory.extract(text, tags.vocab if tags else [])
        if not up.added:
            tr.log("memory", agent="memory", added={}, note="nothing_extracted")
            return AssistantTurn("memory", "무엇을 기억하면 될지 잘 모르겠어요. 예: '앞으로 메탈은 빼줘', '기본 길이는 40분으로 해줘'.",
                                 route, memory=MemoryAgent.describe(self.memory.load(sess.memory_id)),
                                 suggestions=["앞으로 메탈은 빼줘", "기본 길이는 40분으로 해줘", "새로운 곡 위주로 기억해줘"],
                                 agents=["router", "memory"])
        mem = self.memory.apply(sess.memory_id, up)
        sess.state.saved_settings = MemoryAgent.as_saved_settings(mem)
        tr.log("memory", agent="memory", added=up.added)
        said = MemoryAgent.describe(up.added)
        msg = "기억했어요. " + " / ".join(said) + ". 앞으로 추천에 계속 적용할게요."
        if sess.state.spec is not None:
            # 같은 조건으로 다시 구성 (저장 설정이 바뀌었으므로 후보부터)
            sess.state.cache = {}
            parsed = ParsedRequest(intent="modify_playlist", mood=Mood(**sess.state.spec.mood.model_dump()))
            r = self.recommender.handle("(기억 변경 후 다시 구성)", sess.state, use_llm_explain, tracer=tr,
                                        parsed_override=parsed)
            t = self._playlist_turn(r, route, ["router", "memory", "curator", "explainer"])
            t.text = msg + " 지금 플레이리스트도 다시 만들었어요. " + t.text
            t.memory = MemoryAgent.describe(mem)
            return t
        return AssistantTurn("memory", msg, route, memory=MemoryAgent.describe(mem),
                             suggestions=self.briefing.greet().chips, agents=["router", "memory"])

    def _forget(self, text, sess, route, tr, _):
        self.memory.forget(sess.memory_id)
        sess.state.saved_settings = {}
        tr.log("memory", agent="memory", forgot=True)
        return AssistantTurn("memory", "기억해 둔 선호를 모두 지웠어요.", route, memory=[],
                             suggestions=self.briefing.greet().chips, agents=["router", "memory"])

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
               "이유 묻기('왜 이 곡들이야?'), 취향 보기('내 취향 알려줘'), 기억시키기('앞으로 메탈은 빼줘').")
        return AssistantTurn("help", msg, route, suggestions=b.chips, agents=["router", "briefing"])
