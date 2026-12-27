"""ConciergeAgent — 비서형 진입점. 사용자 한 마디를 라우터가 분류하고 알맞은 하위 에이전트에 맡긴다.

    사용자 ─▶ RouterAgent ─┬─ music    ─▶ RecommendationAgent (RequestAgent → CuratorAgent → ExplainerAgent)
                           ├─ taste    ─▶ TasteAgent (취향 카드)
                           ├─ remember ─▶ MemoryAgent (선호 저장) ─▶ 플레이리스트가 있으면 같은 조건으로 다시 구성
                           ├─ forget   ─▶ MemoryAgent (삭제)
                           ├─ history  ─▶ 세션 스냅샷
                           └─ help     ─▶ BriefingAgent (인사·제안)
    화면 버튼(문장 없이)  ─▶ RadioAgent (곡 라디오·재생목록 추천곡·처음 고를 아티스트), 가중치 조절, 아티스트 빼기
    모든 응답에는 다음 행동 제안(칩)이 붙는다 (BriefingAgent).

하위 에이전트는 서로 직접 부르지 않고 Concierge 를 통해서만 이어진다. 모든 단계는 같은 trace 파일에 agent 이름과 함께 남는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from hamo.agent.briefing import BriefingAgent
from hamo.agent.llm import CallBudget, LLMClient, make_default_llm
from hamo.agent.memory import MemoryAgent, MemoryUpdate
from hamo.agent.orchestrator import DEFAULT_TRACE, Agent, AgentResponse, TrackView
from hamo.agent.radio import RadioAgent
from hamo.agent.router import Route, RouterAgent
from hamo.agent.state import SessionState
from hamo.agent.taste import TasteAgent, TasteCard
from hamo.config import PROJECT_ROOT
from hamo.recommend.data import DataContractError, DataSource, DataUnavailableError, UserProfile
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
    notice: str = ""                             # 화면에 꼭 보여 줄 안내 (예: 분위기를 알아듣지 못함)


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
        self.radio = RadioAgent(data, settings)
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
    NO_MOOD_NOTICE = ("말씀에서 상황이나 분위기를 알아듣지 못해서, 많은 사람이 오래 듣는 곡 위주로 골랐어요. "
                      "'잔잔하게', '신나게', '잠들기 전'처럼 말해 주시면 더 잘 맞출게요.")

    def _music(self, text, sess, route, tr, use_llm_explain) -> AssistantTurn:
        r = self.recommender.handle(text, sess.state, use_llm_explain, tracer=tr)
        t = self._playlist_turn(r, route, ["router", "request", "curator", "explainer"])
        spec = r.spec
        if t.kind == "playlist" and spec is not None and spec.context is None \
                and not any(v is not None for v in spec.mood.model_dump().values()):
            t.notice = self.NO_MOOD_NOTICE           # 조건 없이 인기·지속률 순으로만 고른 경우는 숨기지 않는다
            tr.log("notice", agent="concierge", kind="no_mood_understood")
        return t

    def _playlist_turn(self, r: AgentResponse, route: Route, agents: list[str]) -> AssistantTurn:
        if r.status == "clarification":
            return AssistantTurn("clarification", r.clarification_question or "조금 더 알려 주세요.", route, response=r,
                                 suggestions=self.briefing.greet().chips, agents=agents[:2])
        if r.status == "failed":
            msg = "플레이리스트를 만들지 못했어요. " + "; ".join(r.errors[:2])
            return AssistantTurn("error", msg, route, response=r, agents=agents)
        p = r.playlist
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
            t = self._rebuild(sess, route, tr, use_llm_explain, "(기억 변경 후 다시 구성)", ["router", "memory", "curator", "explainer"])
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

    # ------------------------------------------------------------------ 화면 버튼 (문장 없이 바로 부르는 기능)
    def _rebuild(self, sess, route, tr, use_llm_explain, note: str, agents: list[str]) -> AssistantTurn:
        """지난 요청과 같은 조건으로 후보부터 다시 구성 (저장 설정·가중치·취향이 바뀌었을 때)."""
        sess.state.cache = {}
        parsed = ParsedRequest(intent="modify_playlist", mood=Mood(**sess.state.spec.mood.model_dump()))
        r = self.recommender.handle(note, sess.state, use_llm_explain, tracer=tr, parsed_override=parsed)
        return self._playlist_turn(r, route, agents)

    def _button(self, sess: AssistantSession, fn, action: str) -> AssistantTurn | None:
        tr = Tracer(self.trace_path)
        route = Route("music", "ui", action)
        tr.log("route", agent="concierge", intent="music", source="ui", matched=action, text_chars=0)
        try:
            turn = fn(tr, route)
        except (DataUnavailableError, DataContractError) as e:
            tr.log("done", agent="concierge", status="failed", error=str(e))
            turn = AssistantTurn("error", f"데이터를 불러오지 못했어요: {e}", route)
        if turn is not None:
            sess.turns.append(turn)
        return turn

    def set_weight(self, sess: AssistantSession, w: float | None) -> AssistantTurn | None:
        """'오래 듣는 곡 ↔ 내 취향' 조절. w=0 이면 지속률만, 1 이면 취향만. 플레이리스트가 있으면 같은 조건으로 다시 구성."""
        sess.state.w_override = None if w is None else min(1.0, max(0.0, float(w)))
        if sess.state.spec is None:
            return None

        def run(tr, route):
            tr.log("weight", agent="concierge", w_override=sess.state.w_override)
            t = self._rebuild(sess, route, tr, False, "(가중치 조절 후 다시 구성)", ["curator"])
            if t.kind == "playlist":
                t.text = f"'내 취향' 비중 {round(sess.state.w_override * 100) if sess.state.w_override is not None else '기본'}%로 다시 골랐어요. " + t.text
            return t
        return self._button(sess, run, "set_weight")

    def exclude_artist(self, sess: AssistantSession, name: str, rebuild: bool = True) -> AssistantTurn:
        """곡 카드의 '이 아티스트 빼기'. 기억에 저장하고, rebuild 이고 플레이리스트가 있으면 다시 구성."""
        def run(tr, route):
            mem = self.memory.apply(sess.memory_id, MemoryUpdate(added={"exclude_artist_names": [name]}))
            sess.state.saved_settings = MemoryAgent.as_saved_settings(mem)
            tr.log("memory", agent="memory", added={"exclude_artist_names": [name]}, source="ui")
            msg = f"앞으로 {name}의 곡은 빼고 추천할게요."
            if sess.state.spec is None or not rebuild:
                return AssistantTurn("memory", msg, route, memory=MemoryAgent.describe(mem), agents=["memory"])
            t = self._rebuild(sess, route, tr, False, "(아티스트 제외 후 다시 구성)", ["memory", "curator"])
            t.text = msg + " " + t.text
            t.memory = MemoryAgent.describe(mem)
            return t
        return self._button(sess, run, "exclude_artist")

    def _exclusions(self, sess: AssistantSession) -> dict:
        ss = sess.state.saved_settings
        return {"exclude_tags": ss.get("exclude_tags", []), "exclude_artist_names": ss.get("exclude_artist_names", [])}

    def radio_from_track(self, sess: AssistantSession, track_key: str, n: int = 10) -> AssistantTurn:
        """곡 라디오: 이 곡과 비슷한 곡."""
        def run(tr, route):
            tracks, basis = self.radio.from_track(track_key, n=n, **self._exclusions(sess))
            tr.log("radio", agent="radio", seed=track_key, basis=basis, n=len(tracks),
                   selected_ids=[t.track_key for t in tracks])
            if not tracks:
                return AssistantTurn("error", "이 곡에서 시작할 비슷한 곡을 찾지 못했어요.", route, agents=["radio"])
            why = {"tag": "장르 태그가 비슷한 아티스트", "mood": "분위기(장르로 추정)가 가까운 곡",
                   "sustain": "오래 사랑받는 곡"}[basis]
            r = AgentResponse(request_id=tr.request_id, status="ok", tracks=tracks, trace_path=str(self.trace_path))
            return AssistantTurn("playlist", f"'{tracks[0].title}'에서 시작하는 라디오예요. {why} 위주로 {len(tracks) - 1}곡을 이었어요.",
                                 route, response=r, agents=["radio"])
        return self._button(sess, run, "radio")

    def suggest_for(self, sess: AssistantSession, track_keys: list[str], mood_center: dict | None = None,
                    n: int = 5) -> list[TrackView]:
        """재생목록 아래 추천곡: 담긴 곡의 아티스트와 비슷하고 (분위기 목록이면) 그 분위기에 가까운 곡."""
        cat = self.data.catalog()
        artists = list(cat.loc[cat["track_key"].isin(track_keys), "artist_key"].astype(str).unique())
        vec = self.radio.seed_vec(artists) if artists else None
        if vec is None:                     # 빈 목록: 내 취향 벡터에서 시작 (없으면 지속률 순)
            prof = sess.state.seed_profile or self.data.profile(sess.user_id)
            vec = None if prof is None else prof.profile_vec
        return self.radio.recommend(vec, n=n, mood_center=mood_center, mood_keep=0.15, exclude_track_keys=set(track_keys),
                                    exclude_artist_keys=set(artists), **self._exclusions(sess))

    def starter_artists(self) -> list[dict]:
        return self.radio.starter_artists()

    def seed_taste(self, sess: AssistantSession, artist_keys: list[str]) -> bool:
        """처음 온 사용자가 고른 아티스트로 임시 취향을 만든다. 만들 수 없으면 False."""
        tags = self.data.tag_space()
        vec = self.radio.seed_vec(artist_keys)
        if vec is None or tags is None:
            return False
        sess.state.seed_profile = UserProfile(
            user_id=sess.user_id, as_of=sess.state.as_of, n_valid_artist_days=len(artist_keys), profile_vec=vec,
            tag_vocab_version=tags.version, profile_version="seed_artists_v1", coverage=None)
        sess.state.profile_version = "seed_artists_v1"
        sess.state.cache = {}
        Tracer(self.trace_path).log("seed_taste", agent="radio", n_artists=len(artist_keys))
        return True
