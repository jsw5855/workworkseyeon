"""추천 흐름 조정자 (로드맵 §5, §8.2). 실제 일은 역할별 하위 에이전트가 한다.

RequestAgent(해석·병합) → CuratorAgent(후보·랭킹·구성·검증, LLM 없음) → ExplainerAgent(근거 설명) → trace
대화형 비서(의도 라우팅, 취향 요약, 기억, 선제 제안)는 hamo.agent.concierge.ConciergeAgent 가 이 흐름 위에 얹는다.

LLM 은 parse 와 설명 문장 다듬기에서만 쓰인다. 후보 ID·점수·길이·제약 판정은 전부 Python.
모든 단계는 Tracer(JSONL)에 기록된다. 폴백·미충족·실패는 응답의 status/fallbacks 로 드러낸다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hamo.agent.curator import CuratorAgent
from hamo.agent.llm import CallBudget, LLMClient
from hamo.agent.parser import ParseOutcome
from hamo.agent.roles import ExplainerAgent, RequestAgent
from hamo.agent.state import MergeResult, SessionState, Stage
from hamo.config import PROJECT_ROOT
from hamo.recommend.data import DataContractError, DataSource, DataUnavailableError
from hamo.schemas import Explanation, PlaylistResult, RequestSpec, Status, ValidationReport
from hamo.trace import Tracer

DEFAULT_TRACE = PROJECT_ROOT / "runs" / "agent_trace.jsonl"


class TrackView(BaseModel):
    track_key: str
    title: str
    artist_name: str
    duration_sec: int
    R: float
    S_norm: float
    P_norm: float | None
    w: float
    prior_status: str
    is_new_track: bool | None
    artist_key: str | None = None
    prior_n: int | None = None
    tag_overlap: list[str] = Field(default_factory=list)
    is_new_artist: bool | None = None


class AgentResponse(BaseModel):
    request_id: str
    status: Literal["ok", "fallback", "unmet", "failed", "clarification"]
    parse_source: str | None = None
    fallbacks: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    spec: RequestSpec | None = None
    playlist: PlaylistResult | None = None
    validation: ValidationReport | None = None
    explanation: Explanation | None = None
    tracks: list[TrackView] = Field(default_factory=list)
    rerun_from: str | None = None
    llm_calls: list[dict] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    rank_summary: dict = Field(default_factory=dict)
    rejected_counts: dict = Field(default_factory=dict)
    trace_path: str


class Agent:
    """추천 흐름 (RecommendationAgent). role_llms 로 역할별 모델 클라이언트를 줄 수 있다: {"request": ..., "explainer": ...}."""

    def __init__(self, data: DataSource, settings: dict, llm: LLMClient | None,
                 trace_path: str | Path = DEFAULT_TRACE, role_llms: dict[str, LLMClient | None] | None = None):
        self.data = data
        self.settings = settings
        self.llm = llm
        self.trace_path = Path(trace_path)
        role_llms = role_llms or {}
        self.request = RequestAgent(settings, role_llms.get("request"))
        self.curator = CuratorAgent(data, settings)
        self.explainer = ExplainerAgent(settings, role_llms.get("explainer"))

    def new_session(self, user_id: str, as_of: str | None = None, saved_settings: dict | None = None) -> SessionState:
        profile = self.data.profile(user_id, as_of)
        return SessionState(
            user_id=user_id, as_of=as_of or (profile.as_of if profile else "unspecified"),
            profile_version=profile.profile_version if profile else None,
            data_version=self.data.data_version, config_version=self.settings["config_version"],
            model_version=getattr(self.llm, "model", None), saved_settings=saved_settings or {},
        )

    # ------------------------------------------------------------------ main
    def handle(self, text: str, state: SessionState, use_llm_explain: bool | None = None,
               tracer: Tracer | None = None, parsed_override=None) -> AgentResponse:
        """parsed_override: 해석을 건너뛰고 이 ParsedRequest 로 진행 (기억 변경 뒤 같은 조건으로 다시 만들 때 등)."""
        s = self.settings
        tr = tracer or Tracer(self.trace_path)
        rid = tr.request_id
        budget = CallBudget(self.llm, s["max_llm_calls"])
        fallbacks: list[str] = []
        resp = lambda **kw: AgentResponse(request_id=rid, trace_path=str(self.trace_path),  # noqa: E731
                                          llm_calls=budget.calls, fallbacks=fallbacks, **kw)
        tr.log("input", user_id=state.user_id, as_of=state.as_of, request_version=state.request_version + 1,
               text_chars=len(text), text_preview=text[:80], llm_model=budget.model,
               data_version=state.data_version, config_version=state.config_version,
               profile_version=state.profile_version)

        # 1) RequestAgent: 해석
        if parsed_override is not None:
            po = ParseOutcome(parsed=parsed_override, source="session")
        else:
            po = self.request.parse(text, state, budget)
        if po.source not in ("llm", "session"):
            fallbacks.append(f"parser:rule_fallback({po.fallback_reason})")
        tr.log("parse", agent=self.request.name, source=po.source, attempts=po.attempts, errors=po.errors,
               fallback_reason=po.fallback_reason, parsed=po.parsed.model_dump(), llm_calls=list(budget.calls))
        p = po.parsed
        if p.requires_clarification:
            tr.log("done", status="clarification", question=p.clarification_question)
            return resp(status="clarification", parse_source=po.source, clarification_question=p.clarification_question)
        if p.intent in ("explain", "modify_playlist") and state.spec is None:
            q = "아직 만든 플레이리스트가 없어요. 어떤 상황에서 몇 분 들을지 알려 주세요."
            tr.log("done", status="clarification", question=q, reason=f"{p.intent}_without_previous")
            return resp(status="clarification", parse_source=po.source, clarification_question=q)

        # 2) 데이터 + 병합
        try:
            b = self.curator.load(state)
        except (DataUnavailableError, DataContractError) as e:
            tr.log("data", error=str(e), error_type=type(e).__name__)
            tr.log("done", status="failed")
            return resp(status="failed", parse_source=po.source, errors=[str(e)])
        mr: MergeResult = self.request.merge(p, state, b.catalog)
        spec = mr.spec
        tr.log("merge", agent=self.request.name, spec=spec.model_dump(), changed_fields=mr.changed_fields,
               rerun_from=mr.rerun_from.name, unresolved_exclusions=mr.unresolved_exclusions,
               unresolved_seeds=mr.unresolved_seeds, defaulted_fields=spec.defaulted_fields)
        errors: list[str] = []
        if mr.unresolved_exclusions:
            errors.append(f"카탈로그에서 찾지 못한 제외 아티스트(적용 안 됨): {mr.unresolved_exclusions}")
        if mr.unresolved_seeds:
            # 장르 이름은 병합 단계에서 장르 요청(genre_focus)으로 옮겨진다. 여기 남은 이름 중 태그 어휘와 같은 것은
            # 오류로 보이지 않게 trace 에만 남긴다 (예: 카탈로그 태그엔 없고 어휘에만 있는 태그)
            vocab = {t.lower() for t in (b.tags.vocab if b.tags else [])}
            tag_like = [n for n in mr.unresolved_seeds if n.strip().lower() in vocab]
            missing = [n for n in mr.unresolved_seeds if n not in tag_like]
            if tag_like:
                tr.log("merge_note", note="seed_is_tag_not_artist", names=tag_like)
            if missing:
                errors.append(f"카탈로그에서 찾지 못한 중심 아티스트(적용 안 됨): {missing}")

        # 3) 설명만: 지난 근거 재사용
        cache = state.cache
        if mr.rerun_from == Stage.EXPLAIN:
            expl, info = self.explainer.explain(cache["evidence"], budget, self._llm_explain(use_llm_explain))
            tr.log("explain", agent=self.explainer.name, source=expl.source, **info,
                   reused_trace_id=cache["result"].trace_id)
            tr.log("done", status=cache["status"])
            return resp(status=cache["status"], parse_source=po.source, spec=state.spec, playlist=cache["result"],
                        validation=cache["validation"], explanation=expl, tracks=cache["tracks"],
                        rerun_from=mr.rerun_from.name, errors=errors)

        # 4) CuratorAgent: 후보·랭킹·구성·검증
        cur = self.curator.run(spec, state, mr.rerun_from, b, tr, rid)
        fallbacks.extend(cur.fallbacks)
        unmet_reason = (cur.candidates.diagnostics.get("purpose") or {}).get("unmet_reason")
        if not cur.candidates.candidates and unmet_reason:
            # 목적 자체를 충족할 후보가 없음 (예: 들은 기록 없는 사용자의 '다시 듣기') → 실패가 아니라 미충족으로 정직하게 알린다
            gname = ", ".join(spec.genre_names) or "요청한"
            if unmet_reason.startswith("genre_unavailable"):
                msg = f"'{gname}' 장르 정보가 지금 데이터에 없어 장르 추천을 만들 수 없어요. 다른 장르나 평소 추천은 할 수 있어요."
            elif unmet_reason.startswith("genre_no_tracks"):
                msg = f"'{gname}' 장르에서 다른 조건(분위기·제외)까지 맞는 곡이 없어요. 조건을 줄여 다시 요청해 주세요."
            else:
                msg = {"replay": "아직 들은 기록이 없어 '다시 듣기' 플레이리스트를 만들 수 없어요. 평소 추천이나 새로운 음악 추천은 할 수 있어요."
                       }.get(spec.purpose, "요청한 목적에 맞는 후보 곡이 없어요.")
            tr.log("done", status="unmet", reason=unmet_reason, purpose=spec.purpose)
            return resp(status="unmet", parse_source=po.source, spec=spec, playlist=cur.result, validation=cur.validation,
                        errors=errors + [msg], rerun_from=mr.rerun_from.name,
                        rejected_counts=cur.candidates.rejected_counts)
        if not cur.validation.ok:      # 검증 통과 전에는 성공 처리하지 않는다
            tr.log("done", status="failed")
            return resp(status="failed", parse_source=po.source, spec=spec, validation=cur.validation,
                        errors=errors + cur.validation.errors, rerun_from=mr.rerun_from.name)

        # 5) ExplainerAgent
        ev = self.explainer.evidence(cur, spec, b.catalog, b.mu, fallbacks)
        expl, info = self.explainer.explain(ev, budget, self._llm_explain(use_llm_explain))
        if expl.source == "template" and info.get("polish_attempted"):
            fallbacks.append("explain:template")
        tr.log("explain", agent=self.explainer.name, source=expl.source, **info)

        result, ranked = cur.result, cur.ranked
        status = ("unmet" if result.status == Status.UNMET else "fallback" if fallbacks else "ok")
        cat = b.catalog[b.catalog["track_key"].isin(result.selected_ids)].drop_duplicates("track_key", keep=False)
        cat = cat.set_index("track_key")
        by_id = {x.track_key: x for x in ranked.items}
        tracks = [TrackView(track_key=t, title=str(cat.loc[t, "title"]), artist_name=str(cat.loc[t, "artist_name"]),
                            duration_sec=cur.durations[t], R=round(by_id[t].R, 4), S_norm=round(by_id[t].S_norm, 4),
                            P_norm=None if by_id[t].P_norm is None else round(by_id[t].P_norm, 4), w=round(by_id[t].w, 4),
                            prior_status=by_id[t].prior_support["status"], is_new_track=by_id[t].is_new_track,
                            artist_key=by_id[t].artist_key, prior_n=by_id[t].prior_support["n"],
                            tag_overlap=list(by_id[t].tag_overlap or []), is_new_artist=by_id[t].is_new_artist)
                  for t in result.selected_ids]

        state.spec = spec
        state.request_version = spec.versions.request_version
        state.cache = {"candidates": cur.candidates, "ranked": ranked, "rank_summary": cur.rank_summary,
                       "result": result, "validation": cur.validation, "evidence": ev, "tracks": tracks,
                       "status": status}
        state.snapshots.append({"request_id": rid, "spec": spec.model_dump(), "result": result.model_dump(),
                                "explanation": expl.model_dump(), "status": status,
                                "tracks": [t.model_dump() for t in tracks]})
        tr.log("done", status=status, fallbacks=fallbacks, llm_calls=budget.calls)
        return resp(status=status, parse_source=po.source, spec=spec, playlist=result, validation=cur.validation,
                    explanation=expl, tracks=tracks, rerun_from=mr.rerun_from.name, errors=errors,
                    rank_summary={k: v for k, v in cur.rank_summary.items()},
                    rejected_counts=cur.candidates.rejected_counts)

    def _llm_explain(self, override: bool | None) -> bool:
        return self.settings["explain"]["llm_polish"] if override is None else override


RecommendationAgent = Agent
