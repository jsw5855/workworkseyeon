"""추천 흐름 조정자 (로드맵 §5, §8.2). 실제 일은 역할별 하위 에이전트가 한다.

RequestAgent(해석·병합) → CuratorAgent(후보·랭킹·구성·검증, LLM 없음) → ExplainerAgent(근거 설명) → trace
대화형 비서(의도 라우팅, 취향 요약, 기억, 선제 제안)는 hamo.agent.concierge.ConciergeAgent 가 이 흐름 위에 얹는다.

LLM 은 parse 와 설명 문장 다듬기에서만 쓰인다. 후보 ID·점수·길이·제약 판정은 전부 Python.
모든 단계는 Tracer(JSONL)에 기록된다. 폴백·미충족·실패는 응답의 status/fallbacks 로 드러낸다.
"""

from __future__ import annotations

import re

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
    # 4차 멀티턴: 해석·병합 안내 (조건 유지·취소·교체·피드백 반영, 템포 대체 등). 화면에 그대로 보여 줄 문장
    notes: list[str] = Field(default_factory=list)


def data_error_message(e: Exception) -> str:
    """사용자 문구: 어떤 파일이 문제인지(파일 이름만)와 다음 행동. PC 의 절대 경로는 넣지 않는다(trace 에만)."""
    names = sorted(set(re.findall(r"[\w.-]+\.(?:parquet|json|npz|csv)", str(e))))
    what = f"({', '.join(names)})" if names else ""
    return f"추천에 필요한 데이터 파일{what}을 읽지 못했어요(파일 없음 또는 손상). 관리자에게 알려 주세요."


_STAGE_KO = {"duration_missing": "길이 정보가 있는 곡", "excluded_artist": "빼 달라고 한 아티스트를 제외한 곡",
             "excluded_track": "빼 달라고 한 곡을 제외한 곡", "excluded_tag": "빼기로 한 장르를 제외한 곡",
             "purpose_known_artist": "아직 안 들어 본 아티스트의 곡", "purpose_not_known_track": "예전에 들어 본 곡",
             "purpose_non_seed": "요청한 아티스트와 비슷한 아티스트의 곡", "genre_mismatch": "요청한 장르의 곡",
             "mood_unknown": "분위기 정보가 있는 곡", "mood_mismatch": "요청한 분위기에 맞는 곡"}


def no_candidate_message(diag: dict) -> str:
    """후보가 0곡일 때 사용자 문구: 곡이 처음 0이 된 단계를 이유로 쓴다 (내부 단계 이름은 노출하지 않음)."""
    for st in (diag or {}).get("stages", []):
        if st.get("applied", True) and st.get("before", 0) > 0 and st.get("after", 1) == 0:
            what = _STAGE_KO.get(st.get("stage"), "조건에 맞는 곡")
            return f"지금 데이터에는 {what}이 없어 플레이리스트를 만들 수 없어요. 조건을 바꾸거나 줄여서 다시 요청해 주세요."
    return "조건에 맞는 곡이 데이터에 없어 플레이리스트를 만들 수 없어요. 조건을 바꿔 다시 요청해 주세요."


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
               tracer: Tracer | None = None, parsed_override=None, budget: CallBudget | None = None) -> AgentResponse:
        """parsed_override: 해석을 건너뛰고 이 ParsedRequest 로 진행 (기억 변경 뒤 같은 조건으로 다시 만들 때 등)."""
        s = self.settings
        tr = tracer or Tracer(self.trace_path)
        rid = tr.request_id
        # 한 턴의 LLM 호출 상한은 라우터·해석·설명 전체에 공통 (concierge 가 만든 예산을 넘겨받으면 그것을 쓴다)
        budget = budget if budget is not None else CallBudget(self.llm, s["max_llm_calls"])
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
            q = ("이번 대화에서 아직 만든 플레이리스트가 없어요(지난 대화의 추천은 여기서 볼 수 없어요). "
                 "어떤 상황에서 몇 분 들을지 알려 주세요.")
            tr.log("done", status="clarification", question=q, reason=f"{p.intent}_without_previous")
            return resp(status="clarification", parse_source=po.source, clarification_question=q)

        # 2) 데이터 + 병합
        try:
            b = self.curator.load(state)
        except (DataUnavailableError, DataContractError) as e:
            tr.log("data", error=str(e), error_type=type(e).__name__)
            tr.log("done", status="failed")
            return resp(status="failed", parse_source=po.source,
                        errors=[data_error_message(e)])
        mr: MergeResult = self.request.merge(p, state, b.catalog)
        spec = mr.spec
        notes = list(dict.fromkeys(list(po.notes) + list(mr.notes)))
        tr.log("merge", agent=self.request.name, spec=spec.model_dump(), changed_fields=mr.changed_fields,
               rerun_from=mr.rerun_from.name, unresolved_exclusions=mr.unresolved_exclusions,
               unresolved_seeds=mr.unresolved_seeds, defaulted_fields=spec.defaulted_fields,
               track_refs=list(p.track_refs), unresolved_refs=mr.unresolved_refs, feedback=p.feedback,
               feedback_scope=p.feedback_scope, clear_fields=list(p.clear_fields), notes=notes)
        if mr.clarification:
            # 결과가 지시 대상(첫 번째 곡 등)·모순 해석에 달려 있음 → 묻는다. state 는 바꾸지 않는다 (다시 보내도 한 번만 적용)
            tr.log("done", status="clarification", question=mr.clarification, reason="merge")
            return resp(status="clarification", parse_source=po.source, clarification_question=mr.clarification)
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

        # 3) 설명만 / 조건 변화 없는 '좋아요': 지난 근거·결과 재사용
        cache = state.cache
        # 곡 '좋아요'는 지금 목록을 바꾸지 않고, 이번 대화의 다음 재구성에서 그 곡을 유지하도록 조건에만 기록한다 (4.5차)
        pin_only = (set(mr.changed_fields) <= {"prefer"} and state.spec is not None
                    and (mr.spec.prefer_tags, mr.spec.prefer_artist_keys) == (state.spec.prefer_tags, state.spec.prefer_artist_keys))
        like_only = (p.feedback == "like" and pin_only and state.spec is not None and "result" in cache)
        if like_only:
            self._commit_feedback(state, mr, rid)
            state.spec = state.spec.model_copy(update={"prefer_track_keys": list(mr.spec.prefer_track_keys)})   # 그 곡 기록만
            tr.log("feedback", agent=self.request.name, entry=mr.feedback_entry, reused_trace_id=cache["result"].trace_id)
            tr.log("done", status=cache["status"], reason="feedback_only")
            return resp(status=cache["status"], parse_source=po.source, spec=state.spec, playlist=cache["result"],
                        validation=cache["validation"], tracks=cache["tracks"], rerun_from=Stage.EXPLAIN.name,
                        errors=errors, notes=notes)
        if mr.rerun_from == Stage.EXPLAIN:
            expl, info = self.explainer.explain(cache["evidence"], budget, self._llm_explain(use_llm_explain))
            tr.log("explain", agent=self.explainer.name, source=expl.source, **info,
                   reused_trace_id=cache["result"].trace_id)
            tr.log("done", status=cache["status"])
            return resp(status=cache["status"], parse_source=po.source, spec=state.spec, playlist=cache["result"],
                        validation=cache["validation"], explanation=expl, tracks=cache["tracks"],
                        rerun_from=mr.rerun_from.name, errors=errors, notes=notes)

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
            if spec.exclude_track_keys or spec.exclude_tags:
                msg += " 이번 대화에서 뺀 곡·장르도 제외한 결과예요. '이전 조건 전부 취소'라고 하면 처음 조건으로 다시 골라요."
            tr.log("done", status="unmet", reason=unmet_reason, purpose=spec.purpose)
            return resp(status="unmet", parse_source=po.source, spec=spec, playlist=cur.result, validation=cur.validation,
                        errors=errors + [msg], rerun_from=mr.rerun_from.name,
                        rejected_counts=cur.candidates.rejected_counts, notes=notes)
        if not cur.candidates.candidates and (spec.exclude_track_keys or spec.exclude_tags):
            # 이번 대화에서 뺀 곡·장르 때문에 후보가 0 → 실패로 위장하지 않고 이유와 대안을 알린다 (state 는 그대로)
            msg = ("이번 대화에서 뺀 곡·장르를 제외하니 지금 조건에 맞는 곡이 남지 않았어요. "
                   "조건을 바꾸거나 '이전 조건 전부 취소'라고 하면 처음 조건으로 다시 골라요.")
            tr.log("done", status="unmet", reason="session_exclusions_exhausted")
            return resp(status="unmet", parse_source=po.source, spec=spec, playlist=cur.result, validation=cur.validation,
                        errors=errors + [msg], rerun_from=mr.rerun_from.name,
                        rejected_counts=cur.candidates.rejected_counts, notes=notes)
        if not cur.candidates.candidates:
            # 후보 0곡 (목적·세션 제외 외의 이유) → 어느 조건에서 곡이 모두 빠졌는지 진단에서 찾아 쉬운 이유로 알린다
            msg = no_candidate_message(cur.candidates.diagnostics)
            tr.log("done", status="unmet", reason="no_candidates", user_message=msg)
            return resp(status="unmet", parse_source=po.source, spec=spec, playlist=cur.result, validation=cur.validation,
                        errors=errors + [msg], rerun_from=mr.rerun_from.name,
                        rejected_counts=cur.candidates.rejected_counts, notes=notes)
        if not cur.result.selected_ids and cur.candidates.candidates:
            # 후보는 있지만 길이·연속 금지 같은 조건 때문에 한 곡도 고르지 못함 → 실패로 끝내지 않고 이유를 알린다
            mins = round(sum(c.duration_sec for c in cur.candidates.candidates) / 60)
            msg = (f"조건에 맞는 후보가 {len(cur.candidates.candidates)}곡(약 {mins}분) 있지만 요청한 길이와 구성 조건을 "
                   "함께 맞추지 못했어요. 길이를 줄이거나 조건을 바꿔 다시 요청해 주세요.")
            tr.log("done", status="unmet", reason="no_track_selected")
            return resp(status="unmet", parse_source=po.source, spec=spec, playlist=cur.result, validation=cur.validation,
                        errors=errors + [msg], rerun_from=mr.rerun_from.name,
                        rejected_counts=cur.candidates.rejected_counts, notes=notes)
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
        self._commit_feedback(state, mr, rid)
        tr.log("done", status=status, fallbacks=fallbacks, llm_calls=budget.calls)
        return resp(status=status, parse_source=po.source, spec=spec, playlist=result, validation=cur.validation,
                    explanation=expl, tracks=tracks, rerun_from=mr.rerun_from.name, errors=errors,
                    rank_summary={k: v for k, v in cur.rank_summary.items()},
                    rejected_counts=cur.candidates.rejected_counts, notes=notes)

    @staticmethod
    def _commit_feedback(state: SessionState, mr: MergeResult, rid: str) -> None:
        """성공한 턴에서만 피드백 기록·취소를 반영한다 (실패·확인 질문 턴은 state 를 바꾸지 않음)."""
        kinds = set(mr.deactivate_feedback)
        if kinds:
            for e in state.feedback_log:
                scope = e.get("scope")
                kind = "artist" if scope == "artist" else ("tag" if scope == "genre" else "track")
                if e.get("feedback") == "dislike" and kind in kinds:
                    e["active"] = False
        if mr.feedback_entry is not None:
            state.feedback_log.append({"request_id": rid, **mr.feedback_entry})

    def _llm_explain(self, override: bool | None) -> bool:
        return self.settings["explain"]["llm_polish"] if override is None else override


RecommendationAgent = Agent
