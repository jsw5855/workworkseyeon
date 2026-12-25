"""결정적 추천 파이프라인 (로드맵 §5, §8.2).

parse → validate/merge → candidates → score/rank → build playlist → validate → explain → trace

LLM 은 parse 와 설명 문장 다듬기에서만 쓰인다. 후보 ID·점수·길이·제약 판정은 전부 Python.
모든 단계는 Tracer(JSONL)에 기록된다. 폴백·미충족·실패는 응답의 status/fallbacks 로 드러낸다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hamo.agent.llm import CallBudget, LLMClient
from hamo.agent.parser import parse_request
from hamo.agent.state import MergeResult, SessionState, Stage, validate_merge
from hamo.config import PROJECT_ROOT
from hamo.recommend.candidates import search_candidates
from hamo.recommend.data import DataContractError, DataSource, DataUnavailableError
from hamo.recommend.explain import build_evidence, explain
from hamo.recommend.playlist import build_playlist
from hamo.recommend.ranker import score_and_rank
from hamo.recommend.validator import validate_playlist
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
    trace_path: str


class Agent:
    def __init__(self, data: DataSource, settings: dict, llm: LLMClient | None,
                 trace_path: str | Path = DEFAULT_TRACE):
        self.data = data
        self.settings = settings
        self.llm = llm
        self.trace_path = Path(trace_path)

    def new_session(self, user_id: str, as_of: str | None = None, saved_settings: dict | None = None) -> SessionState:
        profile = self.data.profile(user_id, as_of)
        return SessionState(
            user_id=user_id, as_of=as_of or (profile.as_of if profile else "unspecified"),
            profile_version=profile.profile_version if profile else None,
            data_version=self.data.data_version, config_version=self.settings["config_version"],
            model_version=getattr(self.llm, "model", None), saved_settings=saved_settings or {},
        )

    # ------------------------------------------------------------------ main
    def handle(self, text: str, state: SessionState, use_llm_explain: bool | None = None) -> AgentResponse:
        s = self.settings
        tr = Tracer(self.trace_path)
        rid = tr.request_id
        budget = CallBudget(self.llm, s["max_llm_calls"])
        fallbacks: list[str] = []
        resp = lambda **kw: AgentResponse(request_id=rid, trace_path=str(self.trace_path),  # noqa: E731
                                          llm_calls=budget.calls, fallbacks=fallbacks, **kw)
        tr.log("input", user_id=state.user_id, as_of=state.as_of, request_version=state.request_version + 1,
               text_chars=len(text), text_preview=text[:80], llm_model=budget.model,
               data_version=state.data_version, config_version=state.config_version,
               profile_version=state.profile_version)

        # 1) parse
        po = parse_request(text, state.summary_for_llm(), budget, s, max_retry=s["parse_retry"])
        if po.source != "llm":
            fallbacks.append(f"parser:rule_fallback({po.fallback_reason})")
        tr.log("parse", source=po.source, attempts=po.attempts, errors=po.errors, fallback_reason=po.fallback_reason,
               parsed=po.parsed.model_dump(), llm_calls=list(budget.calls))
        p = po.parsed
        if p.requires_clarification:
            tr.log("done", status="clarification", question=p.clarification_question)
            return resp(status="clarification", parse_source=po.source, clarification_question=p.clarification_question)
        if p.intent in ("explain", "modify_playlist") and state.spec is None:
            q = "아직 만든 플레이리스트가 없어요. 어떤 상황에서 몇 분 들을지 알려 주세요."
            tr.log("done", status="clarification", question=q, reason=f"{p.intent}_without_previous")
            return resp(status="clarification", parse_source=po.source, clarification_question=q)

        # 2) data + merge
        try:
            catalog = self.data.catalog()
            prior = self.data.artist_prior()
            mu = self.data.global_mu()
            tags = self.data.tag_space()
            profile = self.data.profile(state.user_id, None if state.as_of == "unspecified" else state.as_of)
        except (DataUnavailableError, DataContractError) as e:
            tr.log("data", error=str(e), error_type=type(e).__name__)
            tr.log("done", status="failed")
            return resp(status="failed", parse_source=po.source, errors=[str(e)])
        mr: MergeResult = validate_merge(p, state, catalog, s["defaults"]["duration_min"], s["novelty_default"])
        spec = mr.spec
        tr.log("merge", spec=spec.model_dump(), changed_fields=mr.changed_fields, rerun_from=mr.rerun_from.name,
               unresolved_exclusions=mr.unresolved_exclusions, defaulted_fields=spec.defaulted_fields)
        errors: list[str] = []
        if mr.unresolved_exclusions:
            errors.append(f"카탈로그에서 찾지 못한 제외 아티스트(적용 안 됨): {mr.unresolved_exclusions}")

        # 3) explain-only: 지난 snapshot 의 근거만 다시 조회
        cache = state.cache
        if mr.rerun_from == Stage.EXPLAIN:
            ev = cache["evidence"]
            expl, info = explain(ev, budget, s["llm"]["max_tokens_explain"], self._llm_explain(use_llm_explain))
            tr.log("explain", source=expl.source, **info, reused_trace_id=cache["result"].trace_id)
            tr.log("done", status=cache["status"])
            return resp(status=cache["status"], parse_source=po.source, spec=state.spec, playlist=cache["result"],
                        validation=cache["validation"], explanation=expl, tracks=cache["tracks"],
                        rerun_from=mr.rerun_from.name, errors=errors)

        # 4) candidates / rank (변경 필드에 따라 재사용)
        reuse = mr.rerun_from >= Stage.PLAYLIST and "ranked" in cache
        for attempt in range(2):
            if not reuse:
                cands = search_candidates(spec, catalog, s["candidates"], s["tolerance_sec"])
                tr.log("candidates", status=cands.status.value, n=len(cands.candidates),
                       rejected_counts=cands.rejected_counts, relaxations=cands.relaxations,
                       pool_duration_sec=sum(c.duration_sec for c in cands.candidates))
                ranked, rsum = score_and_rank(cands, catalog, prior, mu, profile, tags, float(s["personal"]["k"]),
                                              s["ranking"]["normalization"], s["config_version"])
                tr.log("rank", **rsum, status=ranked.status.value, n=len(ranked.items),
                       top=[{k: getattr(x, k) for k in ("track_key", "artist_key", "S_raw", "P_raw", "M_raw", "S_norm",
                                                        "P_norm", "w", "R", "prior_support", "reason")}
                            for x in ranked.items[:20]])
            else:
                cands, ranked, rsum = cache["candidates"], cache["ranked"], cache["rank_summary"]
                tr.log("reuse", reused=["candidates", "rank"], from_request_version=spec.versions.request_version - 1)
            durations = {c.track_key: c.duration_sec for c in cands.candidates}
            result = build_playlist(ranked, spec, durations, s["tolerance_sec"], s["playlist"]["novelty_tolerance"], rid)
            if reuse and result.status == Status.UNMET:
                tr.log("rerun_expand", reason="playlist unmet with reused candidates → 검색부터 재실행")
                reuse = False
                continue
            break
        if cands.relaxations:
            fallbacks.append("candidates:relaxed")
        if rsum["personal_status"] != "ok":
            fallbacks.append(f"personal:{rsum['personal_status']}(전체 기반)")
        by_id = {x.track_key: x for x in ranked.items}
        n_unobs = sum(by_id[t].prior_support["status"] == "unobserved" for t in result.selected_ids)
        if n_unobs:
            fallbacks.append(f"prior:unobserved x{n_unobs}(선택곡, μ 사용)")
        tr.log("playlist", status=result.status.value, selected_ids=result.selected_ids,
               constraints=[c.model_dump() for c in result.constraints], relaxations=result.relaxations,
               novelty_target=result.novelty_target, novelty_actual=result.novelty_actual,
               novelty_unknown=result.novelty_unknown)

        # 5) final validation — 통과 전에는 성공 처리하지 않는다
        report = validate_playlist(result, spec, catalog, s["tolerance_sec"])
        tr.log("validate", ok=report.ok, errors=report.errors, checks=[c.model_dump() for c in report.checks])
        if not report.ok:
            tr.log("done", status="failed")
            return resp(status="failed", parse_source=po.source, spec=spec, validation=report,
                        errors=errors + report.errors, rerun_from=mr.rerun_from.name)

        # 6) explain
        ev = build_evidence(result, ranked, spec, catalog, mu, rsum, fallbacks, s["min_support_display"],
                            s["explain"]["max_tracks_listed"])
        expl, info = explain(ev, budget, s["llm"]["max_tokens_explain"], self._llm_explain(use_llm_explain))
        if expl.source == "template" and info.get("polish_attempted"):
            fallbacks.append("explain:template")
        tr.log("explain", source=expl.source, **info)

        status = ("unmet" if result.status == Status.UNMET else "fallback" if fallbacks else "ok")
        cat = catalog.drop_duplicates("track_key", keep=False).set_index("track_key")
        tracks = [TrackView(track_key=t, title=str(cat.loc[t, "title"]), artist_name=str(cat.loc[t, "artist_name"]),
                            duration_sec=durations[t], R=round(by_id[t].R, 4), S_norm=round(by_id[t].S_norm, 4),
                            P_norm=None if by_id[t].P_norm is None else round(by_id[t].P_norm, 4), w=round(by_id[t].w, 4),
                            prior_status=by_id[t].prior_support["status"], is_new_track=by_id[t].is_new_track)
                  for t in result.selected_ids]

        state.spec = spec
        state.request_version = spec.versions.request_version
        state.cache = {"candidates": cands, "ranked": ranked, "rank_summary": rsum, "result": result,
                       "validation": report, "evidence": ev, "tracks": tracks, "status": status}
        state.snapshots.append({"request_id": rid, "spec": spec.model_dump(), "result": result.model_dump(),
                                "explanation": expl.model_dump(), "status": status})
        tr.log("done", status=status, fallbacks=fallbacks, llm_calls=budget.calls)
        return resp(status=status, parse_source=po.source, spec=spec, playlist=result, validation=report,
                    explanation=expl, tracks=tracks, rerun_from=mr.rerun_from.name, errors=errors)

    def _llm_explain(self, override: bool | None) -> bool:
        return self.settings["explain"]["llm_polish"] if override is None else override
