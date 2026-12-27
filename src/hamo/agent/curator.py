"""CuratorAgent — 후보 검색 → 점수·랭킹 → 플레이리스트 구성 → 최종 검증. LLM 을 쓰지 않는다.

입력은 확정된 RequestSpec 과 세션 캐시, 출력은 검증까지 끝난 결과 묶음(CuratorOutput)이다.
곡 ID·점수·길이·제약 판정은 모두 여기서 결정적으로 계산된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from hamo.agent.state import SessionState, Stage
from hamo.recommend.candidates import search_candidates
from hamo.recommend.data import DataSource, SparseArtistVecs, TagSpace, UserProfile
from hamo.recommend.playlist import build_playlist
from hamo.recommend.ranker import personal_weight, score_and_rank
from hamo.recommend.validator import validate_playlist
from hamo.schemas import CandidateSet, PlaylistResult, RankedCandidates, RequestSpec, Status, ValidationReport
from hamo.trace import Tracer


@dataclass
class DataBundle:
    catalog: pd.DataFrame
    prior: pd.DataFrame
    mu: float
    tags: TagSpace | None
    profile: UserProfile | None


@dataclass
class CuratorOutput:
    candidates: CandidateSet
    ranked: RankedCandidates
    rank_summary: dict
    result: PlaylistResult
    validation: ValidationReport
    durations: dict[str, int]
    fallbacks: list[str] = field(default_factory=list)


class CuratorAgent:
    name = "curator"

    def __init__(self, data: DataSource, settings: dict):
        self.data = data
        self.s = settings

    def load(self, state: SessionState) -> DataBundle:
        """DataUnavailableError / DataContractError 는 호출자가 처리한다 (임의 데이터로 대체 금지)."""
        return DataBundle(
            catalog=self.data.catalog(), prior=self.data.artist_prior(), mu=self.data.global_mu(),
            tags=self.data.tag_space(),
            profile=state.seed_profile or self.data.profile(state.user_id, None if state.as_of == "unspecified" else state.as_of),
        )

    def _fixed_w(self, state: SessionState | None = None) -> float | None:
        if state is not None and state.w_override is not None:      # 화면에서 사용자가 직접 정한 w
            return float(state.w_override)
        p = self.s["personal"]
        return float(p["fixed_w"]) if p.get("mode") == "fixed" else None

    def _artist_priority(self, b: DataBundle, state: SessionState | None = None) -> dict[str, float] | None:
        """후보 풀 상한용 개인 취향 점수 (모든 아티스트와의 cosine). 프로필을 쓸 수 없으면 None."""
        _, _, st = personal_weight(b.profile, b.tags, float(self.s["personal"]["k"]), self._fixed_w(state))
        if st != "ok" or not isinstance(b.tags.artist_vecs, SparseArtistVecs):
            return None
        return b.tags.artist_vecs.cosine_all(b.profile.profile_vec)

    def run(self, spec: RequestSpec, state: SessionState, rerun_from: Stage, b: DataBundle, tr: Tracer,
            request_id: str) -> CuratorOutput:
        s = self.s
        cache = state.cache
        exclude_tags = list(state.saved_settings.get("exclude_tags", []))
        reuse = rerun_from >= Stage.PLAYLIST and "ranked" in cache
        fallbacks: list[str] = []
        for _ in range(2):
            if not reuse:
                cands = search_candidates(spec, b.catalog, s["candidates"], s["tolerance_sec"],
                                          exclude_tags=exclude_tags, artist_priority=self._artist_priority(b, state))
                tr.log("candidates", agent=self.name, status=cands.status.value, n=len(cands.candidates),
                       rejected_counts=cands.rejected_counts, relaxations=cands.relaxations,
                       exclude_tags=exclude_tags, pool_duration_sec=sum(c.duration_sec for c in cands.candidates))
                ranked, rsum = score_and_rank(cands, b.catalog, b.prior, b.mu, b.profile, b.tags,
                                              float(s["personal"]["k"]), s["ranking"]["normalization"],
                                              s["config_version"], fixed_w=self._fixed_w(state))
                tr.log("rank", agent=self.name, **rsum, status=ranked.status.value, n=len(ranked.items),
                       top=[{k: getattr(x, k) for k in ("track_key", "artist_key", "S_raw", "P_raw", "M_raw", "S_norm",
                                                        "P_norm", "w", "R", "prior_support", "reason")}
                            for x in ranked.items[:20]])
            else:
                cands, ranked, rsum = cache["candidates"], cache["ranked"], cache["rank_summary"]
                tr.log("reuse", agent=self.name, reused=["candidates", "rank"],
                       from_request_version=spec.versions.request_version - 1)
            durations = {c.track_key: c.duration_sec for c in cands.candidates}
            result = build_playlist(ranked, spec, durations, s["tolerance_sec"], s["playlist"]["novelty_tolerance"],
                                    request_id, max_per_artist=s["playlist"].get("max_per_artist"))
            if reuse and result.status == Status.UNMET:
                tr.log("rerun_expand", agent=self.name, reason="playlist unmet with reused candidates → 검색부터 재실행")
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
        tr.log("playlist", agent=self.name, status=result.status.value, selected_ids=result.selected_ids,
               constraints=[c.model_dump() for c in result.constraints], relaxations=result.relaxations,
               novelty_target=result.novelty_target, novelty_actual=result.novelty_actual,
               novelty_unknown=result.novelty_unknown)
        report = validate_playlist(result, spec, b.catalog, s["tolerance_sec"])
        tr.log("validate", agent=self.name, ok=report.ok, errors=report.errors,
               checks=[c.model_dump() for c in report.checks])
        return CuratorOutput(cands, ranked, rsum, result, report, durations, fallbacks)
