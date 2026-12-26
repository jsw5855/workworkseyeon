"""CuratorAgent — 후보 검색 → 점수·랭킹 → 플레이리스트 구성 → 최종 검증. LLM 을 쓰지 않는다.

입력은 확정된 RequestSpec 과 세션 캐시, 출력은 검증까지 끝난 결과 묶음(CuratorOutput)이다.
곡 ID·점수·길이·제약 판정은 모두 여기서 결정적으로 계산된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hamo.agent.state import SessionState, Stage, resolve_artist_names
from hamo.recommend.candidates import search_candidates
from hamo.recommend.data import DataSource, SparseArtistVecs, TagSpace, UserProfile
from hamo.recommend.playlist import build_playlist
from hamo.recommend.ranker import personal_weight, score_and_rank
from hamo.recommend.validator import validate_playlist
from hamo.schemas import CandidateSet, PlaylistResult, RankedCandidates, RequestSpec, Status, ValidationReport
from hamo.trace import Tracer


def min_share_merge(items: list, is_target, share: float) -> list:
    """앞 p곡 중 목표 묶음이 최소 round(share·p) 곡이 되도록 섞는다. 할당량이 찬 뒤에는 원래 순서(R)를 따른다.
    → 목표 곡은 위로만 움직이고(원래 더 위에 있던 목표 곡을 밀어내지 않음), 곡을 빼거나 새로 만들지 않는다."""
    tg = [(k, x) for k, x in enumerate(items) if is_target(x)]
    ot = [(k, x) for k, x in enumerate(items) if not is_target(x)]
    out, i, j = [], 0, 0
    while i < len(tg) or j < len(ot):
        need = i < int(share * (len(out) + 1) + 0.5)
        if i < len(tg) and (need or j >= len(ot) or tg[i][0] < ot[j][0]):
            out.append(tg[i][1]); i += 1
        else:
            out.append(ot[j][1]); j += 1
    return out


def pool_min_all(cands: CandidateSet) -> int:
    """후보 전체 길이(분)."""
    return round(sum(c.duration_sec for c in cands.candidates) / 60)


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
    purpose_notes: list[str] = field(default_factory=list)   # 사용자에게 보여 줄 목적·조건 안내 (통계 용어 없이)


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
            profile=self.data.profile(state.user_id, None if state.as_of == "unspecified" else state.as_of),
        )

    def _fixed_w(self) -> float | None:
        p = self.s["personal"]
        return float(p["fixed_w"]) if p.get("mode") == "fixed" else None

    def _confidence(self) -> dict | None:
        """personal.mode: confidence 일 때만 신뢰도 가중치 설정 (기본 fixed 이면 None)."""
        p = self.s["personal"]
        return p.get("confidence") if p.get("mode") == "confidence" else None

    def _purpose_cfg(self, spec: RequestSpec) -> dict:
        return dict(self.s.get("purposes", {}).get(spec.purpose) or {})

    def _effective_spec(self, spec: RequestSpec) -> tuple[RequestSpec, dict]:
        """목적별 신규 비율: 사용자가 novelty 를 직접 말하지 않았을 때만 목적 값으로 바꾼다 (everyday 는 그대로)."""
        pc = self._purpose_cfg(spec)
        info = {"purpose": spec.purpose, "novelty_overridden": False}
        if pc.get("novelty") is not None and "novelty" in spec.defaulted_fields:
            info.update(novelty_overridden=True, novelty_from=spec.novelty, novelty_to=float(pc["novelty"]))
            spec = spec.model_copy(update={"novelty": float(pc["novelty"])})
        return spec, info

    def _priority_rules(self, spec: RequestSpec) -> tuple[set[str], str]:
        """조건 우선순위(configs/agent.yaml purposes 주석): 사용자가 명시한 중심 아티스트는 일반 다양성 기본값(아티스트당 곡 수·
        연속 금지)보다 우선하고, 사용자가 신규 비율을 말하지 않았으면 목적에 따라 기본 신규 비율을 좇지 않는다."""
        pc = self._purpose_cfg(spec)
        exempt = set(spec.seed_artist_keys) if spec.purpose == "artist_focus" and pc.get("exempt_seed_diversity") else set()
        nov_mode = "off" if pc.get("novelty_default") == "off" and "novelty" in spec.defaulted_fields else "target"
        return exempt, nov_mode

    # ------------------------------------------------------------------ 4.5차: 긍정 선호
    def _preferences(self, spec: RequestSpec, state: SessionState, b: DataBundle) -> dict:
        """이번 대화 선호(spec.prefer_*)와 장기 선호(saved like_genres/like_artist_names)를 카탈로그 근거로 확정한다.
        우선순위: 제외 조건 > 명시 현재 요청(장르·아티스트 중심·다시 듣기 등) > 이번 대화 선호 > 장기 선호. 곡 좋아요는 그 곡만."""
        cfg = self.s.get("preferences", {}) or {}
        excl_tags = set(state.saved_settings.get("exclude_tags", [])) | set(spec.exclude_tags)
        excl_artists = set(spec.exclude_artist_keys)
        out = {"session": {"tags": set(spec.prefer_tags) - excl_tags, "artists": set(spec.prefer_artist_keys) - excl_artists,
                           "labels": list(spec.prefer_labels)},
               "persistent": {"tags": set(), "artists": set(), "labels": [], "skipped": None},
               "tracks": set(spec.prefer_track_keys) - set(spec.exclude_track_keys)}
        saved = state.saved_settings
        if saved.get("like_genres") or saved.get("like_artist_names"):
            explicit = spec.genre_tags or spec.seed_artist_keys or spec.purpose not in cfg.get("apply_persistent_to", ["everyday", "discovery"])
            if explicit:
                out["persistent"]["skipped"] = "explicit_request"
            else:
                tags: set[str] = set()
                if saved.get("like_genres") and "tags" in b.catalog.columns:
                    from hamo.recommend.genre import catalog_tags, resolve
                    tags = set(resolve(saved["like_genres"], self.s.get("genres", []), catalog_tags(b.catalog))[0])
                arts, _ = resolve_artist_names(list(saved.get("like_artist_names", [])), b.catalog)
                out["persistent"] = {"tags": tags - excl_tags, "artists": set(arts) - excl_artists,
                                     "labels": list(saved.get("like_genres", [])) + list(saved.get("like_artist_names", [])),
                                     "skipped": None}
        return out

    def _priority_with_preferences(self, b: DataBundle, pref: dict) -> dict[str, float] | None:
        """후보 생성 보완: 직접 좋아한다고 한 아티스트만 풀 상한에서 잘리지 않게 우선순위를 올린다.
        장르 선호는 후보 풀을 바꾸지 않는다 — 장르 아티스트 전체를 올리면 데모에서 풀 4000곡 중 1536곡이 바뀌고
        백분위 R 이 거의 전부 바뀌는 것을 확인했다(과한 영향). 장르는 기존 풀 안에서만 제한적으로 재랭킹한다."""
        ap = self._artist_priority(b)
        arts = pref["session"]["artists"] | pref["persistent"]["artists"]
        if not arts:
            return ap
        ap = dict(ap or {})
        for a in arts:
            ap[a] = max(float(ap.get(a, -1.0)), 1.0)
        return ap

    def _preference_mix(self, ranked: RankedCandidates, pref: dict, b: DataBundle) -> tuple[RankedCandidates, dict]:
        """제한적 재랭킹: 좋아한 곡은 맨 앞, 그다음 앞 p곡 중 round(share·p) 곡을 선호 곡으로 채운다.
        각 묶음 안은 기존 R 순서 그대로, 곡을 빼거나 새로 만들지 않는다. share 는 고정 가안(최적화 안 함)."""
        cfg = self.s.get("preferences", {}) or {}
        sess, pers = pref["session"], pref["persistent"]
        share = max(float(cfg.get("session_share", 0.5)) if (sess["tags"] or sess["artists"]) else 0.0,
                    float(cfg.get("persistent_share", 0.3)) if (pers["tags"] or pers["artists"]) else 0.0)
        tags = sess["tags"] | pers["tags"]
        arts = sess["artists"] | pers["artists"]
        pins = pref["tracks"]
        info = {"share": share, "n_pool": len(ranked.items), "applied": False}
        if not (share or pins) or not ranked.items:
            return ranked, info
        cat_tags = b.catalog.drop_duplicates("track_key").set_index("track_key")["tags"] if "tags" in b.catalog.columns else None

        def is_pref(x) -> bool:
            if x.artist_key in arts:
                return True
            tg = cat_tags.get(x.track_key) if cat_tags is not None else None
            return bool(tags) and tg is not None and not isinstance(tg, float) and bool(tags & {str(y).lower() for y in tg})
        pinned = [x for x in ranked.items if x.track_key in pins]
        rest = [x for x in ranked.items if x.track_key not in pins]
        pf = [x for x in rest if is_pref(x)] if share else []
        out = min_share_merge(rest, is_pref, share) if share else rest
        items = pinned + out
        top = items[:10]
        info.update(applied=True, n_pinned=len(pinned), n_pref_pool=len(pf),
                    top10_pref_share=(sum(is_pref(x) for x in top) / len(top)) if top else None)
        return RankedCandidates(status=ranked.status, items=items, config_version=ranked.config_version), info

    def _purpose_notes(self, spec: RequestSpec, b: DataBundle, cands: CandidateSet, ranked: RankedCandidates,
                       result: PlaylistResult, exempt: set[str], nov_mode: str) -> list[str]:
        """화면용 안내. 내부 통계량 대신 무엇을 기준으로 골랐고 무엇을 못 맞췄는지만 쉽게 쓴다."""
        notes: list[str] = []
        names = b.catalog.drop_duplicates("artist_key").set_index("artist_key")["artist_name"]
        sel = set(result.selected_ids)
        applied = (cands.diagnostics.get("purpose") or {}).get("applied", [])
        short = result.status == Status.UNMET and bool(result.selected_ids)
        pool_min = round(sum(x.duration_sec for x in cands.candidates) / 60)
        if spec.purpose == "discovery":
            if "exclude_known_artists" in applied:
                notes.append("이미 들어 본 아티스트는 빼고 새로운 곡으로 골랐어요.")
            else:
                notes.append("들은 기록이 없어 이미 들어 본 곡인지 확인하지 못했어요. 전체 청취자 기준으로 골랐어요.")
        elif spec.purpose == "replay":
            notes.append("예전에 들어 본 곡 중에서 골랐어요.")
            if short:
                notes.append(f"들어 본 곡 중 조건에 맞는 곡이 {len(cands.candidates)}곡(약 {pool_min}분)뿐이라 "
                             "요청한 길이를 다 채우지 못했어요.")
        elif spec.purpose == "artist_focus":
            seed_names = ", ".join(str(names.get(a, a)) for a in spec.seed_artist_keys)
            n_seed_pool = sum(c.artist_key in set(spec.seed_artist_keys) for c in cands.candidates)
            n_seed_sel = sum(x.artist_key in set(spec.seed_artist_keys) for x in ranked.items if x.track_key in sel)
            notes.append(f"{seed_names} 중심으로, 비슷한 분위기의 아티스트 곡을 섞었어요.")
            if exempt:
                notes.append("요청하신 아티스트라 같은 아티스트 곡이 이어지거나 여러 곡 들어갈 수 있어요.")
            if n_seed_pool and n_seed_sel >= n_seed_pool:
                notes.append(f"{seed_names}의 곡이 {n_seed_pool}곡뿐이라 나머지는 비슷한 아티스트로 채웠어요.")
        target_min = round(spec.duration_sec / 60)
        if (result.status == Status.UNMET and result.selected_ids and pool_min_all(cands) < target_min
                and spec.purpose != "replay" and not spec.genre_tags):      # 다시 듣기·장르는 각자 안내가 있음
            notes.append(f"조건에 맞는 곡이 모두 합쳐 약 {pool_min_all(cands)}분이라 요청한 길이({target_min}분)를 다 채우지 못했어요.")
        if spec.genre_names and spec.genre_tags:
            notes.append(f"요청하신 장르({', '.join(spec.genre_names)})로 고른 곡이에요. 장르는 곡이 아니라 아티스트 태그 기준이에요.")
            if result.status == Status.UNMET:
                mins = round(sum(c.duration_sec for c in cands.candidates) / 60)
                notes.append(f"이 장르 곡이 {len(cands.candidates)}곡(약 {mins}분)뿐이라 요청한 길이를 다 채우지 못했어요.")
        return notes

    @staticmethod
    def _preference_notes(pref: dict, info: dict, ranked: RankedCandidates, result: PlaylistResult) -> list[str]:
        """선호 반영 안내 (통계 용어 없이, 실제로 한 일만)."""
        notes: list[str] = []
        sel = set(result.selected_ids)
        if pref["tracks"] & sel:
            notes.append("좋아한다고 하신 곡은 그대로 넣었어요.")
        if pref["session"]["labels"]:
            what = ", ".join(pref["session"]["labels"][:3])
            notes.append(f"이번 대화에서 말씀하신 {what} 쪽 곡을 앞쪽에 더 넣었어요." if info.get("n_pref_pool")
                         else f"{what} 쪽 곡이 지금 조건에는 없어 더 넣지 못했어요.")
        p = pref["persistent"]
        if p["labels"] and p["skipped"] == "explicit_request":
            notes.append("이번에는 직접 요청하신 조건을 따르느라 기억해 둔 좋아하는 취향은 섞지 않았어요.")
        elif p["labels"] and not pref["session"]["labels"]:
            what = ", ".join(p["labels"][:3])
            notes.append(f"기억해 둔 좋아하는 {what} 곡을 일부 앞쪽에 섞었어요." if info.get("n_pref_pool")
                         else f"기억해 둔 좋아하는 {what} 곡이 지금 조건에는 없어 섞지 못했어요.")
        return notes

    def _max_per_artist(self, spec: RequestSpec):
        v = self._purpose_cfg(spec).get("max_per_artist")
        return v if v is not None else self.s["playlist"].get("max_per_artist")

    def _seed_similarity(self, spec: RequestSpec, b: DataBundle) -> dict[str, float] | None:
        """artist_focus: 중심 아티스트 태그 벡터 평균과 모든 아티스트의 cosine (태그 없으면 None → 중심 아티스트만)."""
        if spec.purpose != "artist_focus" or not spec.seed_artist_keys or b.tags is None \
                or not isinstance(b.tags.artist_vecs, SparseArtistVecs):
            return None
        vecs = [b.tags.artist_vecs[a] for a in spec.seed_artist_keys if a in b.tags.artist_vecs]
        if not vecs:
            return None
        return b.tags.artist_vecs.cosine_all(np.mean(vecs, axis=0))

    def _prior_status(self, b: DataBundle) -> dict[str, str]:
        """카탈로그에 prior_status 열이 없을 때 쓰는 아티스트별 지속률 근거 상태. S_a 가 유한하지 않으면 unobserved."""
        pr = b.prior
        ok = np.isfinite(pd.to_numeric(pr["S_a"], errors="coerce").to_numpy(float))
        return dict(zip(pr["artist_key"], np.where(ok, pr["prior_status"].astype(str), "unobserved")))

    def _seed_mix(self, spec: RequestSpec, ranked: RankedCandidates) -> tuple[RankedCandidates, dict | None]:
        """artist_focus: 앞 p곡 중 중심 아티스트 곡이 round(seed_share·p) 가 되도록 두 묶음을 각자 순서대로 섞는다.
        한쪽이 바닥나면 다른 쪽으로 채운다(곡을 빼지 않음). 점수 R 은 바꾸지 않고 순서만 바꾼다."""
        if spec.purpose != "artist_focus" or not spec.seed_artist_keys:
            return ranked, None
        share = float(self._purpose_cfg(spec).get("seed_share", 0.6))
        seeds = set(spec.seed_artist_keys)
        sd = [x for x in ranked.items if x.artist_key in seeds]
        out = min_share_merge(ranked.items, lambda x: x.artist_key in seeds, share)   # 중심 곡을 위로만 (원래 위에 있던 곡을 밀지 않음)
        info = {"seed_share_target": share, "seed_tracks_in_pool": len(sd), "pool": len(ranked.items),
                "top10_seed_share": (sum(x.artist_key in seeds for x in out[:10]) / min(10, len(out))) if out else None}
        return RankedCandidates(status=ranked.status, items=out, config_version=ranked.config_version), info

    def _artist_priority(self, b: DataBundle) -> dict[str, float] | None:
        """후보 풀 상한용 개인 취향 점수 (모든 아티스트와의 cosine). 프로필을 쓸 수 없으면 None."""
        _, _, st = personal_weight(b.profile, b.tags, float(self.s["personal"]["k"]), self._fixed_w(),
                                   confidence=self._confidence())
        if st != "ok" or not isinstance(b.tags.artist_vecs, SparseArtistVecs):
            return None
        return b.tags.artist_vecs.cosine_all(b.profile.profile_vec)

    def run(self, spec: RequestSpec, state: SessionState, rerun_from: Stage, b: DataBundle, tr: Tracer,
            request_id: str) -> CuratorOutput:
        s = self.s
        cache = state.cache
        # 장기 기억의 싫은 태그 ∪ 이번 대화에서만 뺀 태그 (4차). 둘 다 후보 단계에서 같은 방식으로 제외
        exclude_tags = sorted(set(state.saved_settings.get("exclude_tags", [])) | set(spec.exclude_tags))
        reuse = rerun_from >= Stage.PLAYLIST and "ranked" in cache
        fallbacks: list[str] = []
        pspec, pinfo = self._effective_spec(spec)          # 플레이리스트·검증에 쓰는 목적 반영 요청
        pref = self._preferences(spec, state, b)          # 4.5차: 긍정 선호 (이번 대화 / 장기)
        prof = b.profile
        # 곡 인기도(동점 처리용)는 랭커가 카탈로그 n_users 에서 직접 읽는다. 지속률 근거 상태는 카탈로그에 열이 없을 때만 prior 로
        pstat = None if "prior_status" in b.catalog.columns else self._prior_status(b)
        for _ in range(2):
            if not reuse:
                cands = search_candidates(
                    spec, b.catalog, s["candidates"], s["tolerance_sec"],
                    exclude_tags=exclude_tags, artist_priority=self._priority_with_preferences(b, pref),
                    known_artist_keys=prof.known_artist_keys if prof else None,
                    known_track_keys=prof.known_track_keys if prof else None,
                    purpose_cfg=s.get("purposes"), artist_similarity=self._seed_similarity(spec, b),
                    prior_status=pstat)
                tr.log("candidates", agent=self.name, status=cands.status.value, n=len(cands.candidates),
                       rejected_counts=cands.rejected_counts, relaxations=cands.relaxations,
                       exclude_tags=exclude_tags, pool_duration_sec=sum(c.duration_sec for c in cands.candidates),
                       purpose=pinfo, diagnostics=cands.diagnostics)
                ranked, rsum = score_and_rank(cands, b.catalog, b.prior, b.mu, b.profile, b.tags,
                                              float(s["personal"]["k"]), s["ranking"]["normalization"],
                                              s["config_version"], fixed_w=self._fixed_w(), policy=s["ranking"],
                                              confidence=self._confidence())
                ranked, seed_info = self._seed_mix(spec, ranked)
                if seed_info:
                    rsum["seed_mix"] = seed_info
                ranked, pref_info = self._preference_mix(ranked, pref, b)
                rsum["preference"] = {**pref_info, "session_labels": pref["session"]["labels"],
                                      "persistent_labels": pref["persistent"]["labels"],
                                      "persistent_skipped": pref["persistent"]["skipped"]}
                tr.log("rank", agent=self.name, **rsum, status=ranked.status.value, n=len(ranked.items),
                       top=[{k: getattr(x, k) for k in ("track_key", "artist_key", "S_raw", "P_raw", "M_raw", "S_norm",
                                                        "P_norm", "w", "R", "prior_support", "reason")}
                            for x in ranked.items[:20]])
            else:
                cands, ranked, rsum = cache["candidates"], cache["ranked"], cache["rank_summary"]
                tr.log("reuse", agent=self.name, reused=["candidates", "rank"],
                       from_request_version=spec.versions.request_version - 1)
            durations = {c.track_key: c.duration_sec for c in cands.candidates}
            exempt, nov_mode = self._priority_rules(spec)
            result = build_playlist(ranked, pspec, durations, s["tolerance_sec"], s["playlist"]["novelty_tolerance"],
                                    request_id, max_per_artist=self._max_per_artist(spec),
                                    missing_cap=s["playlist"].get("missing_cap"), exempt_artists=exempt,
                                    novelty_mode=nov_mode)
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
        n_sub = sum(by_id[t].S_source == "substitute" for t in result.selected_ids)
        if n_unobs and n_sub:
            fallbacks.append(f"prior:unobserved x{n_unobs}(선택곡, 지속률 대신 인기도 대체값 {n_sub}곡)")
        elif n_unobs:
            fallbacks.append(f"prior:unobserved x{n_unobs}(선택곡, μ 사용)")
        tr.log("playlist", agent=self.name, status=result.status.value, selected_ids=result.selected_ids,
               constraints=[c.model_dump() for c in result.constraints], relaxations=result.relaxations,
               novelty_target=result.novelty_target, novelty_actual=result.novelty_actual,
               novelty_unknown=result.novelty_unknown)
        report = validate_playlist(result, pspec, b.catalog, s["tolerance_sec"], allow_consecutive=exempt)
        tr.log("validate", agent=self.name, ok=report.ok, errors=report.errors,
               checks=[c.model_dump() for c in report.checks])
        notes = self._purpose_notes(spec, b, cands, ranked, result, exempt, nov_mode)
        notes += self._preference_notes(pref, rsum.get("preference") or {}, ranked, result)
        tr.log("purpose_rules", agent=self.name, purpose=spec.purpose, exempt_artists=sorted(exempt),
               novelty_mode=nov_mode, notes=notes, genre_tags=spec.genre_tags)
        return CuratorOutput(cands, ranked, rsum, result, report, durations, fallbacks, notes)
