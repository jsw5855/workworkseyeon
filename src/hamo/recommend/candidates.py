"""후보 검색 (로드맵 §4.5 B안의 무드 필터 단계).

- 길이 결측 곡, 불명확 매칭, 중복 track_key(어느 쪽이 맞는지 모름 → 전부 제외), 사용자 제외 아티스트를 뺀다.
- 무드: 요청에서 값이 있는 차원 J 만 사용. M = 1 - Σ|q_j - x_j| / |J| (β 동일).
  곡의 J 차원 중 하나라도 결측이면 M=unknown → 완전 일치로 보지 않고 제외 (rejected: mood_unknown).
- 후보가 부족하면 무드 임계값만 단계적으로 완화하고 relaxations 에 기록. 사용자 명시 제외는 완화하지 않는다.

3차 옵션 (기본값 = 기존 동작, 검증 전이라 기본 비활성):
- pool_policy: legacy(기존: 인기 절반 + P 절반, 겹치면 그만큼 풀이 줄어듦) | fill(겹친 만큼 남은 곡으로 max_pool 까지 채움).
- unobserved_reserve: 풀 상한 시 지속률 근거가 없는(S 미관측) 곡에 남겨 둘 비율. S 가 없다는 이유만으로 곡을 빼지 않는다.
- 목적(purpose): discovery(아는 아티스트 제외) / replay(아는 곡만) / artist_focus(중심 아티스트 + 비슷한 아티스트).
  everyday 또는 purpose_cfg 없음 = 기존과 같다. novelty·아티스트당 곡 수는 설정에서 구성 단계가 정한다 (여기서는 후보만 거른다).
- diagnostics: 단계별 before/after/removed 와 태그 결측·S 미관측 곡 수. 어디서 후보가 사라졌는지 추적용.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hamo.schemas import Candidate, CandidateSet, RequestSpec, Status

MOOD_DIMS = ("valence", "energy", "acousticness")
POOL_POLICIES = ("legacy", "fill")


def mood_dims(spec: RequestSpec) -> list[str]:
    return [d for d in MOOD_DIMS if getattr(spec.mood, d) is not None]


def mood_match(row: pd.Series, spec: RequestSpec, dims: list[str]) -> float | None:
    if not dims:
        return None
    vals = [row[d] for d in dims]
    if any(v is None or pd.isna(v) for v in vals):
        return None
    return 1.0 - sum(abs(getattr(spec.mood, d) - float(v)) for d, v in zip(dims, vals)) / len(dims)


def mood_match_frame(df: pd.DataFrame, spec: RequestSpec, dims: list[str]) -> pd.Series:
    """mood_match 의 벡터화 버전 (카탈로그 수백만 행용). 결측 차원이 있으면 NaN(=unknown)."""
    if not dims:
        return pd.Series(np.nan, index=df.index)
    diffs = [(df[d].astype(float) - getattr(spec.mood, d)).abs() for d in dims]
    return 1.0 - sum(diffs) / len(dims)      # 하나라도 NaN 이면 NaN


# ---------------------------------------------------------------- 속성 (진단용)

def _tag_missing_mask(df: pd.DataFrame) -> pd.Series | None:
    """태그 결측 곡 (tags 가 None/NaN/빈 목록). tags 열이 없으면 None (판정 불가)."""
    if "tags" not in df.columns:
        return None
    t = df["tags"]
    return t.isna() | (t.str.len() == 0)


def _s_unobserved_mask(df: pd.DataFrame, prior_status: dict[str, str] | None) -> tuple[pd.Series | None, str]:
    """S(지속률) 근거가 없는 곡. 카탈로그 prior_status 열이 있으면 그것, 없으면 prior_status 인자(artist_key → 상태).

    판정은 랭커와 같다: 상태가 결측(prior 에 없음)이거나 'unobserved' 면 미관측 (S=μ 사용).
    'low_support' 처럼 prior 행이 있는 상태는 S_a 가 있으므로 관측으로 본다. 둘 다 없으면 (None, 'unavailable').
    """
    if "prior_status" in df.columns:
        st, src = df["prior_status"], "catalog_column"
    elif prior_status is not None:
        st, src = df["artist_key"].map(prior_status), "arg"
    else:
        return None, "unavailable"
    return st.isna() | (st.astype(str) == "unobserved"), src


def _count(mask: pd.Series | None, df: pd.DataFrame) -> int | None:
    if mask is None:
        return None
    return int(mask.reindex(df.index).sum())


# ---------------------------------------------------------------- 풀 상한

def _legacy_cap(df: pd.DataFrame, max_pool: int, artist_priority: dict[str, float] | None) -> pd.DataFrame:
    """기존 풀 상한 (그대로 보존). 무드 적합도가 높은 순으로 자르되, 동점대 안에서는 절반은 청취자 수,
    절반은 개인 취향(P) 순으로 남긴다. 두 절반이 겹치면 그만큼 풀이 작아진다 (프로필 없으면 거의 절반)."""
    df = df.assign(_m=df["M_raw"].fillna(0).round(2))
    pop_col = "n_users" if "n_users" in df.columns else None
    by_pop = df.sort_values(["_m", pop_col] if pop_col else ["_m"], ascending=False).head(max_pool // 2)
    if artist_priority:
        pr = df["artist_key"].map(artist_priority).fillna(-1.0)
        by_p = df.assign(_p=pr).sort_values(["_p", "_m"], ascending=False).head(max_pool // 2)
    else:
        by_p = df.sort_values(["_m"], ascending=False).head(max_pool // 2)
    kept = pd.concat([by_pop, by_p]).drop_duplicates("track_key")
    return kept.drop(columns=["_m"])


def _ordered(df: pd.DataFrame, lead: list[str]) -> pd.DataFrame:
    """결정적 정렬: lead 열 내림차순 → 청취자 수 내림차순 → track_key 오름차순 (카탈로그 행 순서에 의존하지 않음)."""
    cols, asc = list(lead), [False] * len(lead)
    if "n_users" in df.columns:
        cols.append("_nu")
        asc.append(False)
        df = df.assign(_nu=df["n_users"].fillna(-1))
    cols.append("track_key")
    asc.append(True)
    return df.sort_values(cols, ascending=asc, kind="mergesort")


def _fill_cap(df: pd.DataFrame, budget: int, artist_priority: dict[str, float] | None) -> tuple[pd.DataFrame, dict]:
    """fill 정책: P 순 절반 + 인기 순 절반을 합쳐 중복 제거 후, 남은 곡을 (무드 구간, 청취자 수, track_key) 순으로
    budget 까지 채운다. artist_priority 가 없으면 전부 (무드 구간, 청취자 수) 순. 반환: (선택 행, track_key → 경로)."""
    df = df.assign(_m=df["M_raw"].fillna(0).round(2))
    if budget <= 0:
        return df.head(0).drop(columns=["_m"]), {}
    pop_order = _ordered(df, ["_m"])
    src: dict[str, str] = {}
    if artist_priority:
        half = budget // 2
        by_pop = pop_order.head(half)
        by_p = _ordered(df.assign(_p=df["artist_key"].map(artist_priority).fillna(-1.0)), ["_p", "_m"]).head(half)
        for k in by_pop["track_key"]:
            src[k] = "popularity"
        for k in by_p["track_key"]:
            src.setdefault(k, "taste")
        picked = set(src)
        rest = pop_order[~pop_order["track_key"].isin(picked)].head(budget - len(picked))
        for k in rest["track_key"]:
            src[k] = "fill"
        kept = df[df["track_key"].isin(set(src))]
    else:
        kept = pop_order.head(budget)
        for k in kept["track_key"]:
            src[k] = "popularity"
        kept = df.loc[kept.index]
    return kept.drop(columns=["_m"]), src


def _purpose_cfg(spec: RequestSpec, purpose_cfg: dict | None) -> dict | None:
    """목적 설정 하나(purposes.<purpose>) 또는 purposes 전체를 받아 이번 목적의 설정을 돌려준다."""
    if not purpose_cfg:
        return None
    sub = purpose_cfg.get(spec.purpose)
    return sub if isinstance(sub, dict) else purpose_cfg


def search_candidates(spec: RequestSpec, catalog: pd.DataFrame, cand_cfg: dict,
                      tolerance_sec: int = 120, exclude_tags: list[str] | None = None,
                      artist_priority: dict[str, float] | None = None, *,
                      known_artist_keys: set[str] | None = None, known_track_keys: set[str] | None = None,
                      purpose_cfg: dict | None = None, artist_similarity: dict[str, float] | None = None,
                      prior_status: dict[str, str] | None = None) -> CandidateSet:
    """exclude_tags: 기억된 '싫은 태그' (MemoryAgent). artist_priority: 후보 풀 상한 시 개인 취향(P)이 높은 아티스트를
    인기순과 함께 남기기 위한 점수 (CuratorAgent 가 계산). 풀 상한(max_pool)은 속도용이며 rejected_counts 에 남긴다.

    3차 (키워드 전용, 모두 생략하면 기존과 같은 결과):
    - known_artist_keys / known_track_keys: 사용자가 이미 들은 아티스트·곡 (None = 알 수 없음).
    - purpose_cfg: configs/agent.yaml purposes.<spec.purpose> (또는 purposes 전체). None 이면 목적 필터 없음.
    - artist_similarity: artist_focus 용 중심 아티스트와의 유사도 (호출자가 계산, 중심 아티스트 자신은 무시).
    - prior_status: artist_key → prior 상태. 카탈로그에 prior_status 열이 있으면 열이 우선.
    """
    rejected: dict[str, int] = {}
    stages: list[dict] = []
    pool_policy = cand_cfg.get("pool_policy", "legacy") or "legacy"
    if pool_policy not in POOL_POLICIES:
        raise ValueError(f"알 수 없는 candidates.pool_policy: {pool_policy!r} (허용: {POOL_POLICIES})")
    reserve_ratio = float(cand_cfg.get("unobserved_reserve", 0.0) or 0.0)
    if not 0.0 <= reserve_ratio <= 1.0:
        raise ValueError(f"candidates.unobserved_reserve 는 0~1: {reserve_ratio}")

    if not catalog.index.is_unique:      # 단계별 속성 집계(reindex)용. 행 순서·값은 그대로
        catalog = catalog.reset_index(drop=True)
    tag_missing = _tag_missing_mask(catalog)
    s_unobs, s_src = _s_unobserved_mask(catalog, prior_status)

    def attrs(df: pd.DataFrame) -> dict:
        return {"tracks": int(len(df)), "tag_missing": _count(tag_missing, df), "s_unobserved": _count(s_unobs, df)}

    def record(stage: str, before: pd.DataFrame, after: pd.DataFrame, reason: str, applied: bool = True) -> None:
        a_before, a_after = attrs(before), attrs(after)
        stages.append({
            "stage": stage, "before": len(before), "after": len(after), "removed": len(before) - len(after),
            "reason": reason, "applied": applied,
            "removed_tag_missing": None if a_before["tag_missing"] is None else a_before["tag_missing"] - a_after["tag_missing"],
            "removed_s_unobserved": None if a_before["s_unobserved"] is None else a_before["s_unobserved"] - a_after["s_unobserved"],
            "after_tag_missing": a_after["tag_missing"], "after_s_unobserved": a_after["s_unobserved"],
        })

    def reject(mask: pd.Series, reason: str, df: pd.DataFrame, why: str = "") -> pd.DataFrame:
        n = int(mask.sum())
        if n:
            rejected[reason] = rejected.get(reason, 0) + n
        out = df[~mask]
        record(reason, df, out, why or reason)
        return out

    df = catalog
    input_attrs = attrs(df)
    df = reject(df["track_key"].duplicated(keep=False), "duplicate_track_key", df,
                "같은 track_key 가 여러 행 (어느 쪽이 맞는지 모름 → 전부 제외)")
    df = reject(df["match_status"].isin(cand_cfg["exclude_match_status"]), "unclear_match", df,
                f"match_status ∈ {list(cand_cfg['exclude_match_status'])}")
    df = reject(df["duration_sec"].isna() | (df["duration_sec"] <= 0), "duration_missing", df,
                "길이 결측 또는 0 이하 (길이 불일치 곡은 카탈로그 단계에서 결측 처리)")
    df = reject(df["artist_key"].isin(spec.exclude_artist_keys), "excluded_artist", df, "사용자 명시 제외 아티스트")
    if spec.exclude_track_keys:     # 4차: 이번 대화에서 빼 달라고 한 곡 ("이 노래 말고")
        df = reject(df["track_key"].isin(set(spec.exclude_track_keys)), "excluded_track", df, "사용자 명시 제외 곡(이번 대화)")
    else:
        record("excluded_track", df, df, "제외 곡 없음", applied=False)
    if exclude_tags:
        bad = set(exclude_tags)
        has_bad = df["tags"].map(lambda t: t is not None and not isinstance(t, float) and bool(bad & set(t)))
        df = reject(has_bad, "excluded_tag", df, f"기억된 싫은 태그 {sorted(bad)}")
    else:
        record("excluded_tag", df, df, "싫은 태그 없음", applied=False)

    # ---- 목적 필터 (everyday / purpose_cfg 없음 → 적용 안 함)
    pc = _purpose_cfg(spec, purpose_cfg)
    purpose_diag: dict = {"purpose": spec.purpose, "applied": [], "notes": []}
    unmet_reason: str | None = None
    focus_src: dict[str, str] = {}
    if pc is None and spec.purpose != "everyday":
        purpose_diag["notes"].append("purpose_cfg_missing: 목적 설정이 없어 목적 필터를 적용하지 않음")
    if pc is not None:
        if pc.get("exclude_known_artists"):
            if known_artist_keys is None:
                purpose_diag["notes"].append("known_unavailable: 아는 아티스트 정보가 없어 제외하지 않음")
                record("purpose_known_artist", df, df, "known_unavailable", applied=False)
            else:
                df = reject(df["artist_key"].isin(known_artist_keys), "purpose_known_artist", df,
                            f"{spec.purpose}: 이미 들은 아티스트 제외")
                purpose_diag["applied"].append("exclude_known_artists")
        if pc.get("only_known_tracks"):
            if known_track_keys is None:
                unmet_reason = "known_unavailable: 들은 곡 정보가 없어 다시 듣기 후보를 만들 수 없음"
                purpose_diag["notes"].append(unmet_reason)
                df = reject(pd.Series(True, index=df.index), "purpose_known_unavailable", df, unmet_reason)
            else:
                df = reject(~df["track_key"].isin(known_track_keys), "purpose_not_known_track", df,
                            f"{spec.purpose}: 들은 적 없는 곡 제외")
                purpose_diag["applied"].append("only_known_tracks")
        if spec.purpose == "artist_focus":
            seeds = set(spec.seed_artist_keys)
            if not seeds:
                purpose_diag["notes"].append("no_seed_artists: 중심 아티스트가 없어 everyday 와 같게 처리")
            else:
                n_sim = int(pc.get("similar_artists", 0) or 0)
                present = set(df["artist_key"].unique())
                similar: list[str] = []
                if artist_similarity is None:
                    purpose_diag["notes"].append("similarity_unavailable: 비슷한 아티스트 없이 중심 아티스트 곡만")
                elif n_sim > 0:
                    sc = [(float(v), k) for k, v in artist_similarity.items()
                          if k not in seeds and k in present and v is not None and not math.isnan(float(v))]
                    similar = [k for _, k in sorted(sc, key=lambda x: (-x[0], x[1]))[:n_sim]]
                focus_src = {k: "similar_artist" for k in similar}
                focus_src.update({k: "seed_artist" for k in seeds})
                df = reject(~df["artist_key"].isin(set(focus_src)), "purpose_non_seed", df,
                            f"artist_focus: 중심 아티스트 {len(seeds)}명 + 비슷한 아티스트 {len(similar)}명 외 제외")
                purpose_diag["applied"].append("artist_focus")
                purpose_diag["seed_artists"] = sorted(seeds)
                purpose_diag["seed_artists_in_catalog"] = sorted(seeds & present)
                purpose_diag["similar_artists"] = similar

    # ---- 장르 조건 (3차 보완): 요청 장르의 아티스트 태그가 있는 곡만. 장르를 말했는데 태그가 데이터에 없으면 비우고 사유를 남긴다
    if spec.genre_tags and spec.purpose != "artist_focus":
        from hamo.recommend.genre import genre_mask
        df = reject(~genre_mask(df, spec.genre_tags), "genre_mismatch", df,
                    f"장르 조건({', '.join(spec.genre_names or spec.genre_tags)}) 밖의 곡 제외")
        purpose_diag["applied"].append("genre")
        purpose_diag["genre_tags"] = list(spec.genre_tags)
        if df.empty and not unmet_reason:
            unmet_reason = "genre_no_tracks: 요청 장르에 해당하는 곡이 남지 않음"
    elif spec.genre_names and not spec.genre_tags:
        unmet_reason = "genre_unavailable: 요청 장르의 태그가 데이터에 없음"
        df = reject(pd.Series(True, index=df.index), "genre_unavailable", df, unmet_reason)
        purpose_diag["notes"].append(unmet_reason)
    else:
        record("genre_mismatch", df, df, "장르 조건 없음", applied=False)

    dims = mood_dims(spec)
    df = df.assign(M_raw=mood_match_frame(df, spec, dims))

    relaxations: list[str] = []
    if dims:
        unknown = df["M_raw"].isna()
        df = reject(unknown, "mood_unknown", df, f"무드 차원 {dims} 중 결측 (태그 없는 곡 대부분)")
        need = spec.duration_sec * cand_cfg["pool_factor"]
        thresholds = [cand_cfg["mood_min_match"], *cand_cfg["mood_relax_steps"]]
        current = thresholds[0]
        chosen = df[df["M_raw"] >= current]
        for t in thresholds[1:]:
            if chosen["duration_sec"].sum() >= need:
                break
            relaxations.append(f"mood_min_match {current} -> {t}")
            current = t
            chosen = df[df["M_raw"] >= current]
        rejected["mood_mismatch"] = int(len(df) - len(chosen))
        record("mood_mismatch", df, chosen, f"M < {current}")
        df = chosen
    else:
        record("mood_unknown", df, df, "무드 조건 없음", applied=False)
        record("mood_mismatch", df, df, "무드 조건 없음", applied=False)

    # ---- 풀 상한
    max_pool = cand_cfg.get("max_pool")
    pool_src: dict[str, str] = {}
    reserved: set[str] = set()
    eligible = len(df)
    pool_diag: dict = {"max_pool": max_pool, "eligible": eligible, "cap_applied": False,
                       "before": attrs(df)}
    if max_pool and len(df) > max_pool:
        before = df
        n_res_target = math.floor(reserve_ratio * max_pool) if reserve_ratio > 0 else 0
        rest = df
        if n_res_target:
            if s_unobs is None:
                pool_diag["reserve_note"] = "prior_status_unavailable: S 미관측 판정 불가 → 예약 안 함"
            else:
                um = s_unobs.reindex(df.index).astype(bool)
                cand_u = df[um]
                pr = cand_u["artist_key"].map(artist_priority).fillna(-1.0) if artist_priority else 0.0
                res = _ordered(cand_u.assign(_p=pr), ["_p"]).head(n_res_target)
                reserved = set(res["track_key"])
                rest = df[~df["track_key"].isin(reserved)]
        budget = max_pool - len(reserved)
        if pool_policy == "legacy":
            kept = _legacy_cap(rest, budget, artist_priority) if budget > 0 else rest.head(0)
        else:
            kept, pool_src = _fill_cap(rest, budget, artist_priority)
        if reserved:
            kept = pd.concat([df[df["track_key"].isin(reserved)], kept])
        rejected["pool_cap"] = int(len(df) - len(kept))
        df = kept
        record("pool_cap", before, df, f"max_pool={max_pool}, policy={pool_policy}, reserve={len(reserved)}")
        pool_diag.update(cap_applied=True, kept=len(df), reserved_unobserved=len(reserved),
                         reserve_target=n_res_target, shortfall=max(0, max_pool - len(df)))
        if len(df) < max_pool:
            pool_diag["reason"] = ("legacy: 인기 절반과 P 절반이 겹친 만큼 풀이 줄어듦" if pool_policy == "legacy"
                                   else "budget 보다 적게 선택됨")
    else:
        record("pool_cap", df, df, "상한 미적용 (후보 수 <= max_pool)" if max_pool else "max_pool 없음", applied=False)
        pool_diag.update(kept=len(df), reserved_unobserved=0, shortfall=max(0, (max_pool or 0) - len(df)))
        if max_pool and len(df) < max_pool:
            pool_diag["reason"] = f"eligible {len(df)} < max_pool {max_pool}: 전부 유지"
    pool_diag["after"] = attrs(df)

    total = float(df["duration_sec"].sum())
    if total < spec.duration_sec - tolerance_sec:   # 길이 하한을 채울 수조차 없으면 UNMET

        status = Status.UNMET
    elif relaxations:
        status = Status.FALLBACK
    else:
        status = Status.OK

    df = df.sort_values("track_key")

    def source(r) -> str | None:
        if r.track_key in reserved:
            return "unobserved_reserve"
        return focus_src.get(r.artist_key) or pool_src.get(r.track_key)

    cands = [Candidate(track_key=r.track_key, artist_key=r.artist_key, duration_sec=int(round(r.duration_sec)),
                       M_raw=None if pd.isna(r.M_raw) else round(float(r.M_raw), 6), source=source(r))
             for r in df.itertuples()]
    if unmet_reason:
        purpose_diag["unmet_reason"] = unmet_reason
    diagnostics = {
        "policy": {"pool_policy": pool_policy, "unobserved_reserve": reserve_ratio, "max_pool": max_pool,
                   "purpose": spec.purpose, "artist_priority": bool(artist_priority),
                   "prior_status_source": s_src, "mood_dims": dims},
        "stages": stages,
        "attributes": {
            "definitions": {"tag_missing": "tags 가 None/NaN/빈 목록 (None = tags 열 없음)",
                            "s_unobserved": "prior_status 결측 또는 'unobserved' (랭커에서 S=μ). None = 판정 불가"},
            "input": input_attrs, "output": attrs(df),
            "sources": {k: int(v) for k, v in pd.Series([c.source or "none" for c in cands]).value_counts().items()}
            if cands else {},
        },
        "pool": pool_diag,
        "purpose": purpose_diag,
    }
    return CandidateSet(status=status, candidates=cands, rejected_counts=rejected, relaxations=relaxations,
                        diagnostics=diagnostics)
