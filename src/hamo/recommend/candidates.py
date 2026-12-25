"""후보 검색 (로드맵 §4.5 B안의 무드 필터 단계).

- 길이 결측 곡, 불명확 매칭, 중복 track_key(어느 쪽이 맞는지 모름 → 전부 제외), 사용자 제외 아티스트를 뺀다.
- 무드: 요청에서 값이 있는 차원 J 만 사용. M = 1 - Σ|q_j - x_j| / |J| (β 동일).
  곡의 J 차원 중 하나라도 결측이면 M=unknown → 완전 일치로 보지 않고 제외 (rejected: mood_unknown).
- 후보가 부족하면 무드 임계값만 단계적으로 완화하고 relaxations 에 기록. 사용자 명시 제외는 완화하지 않는다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hamo.schemas import Candidate, CandidateSet, RequestSpec, Status

MOOD_DIMS = ("valence", "energy", "acousticness")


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


def search_candidates(spec: RequestSpec, catalog: pd.DataFrame, cand_cfg: dict,
                      tolerance_sec: int = 120, exclude_tags: list[str] | None = None,
                      artist_priority: dict[str, float] | None = None) -> CandidateSet:
    """exclude_tags: 기억된 '싫은 태그' (MemoryAgent). artist_priority: 후보 풀 상한 시 개인 취향(P)이 높은 아티스트를
    인기순과 함께 남기기 위한 점수 (CuratorAgent 가 계산). 풀 상한(max_pool)은 속도용이며 rejected_counts 에 남긴다."""
    rejected: dict[str, int] = {}

    def reject(mask: pd.Series, reason: str, df: pd.DataFrame) -> pd.DataFrame:
        n = int(mask.sum())
        if n:
            rejected[reason] = rejected.get(reason, 0) + n
        return df[~mask]

    df = catalog
    df = reject(df["track_key"].duplicated(keep=False), "duplicate_track_key", df)
    df = reject(df["match_status"].isin(cand_cfg["exclude_match_status"]), "unclear_match", df)
    df = reject(df["duration_sec"].isna() | (df["duration_sec"] <= 0), "duration_missing", df)
    df = reject(df["artist_key"].isin(spec.exclude_artist_keys), "excluded_artist", df)
    if exclude_tags:
        bad = set(exclude_tags)
        has_bad = df["tags"].map(lambda t: t is not None and not isinstance(t, float) and bool(bad & set(t)))
        df = reject(has_bad, "excluded_tag", df)

    dims = mood_dims(spec)
    df = df.assign(M_raw=mood_match_frame(df, spec, dims))

    relaxations: list[str] = []
    if dims:
        unknown = df["M_raw"].isna()
        df = reject(unknown, "mood_unknown", df)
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
        df = chosen
    max_pool = cand_cfg.get("max_pool")
    if max_pool and len(df) > max_pool:
        # 무드 적합도가 높은 순으로 자르되, 동점대 안에서는 절반은 청취자 수, 절반은 개인 취향(P) 순으로 남긴다
        df = df.assign(_m=df["M_raw"].fillna(0).round(2))
        pop_col = "n_users" if "n_users" in df.columns else None
        by_pop = df.sort_values(["_m", pop_col] if pop_col else ["_m"], ascending=False).head(max_pool // 2)
        if artist_priority:
            pr = df["artist_key"].map(artist_priority).fillna(-1.0)
            by_p = df.assign(_p=pr).sort_values(["_p", "_m"], ascending=False).head(max_pool // 2)
        else:
            by_p = df.sort_values(["_m"], ascending=False).head(max_pool // 2)
        kept = pd.concat([by_pop, by_p]).drop_duplicates("track_key")
        rejected["pool_cap"] = int(len(df) - len(kept))
        df = kept.drop(columns=["_m"])
    total = float(df["duration_sec"].sum())
    if total < spec.duration_sec - tolerance_sec:   # 길이 하한을 채울 수조차 없으면 UNMET

        status = Status.UNMET
    elif relaxations:
        status = Status.FALLBACK
    else:
        status = Status.OK

    df = df.sort_values("track_key")
    cands = [Candidate(track_key=r.track_key, artist_key=r.artist_key, duration_sec=int(round(r.duration_sec)),
                       M_raw=None if pd.isna(r.M_raw) else round(float(r.M_raw), 6))
             for r in df.itertuples()]
    return CandidateSet(status=status, candidates=cands, rejected_counts=rejected, relaxations=relaxations)
