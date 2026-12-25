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
                      tolerance_sec: int = 120) -> CandidateSet:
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
