"""파일 계약 (로드맵 §8.1). W0 승인 전까지 PROPOSED.

각 parquet 산출물의 필수 열과 nullable 여부를 정의하고, DataFrame이 계약을 만족하는지 검사한다.
nullable 열은 결측을 허용하지만 임의 0 대체는 금지(검사 대상 아님, 리뷰 규칙).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

CONTRACT_STATUS = "PROPOSED"


@dataclass(frozen=True)
class FileContract:
    name: str
    required: tuple[str, ...]
    nullable: frozenset[str] = field(default_factory=frozenset)
    unique_key: tuple[str, ...] = ()


CONTRACTS: dict[str, FileContract] = {
    "events": FileContract(
        "events.parquet",
        required=(
            "user_id", "ts_utc", "day_utc", "artist_key", "track_key",
            "artist_name_orig", "track_name_orig", "artist_mbid_orig", "track_mbid_orig",
            "mapping_status",
        ),
        nullable=frozenset({"track_key", "artist_mbid_orig", "track_mbid_orig", "track_name_orig"}),
    ),
    "artist_mapping": FileContract(
        "artist_mapping.parquet",
        required=("source_id", "source_name", "artist_key", "mapping_status", "method", "confidence", "review_status"),
        nullable=frozenset({"source_id", "confidence"}),
    ),
    "pairs": FileContract(
        "pairs.parquet",
        required=("user_id", "artist_key", "t0", "as_of", "observation_end", "label_end", "y", "status", "reason"),
        nullable=frozenset({"y", "reason"}),
        unique_key=("user_id", "artist_key"),
    ),
    "splits": FileContract(
        "splits.parquet",
        required=("user_id", "artist_key", "split", "cutoff", "split_scheme", "split_version"),
        unique_key=("user_id", "artist_key", "split_scheme"),
    ),
    "artist_prior": FileContract(
        "artist_prior.parquet",
        required=("artist_key", "n_valid", "k_sustained", "global_mu", "alpha", "S_a", "prior_status", "as_of", "version"),
        unique_key=("artist_key", "as_of", "version"),
    ),
    "catalog": FileContract(
        "catalog.parquet",
        required=(
            "track_key", "artist_key", "title", "artist_name", "duration_sec", "source", "source_id",
            "match_status", "tags", "mood_source", "valence", "energy", "acousticness",
            "mood_confidence", "version",
        ),
        nullable=frozenset({"duration_sec", "source_id", "tags", "valence", "energy", "acousticness", "mood_confidence"}),
        unique_key=("track_key",),
    ),
    "profiles": FileContract(
        "profiles.parquet",
        required=("user_id", "as_of", "n_valid_artist_days", "tag_vocab_version", "profile_vec", "coverage", "profile_version"),
        nullable=frozenset({"profile_vec"}),
        unique_key=("user_id", "as_of", "profile_version"),
    ),
}

PAIR_STATUS = {"eligible", "censored", "excluded"}  # censored = 관측 부족(UNKNOWN), 주 학습 제외
PRIOR_STATUS = {"observed", "unobserved"}          # unobserved: n_a=0 → mu 사용


@dataclass
class ContractReport:
    name: str
    ok: bool
    errors: list[str]


def validate_frame(df: pd.DataFrame, contract: FileContract | str) -> ContractReport:
    c = CONTRACTS[contract] if isinstance(contract, str) else contract
    errors: list[str] = []
    missing = [col for col in c.required if col not in df.columns]
    if missing:
        errors.append(f"필수 열 누락: {missing}")
    for col in c.required:
        if col in df.columns and col not in c.nullable and df[col].isna().any():
            errors.append(f"non-null 열에 결측: {col} ({int(df[col].isna().sum())}행)")
    if c.unique_key and all(k in df.columns for k in c.unique_key):
        dup = int(df.duplicated(list(c.unique_key)).sum())
        if dup:
            errors.append(f"키 중복 {c.unique_key}: {dup}행")
    return ContractReport(c.name, not errors, errors)
