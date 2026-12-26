"""데이터 접근 인터페이스.

실제 카탈로그·태그 벡터·프로필은 W3/W4 산출물이다. 이 모듈은 그 자리를 `DataSource` Protocol로 고정하고,
- `ParquetDataSource`: data/processed/<ds>/ 아래 파일을 읽는 자리표시 로더 (파일이 없으면 명확한 오류)
- `FixtureDataSource`: 테스트·데모용 합성 데이터 (실제 결과로 보고 금지)
를 제공한다. 결측은 None 으로 남기고 0으로 대체하지 않는다.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from scipy import sparse

from hamo.contracts import CONTRACTS, validate_frame

PRIOR_COLUMNS = ("artist_key", "n_valid", "k_sustained", "S_a", "global_mu", "alpha", "prior_status", "as_of", "version")


class DataUnavailableError(RuntimeError):
    """필요한 산출물 파일이 아직 없음 (W3/W4 미완료 등). 임의 데이터로 대체하지 않는다."""


class DataContractError(RuntimeError):
    """파일은 있으나 계약(필수 열/키)을 만족하지 않음."""


def normalize_name(s: str) -> str:
    """I01 이름 정규화: NFC → 소문자 → trim → 연속 공백 1칸."""
    return " ".join(unicodedata.normalize("NFC", s).lower().split())


@dataclass
class UserProfile:
    """개인 취향 프로필 (profiles.parquet 한 행 + 선택적 청취 이력 요약).

    profile_vec 이 None 이면 P 를 계산할 수 없다 (P=null, w=0).
    known_* 가 None 이면 novelty 판정 불가 (is_new=None, unknown 으로 집계).
    """
    user_id: str
    as_of: str
    n_valid_artist_days: int
    profile_vec: np.ndarray | None
    tag_vocab_version: str | None
    profile_version: str | None
    coverage: float | None = None
    known_artist_keys: set[str] | None = None
    known_track_keys: set[str] | None = None
    # 3차 (선택): 전체 artist-day(태그 무관), 기간별·감쇠 취향 벡터 {"recent_90d": vec, ...}, 신뢰도 정보 dict.
    # 없으면 None — 임의 값으로 채우지 않는다 (hamo.models.taste_profiles 가 생성).
    n_artist_days_total: int | None = None
    recent_vecs: dict | None = None
    reliability: dict | None = None


class SparseArtistVecs(Mapping):
    """artist_key -> dense 벡터 조회를 흉내 내는 희소 행렬 래퍼 (실데이터 12만 아티스트 x 3,550 태그를 dense 로 들면 수 GB)."""

    def __init__(self, matrix, index: dict[str, int]):
        self.matrix = matrix.tocsr()
        self.index = index

    def __getitem__(self, key: str) -> np.ndarray:
        return np.asarray(self.matrix[self.index[key]].todense(), dtype=float).ravel()

    def __contains__(self, key: object) -> bool:
        return key in self.index

    def __iter__(self):
        return iter(self.index)

    def __len__(self) -> int:
        return len(self.index)

    def cosine_all(self, u: np.ndarray) -> dict[str, float]:
        """모든 아티스트와의 cosine (행 벡터는 L2=1 로 저장돼 있음)."""
        nu = float(np.linalg.norm(u))
        if nu == 0:
            return {}
        sc = self.matrix @ (u / nu)
        return dict(zip(self.index, np.asarray(sc).ravel()[list(self.index.values())]))


@dataclass
class TagSpace:
    """아티스트 태그 벡터 공간 (W3 TF-IDF 자리)."""
    vocab: list[str]
    version: str
    artist_vecs: Mapping = field(default_factory=dict)   # artist_key -> vocab 순서 dense 벡터, 태그 없는 아티스트는 키 없음


@runtime_checkable
class DataSource(Protocol):
    data_version: str

    def catalog(self) -> pd.DataFrame:
        """contracts 'catalog' 열을 가진 DataFrame."""

    def artist_prior(self) -> pd.DataFrame:
        """시연용 S_a 한 버전 (artist_key 유일). PRIOR_COLUMNS 포함."""

    def global_mu(self) -> float:
        """prior 미관측 아티스트에 쓰는 전체 평균 μ."""

    def tag_space(self) -> TagSpace | None:
        """아티스트 태그 벡터. 없으면 None (P 전부 null)."""

    def profile(self, user_id: str, as_of: str | None = None) -> UserProfile | None:
        """프로필이 없으면 None (전체 기반 폴백)."""


# ---------------------------------------------------------------- Parquet (자리표시)

class ParquetDataSource:
    """data/processed/<dataset>/ 의 실제 산출물을 읽는다. 아직 없는 파일은 DataUnavailableError."""

    def __init__(self, root: str | Path, data_cfg: dict):
        self.cfg = data_cfg
        self.dir = Path(root) / data_cfg["processed_dir"] / data_cfg["dataset"]
        self._catalog: pd.DataFrame | None = None
        self._prior: pd.DataFrame | None = None
        self._tags: TagSpace | None | bool = False
        self._profiles: pd.DataFrame | None | bool = False
        self._known: pd.DataFrame | None | bool = False
        self.data_version = f"{data_cfg['dataset']}:unloaded"

    @staticmethod
    def _read(path, **kw) -> pd.DataFrame:
        """parquet 읽기. 파일이 손상됐으면 DataContractError (경로는 예외에만, 화면 문구는 호출자가 일반 문장으로)."""
        try:
            return pd.read_parquet(path, **kw)
        except (OSError, ValueError) as e:            # pyarrow ArrowInvalid 는 ValueError 의 하위 클래스
            raise DataContractError(f"{Path(path).name} 읽기 실패: {type(e).__name__}") from e

    def _path(self, key: str) -> Path:
        return self.dir / self.cfg[key]

    def _require(self, key: str, producer: str) -> Path:
        p = self._path(key)
        if not p.exists():
            raise DataUnavailableError(f"{p} 없음 — {producer} 산출물이 필요합니다 (docs/agent_backend.md '데이터 자리표시')")
        return p

    def catalog(self) -> pd.DataFrame:
        if self._catalog is None:
            df = self._read(self._require("catalog_file", "W3 catalog"))
            missing = [c for c in CONTRACTS["catalog"].required if c not in df.columns]
            if missing:
                raise DataContractError(f"catalog 필수 열 누락: {missing}")
            if self.cfg.get("catalog_require_duration", False):
                df = df[df["duration_sec"].notna()].reset_index(drop=True)
            self._catalog = df
            versions = sorted(df["version"].astype(str).unique())
            self.data_version = f"{self.cfg['dataset']}:catalog={'|'.join(versions)}"
        return self._catalog

    def artist_prior(self) -> pd.DataFrame:
        if self._prior is None:
            df = self._read(self._require("prior_file", "W2 artist_prior"))
            prefix = self.cfg["prior_version_prefix"]
            df = df[df["version"].astype(str).str.startswith(prefix)]
            if df.empty:
                raise DataContractError(f"artist_prior 에 version '{prefix}*' 행이 없음")
            if df["version"].nunique() > 1:
                raise DataContractError(f"artist_prior '{prefix}*' 버전이 여러 개: {sorted(df['version'].unique())}")
            rep = validate_frame(df, "artist_prior")
            if not rep.ok:
                raise DataContractError(f"artist_prior 계약 위반: {rep.errors}")
            self._prior = df.reset_index(drop=True)
        return self._prior

    def global_mu(self) -> float:
        mu = self.artist_prior()["global_mu"].unique()
        if len(mu) != 1:
            raise DataContractError(f"global_mu 가 유일하지 않음: {mu[:5]}")
        return float(mu[0])

    def tag_space(self) -> TagSpace | None:
        """W3 long 형식(artist_key, tag, weight, version) → 단어사전 순서의 dense 벡터."""
        if self._tags is False:
            d = Path(self.dir).parent / self.cfg.get("tag_dir", self.cfg["dataset"])
            vec_p, vocab_p = d / self.cfg["tag_vectors_file"], d / self.cfg["tag_vocab_file"]
            if not (vec_p.exists() and vocab_p.exists()):
                self._tags = None          # P 전부 null → 전체 기반 폴백 (오케스트레이터가 표시)
            else:
                vocab = list(self._read(vocab_p, columns=["tag"])["tag"])
                df = self._read(vec_p)
                missing = {"artist_key", "tag", "weight", "version"} - set(df.columns)
                if missing:
                    raise DataContractError(f"{vec_p.name} 필수 열 누락: {sorted(missing)}")
                if df["version"].nunique() != 1:
                    raise DataContractError(f"{vec_p.name} version 이 유일하지 않음")
                pos = {t: i for i, t in enumerate(vocab)}
                df = df[df["tag"].isin(pos)]
                akeys = sorted(df["artist_key"].astype(str).unique())
                arow = {a: i for i, a in enumerate(akeys)}
                mat = sparse.csr_matrix((df["weight"].to_numpy(np.float32),
                                         (df["artist_key"].astype(str).map(arow).to_numpy(), df["tag"].map(pos).to_numpy())),
                                        shape=(len(akeys), len(vocab)))
                vecs = SparseArtistVecs(mat, arow)
                self._tags = TagSpace(vocab, str(df["version"].iloc[0]), vecs)
        return self._tags  # type: ignore[return-value]

    def _profiles_df(self) -> pd.DataFrame | None:
        if self._profiles is False:
            p = self._path("profiles_file")
            pv = self.cfg.get("profile_version")
            filters = [("profile_version", "==", pv)] if pv else None
            self._profiles = self._read(p, filters=filters) if p.exists() else None
            if self._profiles is not None:
                rep = validate_frame(self._profiles, "profiles")
                if not rep.ok:
                    raise DataContractError(f"profiles 계약 위반: {rep.errors}")
        return self._profiles  # type: ignore[return-value]

    def _known_df(self, user_id: str) -> pd.DataFrame | None:
        """사용자 한 명의 들은 곡 (파일이 user_id 정렬이라 행 그룹 필터로 그 사용자만 읽는다)."""
        p = self._path("known_items_file")
        if not p.exists():
            return None
        return self._read(p, columns=["user_id", "artist_key", "track_key", "n_listens", "last_day"],
                               filters=[("user_id", "==", user_id)])

    def listening_summary(self, user_id: str, top: int = 10) -> pd.DataFrame | None:
        """TasteAgent 용: 사용자가 가장 많이 들은 아티스트 (기준 시점 이전)."""
        k = self._known_df(user_id)
        if k is None or k.empty:
            return None
        g = k.groupby("artist_key").agg(n_listens=("n_listens", "sum"), n_tracks=("track_key", "nunique"),
                                        last_day=("last_day", "max")).reset_index()
        return g.sort_values("n_listens", ascending=False).head(top)

    def profile(self, user_id: str, as_of: str | None = None) -> UserProfile | None:
        df = self._profiles_df()
        if df is None:
            return None
        rows = df[df["user_id"] == user_id]
        if as_of is not None:
            rows = rows[rows["as_of"].astype(str) <= str(as_of)]
        if rows.empty:
            return None
        r = rows.sort_values("as_of").iloc[-1]
        vec = None if r["profile_vec"] is None else np.asarray(r["profile_vec"], dtype=float)
        known_a = known_t = None
        k = self._known_df(user_id)
        if k is not None:
            known_a = set(k["artist_key"].dropna())
            known_t = set(k["track_key"].dropna())
        return UserProfile(
            user_id=user_id, as_of=str(r["as_of"]), n_valid_artist_days=int(r["n_valid_artist_days"]),
            profile_vec=vec, tag_vocab_version=r["tag_vocab_version"], profile_version=r["profile_version"],
            coverage=None if pd.isna(r["coverage"]) else float(r["coverage"]),
            known_artist_keys=known_a, known_track_keys=known_t,
        )


# ---------------------------------------------------------------- Fixture (합성)

FIXTURE_VOCAB = ["indie", "rock", "acoustic", "folk", "ambient", "electronic", "dance", "jazz", "lo-fi", "hip-hop", "pop"]

# (artist_key, name, tags, mood (valence, energy, acousticness) | None, prior (S_a, n_valid, k, status) | None)
_FIXTURE_ARTISTS = [
    ("fx:a01", "Rain Static", ["indie", "acoustic"], (0.35, 0.35, 0.70), (0.15, 120, 18, "observed")),
    ("fx:a02", "Gray Avenue", ["indie", "rock"], (0.40, 0.50, 0.40), (0.08, 80, 6, "observed")),
    ("fx:a03", "Lumen Choir", ["ambient", "electronic"], (0.40, 0.20, 0.50), (0.11, 40, 4, "observed")),
    ("fx:a04", "Paper Harbor", ["acoustic", "folk"], (0.45, 0.30, 0.85), (0.13, 60, 8, "observed")),
    ("fx:a05", "Neon Sprint", ["electronic", "dance"], (0.75, 0.90, 0.05), (0.07, 90, 6, "observed")),
    ("fx:a06", "Velvet Hours", ["jazz", "lo-fi"], (0.45, 0.30, 0.60), (0.12, 50, 6, "observed")),
    ("fx:a07", "Kick Theory", ["hip-hop"], (0.60, 0.75, 0.10), (0.09, 70, 6, "observed")),
    ("fx:a08", "Sunday Static", ["pop", "dance"], (0.80, 0.70, 0.20), (0.06, 100, 6, "observed")),
    ("fx:a09", "Slow Orbit", ["ambient"], (0.30, 0.15, 0.60), (0.10, 8, 1, "low_support")),
    ("fx:a10", "Brass Window", ["jazz"], (0.55, 0.45, 0.55), (0.14, 45, 7, "observed")),
    ("fx:a11", "Unknown Pier", ["indie", "folk"], (0.35, 0.40, 0.60), None),          # prior 미관측
    ("fx:a12", "No Tag Unit", [], None, (0.093, 2, 0, "low_support")),                # 태그·무드 없음
]
FIXTURE_MU = 0.093


def _fixture_catalog(with_duplicate: bool) -> pd.DataFrame:
    rows = []
    for ai, (akey, name, tags, mood, _) in enumerate(_FIXTURE_ARTISTS):
        for j in range(4):
            jitter = ((ai + j) % 3 - 1) * 0.04
            dur = 150 + ((ai * 37 + j * 53) % 150)            # 150~299초, 결정적
            v = e = a = None
            if mood is not None:
                v, e, a = (round(min(1, max(0, x + jitter)), 3) for x in mood)
            rows.append(dict(
                track_key=f"tr:fx{ai + 1:02d}{j + 1}", artist_key=akey, title=f"{name} No.{j + 1}",
                artist_name=name, duration_sec=float(dur), source="fixture", source_id=None,
                match_status="fixture", tags=list(tags) if tags else None,
                mood_source="fixture_tags" if mood else "none", valence=v, energy=e, acousticness=a,
                mood_confidence=0.5 if mood else None, version="fixture-v0",
            ))
    df = pd.DataFrame(rows)
    df.loc[df["track_key"] == "tr:fx013", "duration_sec"] = None       # 길이 결측
    df.loc[df["track_key"] == "tr:fx024", ["valence", "energy", "acousticness"]] = None   # 무드 결측
    df.loc[df["track_key"] == "tr:fx104", "match_status"] = "ambiguous"                   # 불명확 매칭
    if with_duplicate:   # T12: 같은 track_key 가 두 번 (서로 다른 메타데이터)
        dup = df[df["track_key"] == "tr:fx011"].copy()
        dup["title"] = "Rain Static No.1 (Live)"
        dup["duration_sec"] = 301.0
        df = pd.concat([df, dup], ignore_index=True)
    return df


def _tag_vec(tags: list[str], weights: dict[str, float] | None = None) -> np.ndarray | None:
    if not tags and not weights:
        return None
    v = np.zeros(len(FIXTURE_VOCAB))
    for t, w in (weights or {t: 1.0 for t in tags}).items():
        v[FIXTURE_VOCAB.index(t)] = w
    return v


class FixtureDataSource:
    """합성 카탈로그 48곡 / 아티스트 12명 / 페르소나 3명. 테스트·데모 전용."""

    PERSONAS = {
        # 기록 풍부: 인디·어쿠스틱 취향, 아는 아티스트/곡 있음
        "u_rich": dict(n=400, weights={"indie": 0.5, "acoustic": 0.4, "folk": 0.3, "ambient": 0.2, "jazz": 0.1},
                       known_artists={"fx:a01", "fx:a02", "fx:a04", "fx:a06"},
                       known_tracks={"tr:fx011", "tr:fx012", "tr:fx021", "tr:fx041", "tr:fx061"}),
        # 태그 없는 기록만 있음 (T11): 프로필 행은 있으나 벡터 없음
        "u_notag": dict(n=0, weights=None, known_artists=None, known_tracks=None),
        # u_sparse: 프로필 자체가 없음 (T01)
    }

    def __init__(self, with_duplicate: bool = False):
        self._catalog = _fixture_catalog(with_duplicate)
        self.data_version = "fixture-v0" + ("+dup" if with_duplicate else "")

    def catalog(self) -> pd.DataFrame:
        return self._catalog

    def artist_prior(self) -> pd.DataFrame:
        rows = [dict(artist_key=k, n_valid=p[1], k_sustained=p[2], S_a=p[0], global_mu=FIXTURE_MU, alpha=100,
                     prior_status=p[3], as_of="2025-01-01", version="full_all_labeled_fixture")
                for k, _, _, _, p in _FIXTURE_ARTISTS if p is not None]
        return pd.DataFrame(rows)

    def global_mu(self) -> float:
        return FIXTURE_MU

    def tag_space(self) -> TagSpace:
        vecs = {}
        for k, _, tags, _, _ in _FIXTURE_ARTISTS:
            v = _tag_vec(tags)
            if v is not None:
                vecs[k] = v
        return TagSpace(FIXTURE_VOCAB, "fixture-vocab-v0", vecs)

    def listening_summary(self, user_id: str, top: int = 10) -> pd.DataFrame | None:
        p = self.PERSONAS.get(user_id)
        if p is None or not p["known_tracks"]:
            return None
        cat = self._catalog.drop_duplicates("track_key")
        k = cat[cat["track_key"].isin(p["known_tracks"])]
        g = k.groupby("artist_key").agg(n_tracks=("track_key", "nunique")).reset_index()
        g["n_listens"] = g["n_tracks"] * 10
        g["last_day"] = "2024-12-31"
        return g.sort_values("n_listens", ascending=False).head(top)

    def profile(self, user_id: str, as_of: str | None = None) -> UserProfile | None:
        p = self.PERSONAS.get(user_id)
        if p is None:
            return None
        return UserProfile(
            user_id=user_id, as_of=as_of or "2025-01-01", n_valid_artist_days=p["n"],
            profile_vec=_tag_vec([], p["weights"]) if p["weights"] else None,
            tag_vocab_version="fixture-vocab-v0", profile_version="fixture-profile-v0",
            coverage=1.0 if p["weights"] else 0.0,
            known_artist_keys=p["known_artists"], known_track_keys=p["known_tracks"],
        )
