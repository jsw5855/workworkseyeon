"""3차: 기간별·감쇠 취향 프로필, 장기/최근 결합, 사용자별 신뢰도 정보, 오프라인 키트용 P 행렬.

기존 W4 프로필(`hamo.models.taste`)의 구조를 그대로 유지하고 아티스트 가중치만 바꾼다.

    profile_u = L2norm( Σ_a g(u, a) · v_a )      (v_a: W3 TF-IDF 아티스트 벡터, L2=1)

종류(kind)                 g(u, a)
------------------------  -----------------------------------------------------------------
full                       log1p(d_ua)                  d_ua = as_of 이전 청취 날 수 (= taste.build_profiles)
recent_{W}d (W=30/90/180)  log1p(d_ua^W)                d_ua^W = [as_of − W일, as_of) 안의 청취 날 수
decay_hl{h} (h=30/90/180)  log1p(Σ_day 2^(−Δ/h))        Δ = (as_of − day) 일 수, 항상 Δ ≥ 1

날짜 경계 (결정 L02: UTC day, half-open):
- day = 청취 시각의 UTC 날짜 (events.day_utc = CAST(ts_utc AS DATE)). 시간대 변환은 하지 않는다.
- as_of 는 날짜('YYYY-MM-DD')이고 **미포함**. day ≥ as_of 인 행은 미래(누수)다.
  pandas 입력에 그런 행이 있으면 기본으로 ValueError (on_future="drop" 이면 버리고 개수를 기록).
- Δ = as_of − day 이므로 쓰는 행은 모두 Δ ≥ 1. 기간 W 는 1 ≤ Δ ≤ W, 즉 day ∈ [as_of − W, as_of).
  예) as_of=2025-01-01, W=30 → 2024-12-02 포함, 2024-12-01 제외, 2024-12-31 포함, 2025-01-01 제외.
- 감쇠: 하루 전(Δ=1) 청취 가중치 2^(−1/h), Δ=h 이면 그 절반. h → ∞ 이면 Σ 2^(−Δ/h) → d_ua 라서
  decay 프로필은 full 프로필로 수렴한다 (테스트로 확인). 청취 수가 아니라 '청취한 날'을 센다(W01·I08 c 와 동일, 상한 없음).

프로필이 없는 경우: 해당 종류의 근거(태그 벡터가 있는 아티스트의 가중치)가 없으면 벡터는 **None** 이다.
영벡터를 취향으로 쓰지 않는다. P 행렬에서는 그 사용자 행이 NaN.

coverage 는 **태그 커버리지**(태그 벡터가 있는 아티스트의 artist-day 비율)일 뿐 취향 추정의 정확도가 아니다.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse

from hamo.models import taste

WINDOWS: tuple[int, ...] = (30, 90, 180)
HALF_LIVES: tuple[int, ...] = (30, 90, 180)
KIND_FULL = "full"

DAY_POLICY = ("UTC day (day_utc = CAST(ts_utc AS DATE)), half-open: as_of 미포함; "
              "Δ = as_of − day (일, ≥1); recent_W = 1 ≤ Δ ≤ W (day ∈ [as_of−W, as_of)); "
              "decay 가중치 2^(−Δ/h) 를 청취 날마다 합산 후 log1p")
COVERAGE_NOTE = "coverage = 태그 벡터가 있는 아티스트의 artist-day 비율 (태그 커버리지). 취향 정확도가 아님."


def recent_kind(w: int) -> str:
    return f"recent_{int(w)}d"


def decay_kind(h: int) -> str:
    return f"decay_hl{int(h)}"


def all_kinds(windows: Sequence[int] = WINDOWS, half_lives: Sequence[int] = HALF_LIVES) -> list[str]:
    return [KIND_FULL] + [recent_kind(w) for w in windows] + [decay_kind(h) for h in half_lives]


def _weight_col(kind: str) -> str:
    """aggregate 결과에서 각 종류의 원 가중치 열 (log1p 이전)."""
    if kind == KIND_FULL:
        return "days"
    if kind.startswith("recent_") and kind.endswith("d"):
        return f"days_{kind[len('recent_'):]}"
    if kind.startswith("decay_hl"):
        return f"dsum_hl{kind[len('decay_hl'):]}"
    raise ValueError(f"알 수 없는 프로필 종류: {kind}")


def _parse_as_of(as_of: str) -> pd.Timestamp:
    ts = pd.Timestamp(as_of)
    if ts.tzinfo is not None or ts != ts.normalize():
        raise ValueError(f"as_of 는 시간대 없는 날짜('YYYY-MM-DD')여야 함: {as_of!r}")
    return ts


def _to_utc_day(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s)
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_convert("UTC").dt.tz_localize(None)
    return d.dt.normalize()


# ---------------------------------------------------------------- (user, artist) 집계

def future_rows(days: pd.DataFrame, as_of: str) -> pd.Series:
    """누수 검사: day_utc ≥ as_of 인 행 (True = 미래)."""
    return _to_utc_day(days["day_utc"]) >= _parse_as_of(as_of)


def aggregate_user_artist(days: pd.DataFrame, as_of: str, windows: Sequence[int] = WINDOWS,
                          half_lives: Sequence[int] = HALF_LIVES, on_future: str = "raise") -> pd.DataFrame:
    """(user, artist, day) 행 → (user, artist) 별 full/기간/감쇠 원 가중치.

    입력 열: user_id, artist_key, day_utc (날짜 또는 UTC 시각), 선택 n_listens (그 날 청취 수; 없으면 행 수를 센다).
    같은 (user, artist, day) 가 여러 행이어도 날은 한 번만 센다.
    on_future: "raise"(기본) — day ≥ as_of 행이 있으면 ValueError, "drop" — 버리고 결과 attrs["dropped_future_rows"] 에 기록.
    반환 열: user_id, artist_key, days, n_listens, days_{W}d..., dsum_hl{h}...
    """
    ao = _parse_as_of(as_of)
    df = days[["user_id", "artist_key", "day_utc"] + (["n_listens"] if "n_listens" in days.columns else [])].copy()
    df["day_utc"] = _to_utc_day(df["day_utc"])
    fut = df["day_utc"] >= ao
    n_fut = int(fut.sum())
    if n_fut and on_future == "raise":
        raise ValueError(f"누수: day_utc ≥ as_of({as_of}) 인 행 {n_fut}개. 기준 시점 이전 청취만 넣을 것")
    if on_future not in ("raise", "drop"):
        raise ValueError(f"on_future 는 'raise' 또는 'drop': {on_future!r}")
    df = df[~fut]
    if "n_listens" not in df.columns:
        df["n_listens"] = 1
    d = (df.groupby(["user_id", "artist_key", "day_utc"], sort=False, as_index=False)
           .agg(n_listens=("n_listens", "sum")))
    delta = (ao - d["day_utc"]).dt.days.astype(np.int64)     # ≥ 1
    cols = {}
    for w in windows:
        cols[f"days_{int(w)}d"] = (delta <= int(w)).astype(np.int64)
    for h in half_lives:
        cols[f"dsum_hl{int(h)}"] = np.power(2.0, -delta.to_numpy(np.float64) / float(h))
    d = d.assign(days=1, **cols)
    agg = {"days": "sum", "n_listens": "sum", **{c: "sum" for c in cols}}
    out = d.groupby(["user_id", "artist_key"], as_index=False).agg(agg)
    out["days"] = out["days"].astype(np.int64)
    for w in windows:
        out[f"days_{int(w)}d"] = out[f"days_{int(w)}d"].astype(np.int64)
    out = out.sort_values(["user_id", "artist_key"], ignore_index=True)
    out.attrs["as_of"] = as_of
    out.attrs["dropped_future_rows"] = n_fut
    return out


def aggregate_user_artist_sql(con: duckdb.DuckDBPyConnection, events: Path, as_of: str,
                              windows: Sequence[int] = WINDOWS, half_lives: Sequence[int] = HALF_LIVES,
                              start: str | None = None) -> pd.DataFrame:
    """events.parquet 에서 aggregate_user_artist 와 같은 열을 duckdb 로 계산한다.

    경계: day_utc < DATE as_of (미포함). start 가 있으면 day_utc ≥ DATE start 도 건다 (full 도 그 범위로 바뀌므로
    taste_*_v1 과 비교할 때는 start=None). 기간 W 는 datediff('day', day_utc, as_of) ≤ W.
    """
    _parse_as_of(as_of)
    lo = f"AND day_utc >= DATE '{_parse_as_of(start).date()}'" if start else ""
    dd = f"datediff('day', day_utc, DATE '{as_of}')"
    wcols = "".join(f", (count(*) FILTER (WHERE {dd} <= {int(w)}))::BIGINT AS days_{int(w)}d" for w in windows)
    hcols = "".join(f", sum(pow(2.0, -({dd})::DOUBLE / {float(h)})) AS dsum_hl{int(h)}" for h in half_lives)
    df = con.execute(f"""
        WITH d AS (
            SELECT user_id, artist_key, day_utc, count(*)::BIGINT AS n_listens
            FROM read_parquet('{Path(events).as_posix()}')
            WHERE day_utc < DATE '{as_of}' {lo}
            GROUP BY ALL)
        SELECT user_id, artist_key, count(*)::BIGINT AS days, sum(n_listens)::BIGINT AS n_listens{wcols}{hcols}
        FROM d GROUP BY ALL ORDER BY user_id, artist_key
    """).df()
    df.attrs["as_of"] = as_of
    df.attrs["dropped_future_rows"] = 0
    return df


def count_future_rows_sql(con: duckdb.DuckDBPyConnection, events: Path, as_of: str) -> int:
    """events.parquet 에서 day_utc ≥ as_of 인 행 수 (집계에서는 제외되며, 기록용)."""
    _parse_as_of(as_of)
    return int(con.execute(f"SELECT count(*) FROM read_parquet('{Path(events).as_posix()}') "
                           f"WHERE day_utc >= DATE '{as_of}'").fetchone()[0])


# ---------------------------------------------------------------- 프로필

def weighted_profiles(users: Sequence[str], agg: pd.DataFrame, weight_col: str, amat: sparse.csr_matrix,
                      arow: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """U = L2norm(Σ_a log1p(agg[weight_col]) · v_a). 반환: U (프로필 없는 행 0), has (bool), evidence.

    evidence = 태그 벡터가 있는 아티스트의 원 가중치 합 (recent: 기간 안 유효 artist-day, decay: 감쇠 artist-day).
    """
    urow = {u: i for i, u in enumerate(users)}
    m = agg.artist_key.isin(arow) & (agg[weight_col] > 0)
    has_rows = agg[m]
    ui = has_rows.user_id.map(urow).to_numpy()
    w = sparse.csr_matrix((np.log1p(has_rows[weight_col].to_numpy(np.float32)), (ui, has_rows.artist_key.map(arow).to_numpy())),
                          shape=(len(users), amat.shape[0]))
    U = np.asarray((w @ amat).todense(), dtype=np.float32)
    norm = np.linalg.norm(U, axis=1, keepdims=True)
    U = np.divide(U, norm, out=np.zeros_like(U), where=norm > 0)
    evidence = np.bincount(ui, weights=has_rows[weight_col].to_numpy(np.float64), minlength=len(users))
    return U, norm.ravel() > 0, evidence


@dataclass
class ProfileSet:
    """한 기준 시점의 사용자별 프로필 묶음. vecs[kind] 는 len(users) x V (프로필 없는 행은 0, has 로 구분)."""
    as_of: str
    users: list[str]
    vecs: dict[str, np.ndarray]
    has: dict[str, np.ndarray]
    evidence: dict[str, np.ndarray]
    stats: pd.DataFrame                       # user_id 인덱스, reliability_frame 결과
    windows: tuple[int, ...] = WINDOWS
    half_lives: tuple[int, ...] = HALF_LIVES
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if not self.index:
            self.index = {u: i for i, u in enumerate(self.users)}

    @property
    def kinds(self) -> list[str]:
        return list(self.vecs)

    def vector(self, user_id: str, kind: str = KIND_FULL) -> np.ndarray | None:
        i = self.index.get(user_id)
        if i is None or not self.has[kind][i]:
            return None
        return self.vecs[kind][i]

    def reliability(self, user_id: str) -> dict | None:
        if user_id not in self.index:
            return None
        return reliability_dict(self.stats.loc[user_id], self.windows, self.half_lives, self.as_of)


def build_profile_set(agg: pd.DataFrame, amat: sparse.csr_matrix, arow: dict[str, int],
                      kinds: Iterable[str] | None = None, windows: Sequence[int] = WINDOWS,
                      half_lives: Sequence[int] = HALF_LIVES, as_of: str | None = None) -> ProfileSet:
    """aggregate_user_artist(_sql) 결과로 종류별 프로필을 만든다.

    full 은 taste.build_profiles 를 그대로 호출한다 (기존 taste_*_v1 과 같은 값 보장).
    사용자 목록 = as_of 이전 청취가 있는 모든 사용자 (태그 없는 사용자도 포함, 벡터는 None).
    """
    kinds = list(kinds) if kinds is not None else all_kinds(windows, half_lives)
    if KIND_FULL not in kinds:
        kinds = [KIND_FULL] + kinds
    users, U_full, st = taste.build_profiles(agg[["user_id", "artist_key", "days"]], amat, arow)
    users = list(users)
    vecs = {KIND_FULL: U_full}
    has = {KIND_FULL: st["n_valid_artist_days"].to_numpy() > 0}
    has[KIND_FULL] &= np.linalg.norm(U_full, axis=1) > 0
    evidence = {KIND_FULL: st["n_valid_artist_days"].to_numpy(np.float64)}
    for k in kinds:
        if k == KIND_FULL:
            continue
        U, h, ev = weighted_profiles(users, agg, _weight_col(k), amat, arow)
        vecs[k], has[k], evidence[k] = U, h, ev
    as_of = as_of or agg.attrs.get("as_of", "")
    stats = reliability_frame(agg, arow, users, vecs, has, windows, half_lives)
    return ProfileSet(as_of=as_of, users=users, vecs=vecs, has=has, evidence=evidence, stats=stats,
                      windows=tuple(int(w) for w in windows), half_lives=tuple(int(h) for h in half_lives))


# ---------------------------------------------------------------- 신뢰도 정보

def reliability_frame(agg: pd.DataFrame, arow: dict[str, int], users: Sequence[str], vecs: dict[str, np.ndarray],
                      has: dict[str, np.ndarray], windows: Sequence[int] = WINDOWS,
                      half_lives: Sequence[int] = HALF_LIVES) -> pd.DataFrame:
    """사용자별 신뢰도 수치 (user_id 인덱스). 모두 as_of 이전, artist-day 기준.

    n_artist_days_total / n_valid_artist_days / coverage(태그 커버리지, 총 0 이면 NaN)
    n_listens_total / n_listens_valid (n_listens 열이 있을 때)
    n_artists / n_artists_valid, top_artist_share = max_a d_ua / Σ_a d_ua (태그 무관)
    artist_entropy = −Σ p_a ln p_a (p_a = d_ua / Σ d_ua, 자연로그), artist_entropy_norm = entropy / ln(n_artists) (n_artists ≥ 2)
    recent_artist_days_{W}d (태그 무관), recent_valid_artist_days_{W}d (태그 있는 아티스트만 = recent 벡터의 근거)
    cos_full_{kind} = cos(full, kind) (둘 다 있을 때)
    """
    a = agg.copy()
    a["_valid"] = a.artist_key.isin(arow)
    g = a.groupby("user_id")
    st = pd.DataFrame(index=pd.Index(list(users), name="user_id"))
    st["n_artist_days_total"] = g.days.sum()
    st["n_valid_artist_days"] = a[a._valid].groupby("user_id").days.sum()
    st["n_valid_artist_days"] = st["n_valid_artist_days"].fillna(0)
    st["coverage"] = st.n_valid_artist_days / st.n_artist_days_total.where(st.n_artist_days_total > 0)
    if "n_listens" in a.columns and a["n_listens"].notna().all():
        st["n_listens_total"] = g.n_listens.sum()
        st["n_listens_valid"] = a[a._valid].groupby("user_id").n_listens.sum()
        st["n_listens_valid"] = st["n_listens_valid"].fillna(0)
    else:
        st["n_listens_total"] = np.nan
        st["n_listens_valid"] = np.nan
    st["n_artists"] = g.artist_key.nunique()
    st["n_artists_valid"] = a[a._valid].groupby("user_id").artist_key.nunique()
    st["n_artists_valid"] = st["n_artists_valid"].fillna(0)
    tot = a.user_id.map(st.n_artist_days_total)
    p = a.days / tot
    st["top_artist_share"] = g.days.max() / st.n_artist_days_total
    st["artist_entropy"] = (-(p * np.log(p))).groupby(a.user_id).sum()
    st["artist_entropy_norm"] = st.artist_entropy / np.log(st.n_artists.where(st.n_artists >= 2))
    for w in windows:
        c = f"days_{int(w)}d"
        st[f"recent_artist_days_{int(w)}d"] = g[c].sum()
        st[f"recent_valid_artist_days_{int(w)}d"] = a[a._valid].groupby("user_id")[c].sum()
        st[f"recent_valid_artist_days_{int(w)}d"] = st[f"recent_valid_artist_days_{int(w)}d"].fillna(0)
    U0, h0 = vecs[KIND_FULL], has[KIND_FULL]
    for k in vecs:
        if k == KIND_FULL:
            continue
        cos = np.einsum("ij,ij->i", U0.astype(np.float64), vecs[k].astype(np.float64))
        st[f"cos_full_{k}"] = np.where(h0 & has[k], cos, np.nan)
    int_cols = ["n_artist_days_total", "n_valid_artist_days", "n_artists", "n_artists_valid"] + \
               [f"{p_}_{int(w)}d" for w in windows for p_ in ("recent_artist_days", "recent_valid_artist_days")]
    for c in int_cols:
        st[c] = st[c].fillna(0).astype(np.int64)
    return st


def _num(x):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def reliability_dict(row: pd.Series, windows: Sequence[int] = WINDOWS, half_lives: Sequence[int] = HALF_LIVES,
                     as_of: str | None = None) -> dict:
    """reliability_frame 한 행 → UserProfile.reliability 용 dict (NaN → None)."""
    nlt = _num(row.get("n_listens_total"))
    nlv = _num(row.get("n_listens_valid"))
    out = {
        "as_of": as_of,
        "day_policy": DAY_POLICY,
        "n_artist_days_total": int(row["n_artist_days_total"]),
        "n_valid_artist_days": int(row["n_valid_artist_days"]),
        "coverage": _num(row["coverage"]),
        "coverage_note": COVERAGE_NOTE,
        "n_listens_total": None if nlt is None else int(nlt),
        "n_listens_valid": None if nlv is None else int(nlv),
        "n_artists": int(row["n_artists"]),
        "n_artists_valid": int(row["n_artists_valid"]),
        "top_artist_share": _num(row["top_artist_share"]),
        "artist_entropy": _num(row["artist_entropy"]),
        "artist_entropy_norm": _num(row["artist_entropy_norm"]),
        "recent_artist_days": {recent_kind(w): int(row[f"recent_artist_days_{int(w)}d"]) for w in windows},
        "recent_valid_artist_days": {recent_kind(w): int(row[f"recent_valid_artist_days_{int(w)}d"]) for w in windows},
        "cos_full": {k: _num(row[f"cos_full_{k}"])
                     for k in [recent_kind(w) for w in windows] + [decay_kind(h) for h in half_lives]
                     if f"cos_full_{k}" in row.index},
    }
    return out


def user_profile_fields(pset: ProfileSet, user_id: str, kinds: Iterable[str] | None = None) -> dict:
    """UserProfile 3차 선택 필드: n_artist_days_total, recent_vecs, reliability.

    recent_vecs 에는 벡터가 있는 종류만 넣는다 (근거 없는 종류는 빠지고 reliability 로 이유를 알 수 있다).
    하나도 없으면 None. 기록이 없는 사용자는 세 필드 모두 None.
    """
    if user_id not in pset.index:
        return {"n_artist_days_total": None, "recent_vecs": None, "reliability": None}
    kinds = [k for k in (kinds or pset.kinds) if k != KIND_FULL]
    rv = {k: pset.vector(user_id, k).astype(float) for k in kinds if pset.vector(user_id, k) is not None}
    rel = pset.reliability(user_id)
    return {"n_artist_days_total": rel["n_artist_days_total"], "recent_vecs": rv or None, "reliability": rel}


# ---------------------------------------------------------------- 장기/최근 결합

def _unit_or_none(v) -> np.ndarray | None:
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v)) if v.size else 0.0
    if not np.isfinite(n) or n <= 0:
        return None
    return v / n


def combine_profiles(long_vec, recent_vec, beta: float, min_recent_artist_days: float,
                     recent_artist_days: float | None = None, *, coverage_aware: bool = False,
                     recent_coverage: float | None = None) -> tuple[np.ndarray | None, dict]:
    """장기 + 최근 취향 결합: L2norm((1−β')·long + β'·recent). 장기 벡터는 버리지 않는다.

    - recent 가 None/영벡터 → 장기만 (status long_only_no_recent)
    - recent_artist_days(최근 기간 유효 artist-day; None=모름) < min_recent_artist_days → 장기만 (long_only_low_recent_evidence)
    - coverage_aware=True (기본 꺼짐, 검증 안 된 휴리스틱): β' = β · clip(recent_coverage, 0, 1).
      최근 기간의 태그 커버리지가 낮으면 최근 벡터가 적은 근거로 만들어졌으므로 비중을 줄인다. recent_coverage 가 None 이면 β 유지.
    - long 이 None (태그 근거 전혀 없음) 이고 최근 근거가 충분하면 최근만 (recent_only_no_long), 아니면 None (no_profile).
    반환: (벡터 또는 None, {"status", "beta", "beta_used", "recent_artist_days", "min_recent_artist_days"}).
    """
    if not 0.0 <= float(beta) <= 1.0:
        raise ValueError(f"beta 는 [0, 1]: {beta}")
    lv, rv = _unit_or_none(long_vec), _unit_or_none(recent_vec)
    enough = recent_artist_days is not None and float(recent_artist_days) >= float(min_recent_artist_days)
    if min_recent_artist_days <= 0 and recent_artist_days is None:
        enough = True
    b = float(beta)
    if coverage_aware and recent_coverage is not None and np.isfinite(recent_coverage):
        b *= float(np.clip(recent_coverage, 0.0, 1.0))
    info = {"beta": float(beta), "beta_used": 0.0, "recent_artist_days": recent_artist_days,
            "min_recent_artist_days": min_recent_artist_days}
    if lv is None:
        if rv is not None and enough:
            return rv, {**info, "status": "recent_only_no_long", "beta_used": 1.0}
        return None, {**info, "status": "no_profile"}
    if rv is None:
        return lv, {**info, "status": "long_only_no_recent"}
    if not enough:
        return lv, {**info, "status": "long_only_low_recent_evidence"}
    if b <= 0:
        return lv, {**info, "status": "long_only_beta_zero"}
    mix = _unit_or_none((1.0 - b) * lv + b * rv)
    if mix is None:
        return lv, {**info, "status": "long_only_zero_mix"}
    return mix, {**info, "status": "combined", "beta_used": b}


def combine_matrix(U_long: np.ndarray, has_long: np.ndarray, U_recent: np.ndarray, has_recent: np.ndarray,
                   recent_evidence: np.ndarray, beta, min_recent_artist_days: float
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """combine_profiles 의 행렬판 (사용자 행 단위, beta 는 스칼라 또는 사용자별 배열). 반환: U, has, status(str 배열)."""
    n = U_long.shape[0]
    b = np.broadcast_to(np.asarray(beta, dtype=np.float64), (n,))
    if np.any((b < 0) | (b > 1)):
        raise ValueError("beta 는 [0, 1]")
    enough = np.asarray(recent_evidence, dtype=np.float64) >= float(min_recent_artist_days)
    hl, hr = np.asarray(has_long, bool), np.asarray(has_recent, bool)
    status = np.full(n, "no_profile", dtype=object)
    status[hl & ~hr] = "long_only_no_recent"
    status[hl & hr & ~enough] = "long_only_low_recent_evidence"
    status[hl & hr & enough & (b <= 0)] = "long_only_beta_zero"
    comb = hl & hr & enough & (b > 0)
    status[comb] = "combined"
    ronly = ~hl & hr & enough
    status[ronly] = "recent_only_no_long"
    U = np.where(hl[:, None], U_long, 0.0).astype(np.float64)
    mix = (1 - b[:, None]) * U_long + b[:, None] * U_recent
    U[comb] = mix[comb]
    U[ronly] = U_recent[ronly]
    norm = np.linalg.norm(U, axis=1, keepdims=True)
    U = np.divide(U, norm, out=np.zeros_like(U), where=norm > 0).astype(np.float32)
    return U, norm.ravel() > 0, status


# ---------------------------------------------------------------- P 행렬 (오프라인 키트)

def candidate_matrix(amat: sparse.csr_matrix, arow: dict[str, int], cand_keys: Sequence[str]) -> sparse.csr_matrix:
    """후보 아티스트 순서대로 태그 벡터 행을 뽑는다 (run_w4: A = amat[[arow[a] for a in cand.artist_key]]).
    태그 벡터 없는 후보가 있으면 KeyError (run_w4 처럼 후보를 먼저 arow 로 거를 것)."""
    missing = [a for a in cand_keys if a not in arow]
    if missing:
        raise KeyError(f"태그 벡터 없는 후보 {len(missing)}개 (예: {missing[:3]})")
    return amat[[arow[a] for a in cand_keys]]


def p_matrix(U: np.ndarray, has: np.ndarray, A) -> np.ndarray:
    """P = U @ A.T (cos, U·A 모두 L2=1). 프로필 없는 사용자 행은 NaN. run_w4 cmd_evaluate 와 같은 계산."""
    Ad = A.toarray() if sparse.issparse(A) else np.asarray(A)
    if Ad.shape[0] == 0:
        P = np.zeros((U.shape[0], 0), dtype=np.float32)
    else:
        P = np.asarray(U @ Ad.T, dtype=np.float32)
    P[~np.asarray(has, bool)] = np.nan
    return P


def p_matrices(pset: ProfileSet, users: Sequence[str], A, kinds: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """users 순서(키트의 사용자 순서)로 종류별 P. pset 에 없는 사용자(기준 시점 전 기록 없음)도 NaN 행."""
    kinds = list(kinds or pset.kinds)
    idx = np.array([pset.index.get(u, -1) for u in users], dtype=np.int64)
    found = idx >= 0
    V = next(iter(pset.vecs.values())).shape[1]
    out = {}
    for k in kinds:
        U = np.zeros((len(users), V), dtype=np.float32)
        has = np.zeros(len(users), dtype=bool)
        U[found] = pset.vecs[k][idx[found]]
        has[found] = pset.has[k][idx[found]]
        out[k] = p_matrix(U, has, A)
    return out


def evidence_for(pset: ProfileSet, users: Sequence[str], kind: str) -> np.ndarray:
    """users 순서의 근거량 (R5 의 n_30d 등). 기록 없는 사용자는 0."""
    idx = np.array([pset.index.get(u, -1) for u in users], dtype=np.int64)
    out = np.zeros(len(users))
    out[idx >= 0] = pset.evidence[kind][idx[idx >= 0]]
    return out


# ---------------------------------------------------------------- 저장 형식 (scripts/build_taste_profiles.py)

def profile_rows(pset: ProfileSet, tag_vocab_version: str, version_prefix: str) -> pd.DataFrame:
    """long 형식: (user_id, as_of, profile_kind) 당 한 행. full 이 아닌 종류만 (full 은 기존 profiles.parquet)."""
    rows = []
    for k in pset.kinds:
        if k == KIND_FULL:
            continue
        U, h, ev = pset.vecs[k], pset.has[k], pset.evidence[k]
        for i, u in enumerate(pset.users):
            rows.append({"user_id": u, "as_of": pset.as_of, "profile_kind": k,
                         "evidence_artist_days": float(ev[i]), "tag_vocab_version": tag_vocab_version,
                         "profile_vec": U[i].tolist() if h[i] else None,
                         "profile_version": f"{version_prefix}_{k}"})
    return pd.DataFrame(rows)


def reliability_rows(pset: ProfileSet, version_prefix: str) -> pd.DataFrame:
    rows = []
    for u in pset.users:
        rel = pset.reliability(u)
        rows.append({"user_id": u, "as_of": pset.as_of, "n_artist_days_total": rel["n_artist_days_total"],
                     "n_valid_artist_days": rel["n_valid_artist_days"], "coverage": rel["coverage"],
                     "profile_version": version_prefix,
                     "reliability_json": json.dumps(rel, ensure_ascii=False)})
    return pd.DataFrame(rows)


def fields_from_rows(vec_rows: pd.DataFrame, rel_row: pd.Series | dict | None) -> dict:
    """저장된 행(한 사용자·한 as_of)에서 UserProfile 3차 필드를 복원한다."""
    rv = {r.profile_kind: np.asarray(r.profile_vec, dtype=float) for r in vec_rows.itertuples()
          if r.profile_vec is not None}
    if rel_row is None:
        return {"n_artist_days_total": None, "recent_vecs": rv or None, "reliability": None}
    rel = json.loads(rel_row["reliability_json"])
    return {"n_artist_days_total": int(rel["n_artist_days_total"]), "recent_vecs": rv or None, "reliability": rel}
