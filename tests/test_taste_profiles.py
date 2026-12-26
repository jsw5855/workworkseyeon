"""3차 기간별·감쇠 취향 프로필 테스트. 합성 fixture만 사용 — 실제 데이터 결과 아님."""

import importlib.util
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from hamo.models import taste
from hamo.models import taste_profiles as tp

AS_OF = "2025-01-01"
VOCAB = ["t0", "t1", "t2"]


def _space():
    # A=[1,0,0], B=[0,1,0], C=[.6,0,.8] (L2=1). X 는 태그 벡터 없음.
    vec = pd.DataFrame({"artist_key": ["A", "B", "C", "C"], "tag": ["t0", "t1", "t0", "t2"],
                        "weight": [1.0, 1.0, 0.6, 0.8], "version": "syn"})
    return taste.artist_matrix(vec, VOCAB)


AMAT, AROW = _space()

# u1: 손계산 예시. u2: 태그 없는 아티스트만. u3: 오래된 청취만(180일 밖). u4: 오래전 A 다수 + 최근 B.
DAYS = pd.DataFrame([
    ("u1", "A", "2024-12-31", 2), ("u1", "A", "2024-12-01", 1), ("u1", "A", "2024-06-01", 1),
    ("u1", "B", "2024-12-20", 1), ("u1", "X", "2024-12-25", 3),
    ("u2", "X", "2024-12-30", 5),
    ("u3", "C", "2023-03-01", 1), ("u3", "A", "2023-04-01", 2),
    *[("u4", "A", f"2023-0{m}-1{d}", 1) for m in range(1, 7) for d in range(5)],
    ("u4", "B", "2024-12-28", 1), ("u4", "B", "2024-12-29", 1),
], columns=["user_id", "artist_key", "day_utc", "n_listens"])


@pytest.fixture(scope="module")
def agg():
    return tp.aggregate_user_artist(DAYS, AS_OF)


@pytest.fixture(scope="module")
def pset(agg):
    return tp.build_profile_set(agg, AMAT, AROW)


# ------------------------------------------------------------ 회귀: 기존 W4 프로필과 동일

def test_full_equals_taste_build_profiles_via_sql(tmp_path):
    ev = DAYS.loc[DAYS.index.repeat(DAYS.n_listens)].copy()
    ev["ts_utc"] = pd.to_datetime(ev.day_utc) + pd.to_timedelta(np.arange(len(ev)) % 7, unit="h")
    fut = pd.DataFrame({"user_id": ["u1"], "artist_key": ["B"], "ts_utc": [pd.Timestamp("2025-01-01 00:00:00")]})
    ev = pd.concat([ev[["user_id", "artist_key", "ts_utc"]], fut], ignore_index=True)
    path = tmp_path / "events.parquet"
    con = duckdb.connect()
    con.register("ev", ev)
    con.execute(f"COPY (SELECT *, CAST(ts_utc AS DATE) AS day_utc FROM ev) TO '{path.as_posix()}' (FORMAT parquet)")

    uad = taste.user_artist_days(con, path, AS_OF)
    users0, U0, st0 = taste.build_profiles(uad, AMAT, AROW)
    sql_agg = tp.aggregate_user_artist_sql(con, path, AS_OF)
    ps = tp.build_profile_set(sql_agg, AMAT, AROW)
    assert ps.users == list(users0)
    np.testing.assert_array_equal(ps.vecs[tp.KIND_FULL], U0)
    assert tp.count_future_rows_sql(con, path, AS_OF) == 1

    # pandas 경로와 SQL 경로가 같은 집계를 낸다
    pd_agg = tp.aggregate_user_artist(DAYS, AS_OF)
    cols = ["days", "n_listens"] + [f"days_{w}d" for w in tp.WINDOWS] + [f"dsum_hl{h}" for h in tp.HALF_LIVES]
    m = pd_agg.merge(sql_agg, on=["user_id", "artist_key"], suffixes=("_p", "_s"))
    assert len(m) == len(pd_agg) == len(sql_agg)
    for c in cols:
        np.testing.assert_allclose(m[f"{c}_p"].astype(float), m[f"{c}_s"].astype(float), rtol=1e-12)
    ps2 = tp.build_profile_set(pd_agg, AMAT, AROW)
    for k in ps.kinds:
        np.testing.assert_allclose(ps.vecs[k], ps2.vecs[k], atol=1e-6)


# ------------------------------------------------------------ 날짜 경계·누수

def test_window_boundaries_half_open():
    rows = pd.DataFrame({"user_id": "u", "artist_key": "A",
                         "day_utc": ["2024-12-02", "2024-12-01", "2024-12-31", "2024-10-03", "2024-10-02"]})
    a = tp.aggregate_user_artist(rows, AS_OF, windows=(30, 90), half_lives=())
    # 30일: [2024-12-02, 2025-01-01) → 12-02(Δ=30)·12-31(Δ=1) 포함, 12-01(Δ=31) 제외
    assert int(a.days_30d.iloc[0]) == 2
    # 90일: [2024-10-03, 2025-01-01) → 10-03(Δ=90) 포함, 10-02(Δ=91) 제외
    assert int(a.days_90d.iloc[0]) == 4
    assert int(a.days.iloc[0]) == 5


def test_as_of_excluded_and_leakage_guard():
    rows = pd.DataFrame({"user_id": "u", "artist_key": "A", "day_utc": ["2024-12-31", "2025-01-01", "2025-03-01"]})
    assert tp.future_rows(rows, AS_OF).tolist() == [False, True, True]
    with pytest.raises(ValueError, match="누수"):
        tp.aggregate_user_artist(rows, AS_OF)
    a = tp.aggregate_user_artist(rows, AS_OF, on_future="drop")
    assert a.attrs["dropped_future_rows"] == 2
    assert int(a.days.iloc[0]) == 1 and int(a.days_30d.iloc[0]) == 1


def test_utc_timestamps_use_utc_day():
    # 2024-12-31T23:30-05:00 = 2025-01-01T04:30Z → 미래
    rows = pd.DataFrame({"user_id": "u", "artist_key": "A",
                         "day_utc": pd.to_datetime(["2024-12-31T23:30:00-05:00"]).tz_convert("UTC")})
    with pytest.raises(ValueError):
        tp.aggregate_user_artist(rows, AS_OF)


def test_as_of_must_be_date():
    with pytest.raises(ValueError):
        tp.aggregate_user_artist(DAYS, "2025-01-01 12:00")


# ------------------------------------------------------------ 감쇠

def test_decay_weight_monotone_and_half_life():
    rows = pd.DataFrame({"user_id": ["u"] * 4, "artist_key": ["d1", "d30", "d90", "d300"],
                         "day_utc": ["2024-12-31", "2024-12-02", "2024-10-03", "2024-03-07"]})
    a = tp.aggregate_user_artist(rows, AS_OF, windows=(), half_lives=(30, 90)).set_index("artist_key")
    w30 = a.loc[["d1", "d30", "d90", "d300"], "dsum_hl30"].to_numpy()
    assert np.all(np.diff(w30) < 0)                        # 오래될수록 작다
    assert a.loc["d30", "dsum_hl30"] == pytest.approx(0.5)   # Δ = h → 절반
    assert a.loc["d1", "dsum_hl30"] == pytest.approx(2 ** (-1 / 30))
    assert np.all(a.dsum_hl90.to_numpy() >= a.dsum_hl30.to_numpy())   # 반감기가 길수록 크다


def test_decay_limit_equals_full(agg):
    big = tp.aggregate_user_artist(DAYS, AS_OF, windows=(), half_lives=(10 ** 9,))
    ps = tp.build_profile_set(big, AMAT, AROW, windows=(), half_lives=(10 ** 9,))
    np.testing.assert_allclose(ps.vecs[tp.decay_kind(10 ** 9)], ps.vecs[tp.KIND_FULL], atol=1e-6)


def test_decay_tilts_to_recent(pset):
    b = np.array([0, 1, 0], dtype=np.float32)
    full, d30, r30 = (pset.vector("u4", k) for k in (tp.KIND_FULL, "decay_hl30", "recent_30d"))
    assert full @ b < pset.vector("u4", "decay_hl180") @ b < d30 @ b
    np.testing.assert_allclose(r30, b, atol=1e-6)          # 최근 30일엔 B 만


# ------------------------------------------------------------ 근거 없는 사용자 → None

def test_empty_users_get_none(pset):
    assert all(pset.vector("u2", k) is None for k in pset.kinds)       # 태그 없는 아티스트만
    assert pset.vector("u3", tp.KIND_FULL) is not None
    assert all(pset.vector("u3", tp.recent_kind(w)) is None for w in tp.WINDOWS)
    assert pset.vector("u3", "decay_hl30") is not None                  # 감쇠는 0 이 되지 않음
    assert pset.vector("nobody") is None and pset.reliability("nobody") is None
    f = tp.user_profile_fields(pset, "u3")
    assert set(f["recent_vecs"]) == {tp.decay_kind(h) for h in tp.HALF_LIVES}
    assert tp.user_profile_fields(pset, "u2")["recent_vecs"] is None
    assert tp.user_profile_fields(pset, "nobody") == {"n_artist_days_total": None, "recent_vecs": None,
                                                       "reliability": None}


# ------------------------------------------------------------ 신뢰도 (손계산)

def test_reliability_hand_computed(pset):
    r = pset.reliability("u1")
    assert r["n_artist_days_total"] == 5 and r["n_valid_artist_days"] == 4
    assert r["coverage"] == pytest.approx(0.8)
    assert r["n_listens_total"] == 8 and r["n_listens_valid"] == 5
    assert r["n_artists"] == 3 and r["n_artists_valid"] == 2
    assert r["top_artist_share"] == pytest.approx(0.6)
    ent = -(0.6 * math.log(0.6) + 2 * 0.2 * math.log(0.2))
    assert r["artist_entropy"] == pytest.approx(ent)
    assert r["artist_entropy_norm"] == pytest.approx(ent / math.log(3))
    assert r["recent_artist_days"] == {"recent_30d": 3, "recent_90d": 4, "recent_180d": 4}
    assert r["recent_valid_artist_days"] == {"recent_30d": 2, "recent_90d": 3, "recent_180d": 3}
    # full ∝ log1p(3)·A + log1p(1)·B, recent_30d ∝ log2·A + log2·B
    fa, fb = math.log1p(3), math.log1p(1)
    assert r["cos_full"]["recent_30d"] == pytest.approx((fa + fb) / math.hypot(fa, fb) / math.sqrt(2), rel=1e-5)
    assert "태그 커버리지" in r["coverage_note"]
    assert pset.reliability("u2")["coverage"] == 0.0
    assert pset.reliability("u3")["cos_full"]["recent_30d"] is None
    f = tp.user_profile_fields(pset, "u1")
    assert f["n_artist_days_total"] == 5


def test_reliability_without_listen_counts():
    ps = tp.build_profile_set(tp.aggregate_user_artist(DAYS.drop(columns="n_listens"), AS_OF), AMAT, AROW)
    r = ps.reliability("u1")
    assert r["n_listens_total"] == 5   # 열이 없으면 행(=청취) 1건씩으로 센다


# ------------------------------------------------------------ 결합

def test_combine_profiles_fallbacks():
    lv, rv = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    v, s = tp.combine_profiles(lv, rv, 0.5, 10, recent_artist_days=12)
    assert s["status"] == "combined"
    np.testing.assert_allclose(v, [2 ** -0.5, 2 ** -0.5, 0])
    v, s = tp.combine_profiles(lv, rv, 0.5, 10, recent_artist_days=9)
    assert s["status"] == "long_only_low_recent_evidence"
    np.testing.assert_array_equal(v, lv)
    for r in (None, np.zeros(3)):
        v, s = tp.combine_profiles(lv, r, 0.5, 0, recent_artist_days=100)
        assert s["status"] == "long_only_no_recent" and v is not None
    v, s = tp.combine_profiles(lv, rv, 0.5, 10, recent_artist_days=None)
    assert s["status"] == "long_only_low_recent_evidence"
    v, s = tp.combine_profiles(None, None, 0.5, 0)
    assert v is None and s["status"] == "no_profile"
    v, s = tp.combine_profiles(lv, rv, 0.0, 0, recent_artist_days=5)
    assert s["status"] == "long_only_beta_zero"
    v, s = tp.combine_profiles(lv, rv, 1.0, 0, recent_artist_days=5)
    np.testing.assert_allclose(v, rv)
    with pytest.raises(ValueError):
        tp.combine_profiles(lv, rv, 1.5, 0)


def test_combine_coverage_aware_off_by_default():
    lv, rv = np.array([1.0, 0]), np.array([0, 1.0])
    _, s = tp.combine_profiles(lv, rv, 0.6, 1, recent_artist_days=5, recent_coverage=0.5)
    assert s["beta_used"] == pytest.approx(0.6)
    v, s = tp.combine_profiles(lv, rv, 0.6, 1, recent_artist_days=5, coverage_aware=True, recent_coverage=0.5)
    assert s["beta_used"] == pytest.approx(0.3)
    np.testing.assert_allclose(v, np.array([0.7, 0.3]) / math.hypot(0.7, 0.3))


def test_combine_matrix_matches_scalar(pset):
    k = "recent_90d"
    ev = pset.evidence[k]
    U, has, st = tp.combine_matrix(pset.vecs[tp.KIND_FULL], pset.has[tp.KIND_FULL], pset.vecs[k], pset.has[k],
                                   ev, 0.4, 2)
    for i, u in enumerate(pset.users):
        v, s = tp.combine_profiles(pset.vector(u), pset.vector(u, k), 0.4, 2, recent_artist_days=ev[i])
        assert st[i] == s["status"]
        if v is None:
            assert not has[i]
        else:
            np.testing.assert_allclose(U[i], v, atol=1e-6)
    assert dict(zip(pset.users, st))["u1"] == "combined"          # 90일 유효 3 ≥ 2
    assert dict(zip(pset.users, st))["u3"] == "long_only_no_recent"


# ------------------------------------------------------------ P 행렬

def test_p_matrices_nan_rows(pset):
    cand = ["A", "B", "C"]
    A = tp.candidate_matrix(AMAT, AROW, cand)
    users = ["u1", "u2", "u3", "ghost"]
    P = tp.p_matrices(pset, users, A)
    assert set(P) == set(pset.kinds)
    full = P[tp.KIND_FULL]
    assert full.shape == (4, 3)
    assert np.isnan(full[1]).all() and np.isnan(full[3]).all()       # 태그 없음 / 기록 없음
    assert not np.isnan(full[0]).any()
    assert np.isnan(P["recent_30d"][2]).all() and not np.isnan(P["decay_hl30"][2]).any()
    np.testing.assert_allclose(full[0], pset.vector("u1") @ A.toarray().T, atol=1e-6)
    np.testing.assert_allclose(tp.evidence_for(pset, users, "recent_30d"), [2, 0, 0, 0])
    with pytest.raises(KeyError):
        tp.candidate_matrix(AMAT, AROW, ["A", "X"])


def test_storage_roundtrip(pset):
    vr = tp.profile_rows(pset, "syn", "taste_test_v3")
    rr = tp.reliability_rows(pset, "taste_test_v3")
    assert tp.KIND_FULL not in set(vr.profile_kind)
    f = tp.fields_from_rows(vr[vr.user_id == "u1"], rr[rr.user_id == "u1"].iloc[0])
    ref = tp.user_profile_fields(pset, "u1")
    assert f["reliability"] == ref["reliability"]
    assert set(f["recent_vecs"]) == set(ref["recent_vecs"])


# ------------------------------------------------------------ 빌드 스크립트: 입력 없으면 명확히 실패

def _script():
    p = Path(__file__).resolve().parents[1] / "scripts" / "build_taste_profiles.py"
    spec = importlib.util.spec_from_file_location("build_taste_profiles", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_script_fails_without_inputs(tmp_path, capsys):
    mod = _script()
    rc = mod.main(["--events", str(tmp_path / "none.parquet"), "--w3", str(tmp_path / "w3"),
                   "--out", str(tmp_path / "o.parquet"), "--out-reliability", str(tmp_path / "r.parquet"),
                   "--meta", str(tmp_path / "m.json")])
    assert rc == 2
    assert "입력 파일 없음" in capsys.readouterr().err
    assert not (tmp_path / "o.parquet").exists()


def test_build_script_refuses_protected_name(tmp_path, capsys):
    mod = _script()
    ev = tmp_path / "events.parquet"
    w3 = tmp_path / "w3"
    w3.mkdir()
    for p in (ev, w3 / "tag_vocab.parquet", w3 / "artist_tag_vectors.parquet"):
        p.write_bytes(b"")
    rc = mod.main(["--events", str(ev), "--w3", str(w3), "--out", str(tmp_path / "profiles.parquet"),
                   "--out-reliability", str(tmp_path / "r.parquet"), "--meta", str(tmp_path / "m.json")])
    assert rc == 2 and "기존 W4" in capsys.readouterr().err
