"""W2 쌍·라벨·분할·S_a 규칙을 작은 합성 데이터로 확인한다."""

from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from hamo.contracts import CONTRACTS, validate_frame
from hamo.labels.pairs import LabelSpec, build_pairs, build_splits, user_split
from hamo.models.prior import cap_weights, compute_prior, lookup

D0 = date(2020, 1, 1)
LAST = D0 + timedelta(days=59)
# 작은 창: 사전 10일, 초기 0~2일, 예측 5~10일, 2일 이상 = 양성, 최소 활동일 2
SPEC = LabelSpec(pre_days=10, early_end=2, predict_start=5, predict_end=10, min_days=2,
                 min_prior_active=2, min_predict_active=2)


def _ev(rows):
    out = []
    for user, artist, day, n in rows:
        out += [{"user_id": user, "artist_key": artist, "day_utc": D0 + timedelta(days=day)}] * n
    return out


@pytest.fixture()
def built(tmp_path):
    rows = []
    rows += [("u1", "bg", d, 1) for d in range(0, 60)]          # 매일 활동
    rows += [("u1", "A", 20, 3), ("u1", "A", 21, 1), ("u1", "A", 26, 1), ("u1", "A", 28, 1)]  # y=1
    rows += [("u1", "B", 20, 1), ("u1", "B", 27, 1)]              # 예측창 1일 -> y=0
    rows += [("u1", "C", 5, 1)]                                   # t0 < 사전 관측 -> 후보 아님
    rows += [("u1", "D", 55, 1)]                                  # 예측창이 데이터 밖 -> 후보 아님
    rows += [("u1", "E", 30, 1), ("u1", "E", 41, 1)]              # 예측창(35~40) 밖 -> y=0
    rows += [("u2", "bg2", d, 1) for d in range(15, 60)]          # 늦게 시작한 사용자
    rows += [("u2", "A", 20, 1)]                                  # UNKNOWN_PRE
    rows += [("u3", "bg3", d, 1) for d in range(0, 21)]           # day 20 이후 활동 없음
    rows += [("u3", "A", 18, 1)]                                  # UNKNOWN_POST
    ev = tmp_path / "events.parquet"
    pd.DataFrame(_ev(rows)).to_parquet(ev)
    con = duckdb.connect()
    summ = build_pairs(con, ev, tmp_path, SPEC, last_day=LAST)
    pairs = pd.read_parquet(tmp_path / "pairs.parquet").set_index(["user_id", "artist_key"])
    return con, tmp_path, summ, pairs


def test_candidate_window(built):
    _, _, summ, pairs = built
    assert summ["t0_min"] == str(D0 + timedelta(days=10))
    assert summ["t0_max"] == str(LAST - timedelta(days=10))
    keys = set(pairs.index)
    assert ("u1", "C") not in keys and ("u1", "D") not in keys and ("u1", "bg") not in keys
    assert {("u1", "A"), ("u1", "B"), ("u1", "E"), ("u2", "A"), ("u3", "A"), ("u2", "bg2")} <= keys


def test_labels_and_features(built):
    _, _, _, p = built
    a = p.loc[("u1", "A")]
    assert (a.status, a.y, a.init_listens, a.init_days, a.day0_listens, a.pred_days) == ("LABELED", 1, 4, 2, 3, 2)
    assert a.prior_active_180 == 10 and a.pred_active == 6
    assert str(a.t0)[:10] == "2020-01-21" and str(a.as_of)[:10] == "2020-01-24"
    assert str(a.label_end)[:10] == "2020-01-31"
    assert (p.loc[("u1", "B")].status, p.loc[("u1", "B")].y) == ("LABELED", 0)
    assert (p.loc[("u1", "E")].y, p.loc[("u1", "E")].pred_days) == (0, 0)


def test_censoring(built):
    _, _, _, p = built
    assert p.loc[("u2", "A")].status == "UNKNOWN_PRE" and p.loc[("u2", "A")].reason == "user_observed_lt_pre_days"
    assert pd.isna(p.loc[("u2", "A")].y)
    assert p.loc[("u3", "A")].status == "UNKNOWN_POST" and pd.isna(p.loc[("u3", "A")].y)


def test_asof_popularity_uses_only_earlier_days(built):
    _, _, _, p = built
    # A: u3 day18 -> u1, u2 day20. 같은 날 다른 사용자는 세지 않는다.
    assert p.loc[("u3", "A")].asof_pop == 0
    assert p.loc[("u1", "A")].asof_pop == 1 and p.loc[("u2", "A")].asof_pop == 1


def test_pairs_contract_and_no_overwrite(built):
    con, tmp, _, p = built
    assert validate_frame(p.reset_index(), CONTRACTS["pairs"]).ok
    with pytest.raises(FileExistsError):
        build_pairs(con, tmp / "events.parquet", tmp, SPEC, last_day=LAST)


def test_splits_purge(built):
    con, tmp, _, _ = built
    build_splits(con, tmp / "pairs.parquet", tmp, cutoff=D0 + timedelta(days=35),
                 fractions={"train": 1.0, "valid": 0.0, "test": 0.0})
    s = pd.read_parquet(tmp / "splits.parquet").set_index(["user_id", "artist_key"])
    assert validate_frame(s.reset_index(), CONTRACTS["splits"]).ok
    assert s.loc[("u1", "A")].split == "train"      # label_end day30 < cutoff day35
    assert s.loc[("u1", "E")].split == "unused"     # label_end day40 >= cutoff -> purge


def test_user_split_deterministic():
    f = {"train": 0.6, "valid": 0.2, "test": 0.2}
    assert user_split("user_000001", f) == user_split("user_000001", f)
    groups = pd.Series([user_split(f"u{i}", f) for i in range(5000)]).value_counts(normalize=True)
    assert abs(groups["train"] - 0.6) < 0.03


def test_prior_shrinkage_and_cap():
    df = pd.DataFrame({"artist_key": ["a"] * 4 + ["b"], "y": [1, 1, 1, 0, 0]})
    pri, mu = compute_prior(df, alpha=2.0)
    assert mu == pytest.approx(0.6)
    a = pri.set_index("artist_key").loc["a"]
    assert a.n_raw == 4 and a.k_raw == 3
    assert a.S_a == pytest.approx((3 + 2 * 0.6) / (4 + 2))
    s, st = lookup(pri, pd.Series(["a", "zzz"]), mu)
    assert st.tolist() == ["observed", "unobserved"] and s[1] == pytest.approx(mu)

    users = pd.Series(["heavy"] * 10 + ["n1", "n2", "n2"])
    w, c = cap_weights(users, {"n1", "n2"}, quantile=1.0)
    assert c == 2.0
    assert w.iloc[0] == pytest.approx(0.2) and w.iloc[-1] == 1.0
    assert np.isclose(w[users == "heavy"].sum(), 2.0)
