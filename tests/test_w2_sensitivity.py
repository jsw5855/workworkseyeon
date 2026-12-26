"""W2 민감도 러너: 합성 pairs fixture(LR 경로), 관찰 창 누수 assert, LightGBM 미설치 경로, BLOCKED.
합성 데이터만 사용 — 실제 데이터 결과 아님."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("run_w2_sensitivity_t", ROOT / "scripts" / "run_w2_sensitivity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    rows, ud = [], []
    for u in range(60):
        uid = f"u{u}"
        ab = u < 4
        for a in range(rng.integers(5, 15) * (6 if ab else 1)):
            t0 = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.integers(0, 200)))
            days = sorted(set(rng.integers(0, 20, rng.integers(1, 6)).tolist()) | {0})
            for d in days:
                ud.append((uid, f"a{a}", t0 + pd.Timedelta(days=d), int(rng.integers(1, 5))))
            w7 = [d for d in days if d <= 6]
            il = sum(n for (uu, aa, dd, n) in ud[-len(days):] if (dd - t0).days <= 6)
            y = int(rng.random() < 1 / (1 + np.exp(-(len(w7) - 2.5))))
            rows.append({"user_id": uid, "artist_key": f"a{a}", "y": y, "flag_abnormal": ab, "t0": t0,
                         "init_listens": il, "init_days": len(w7), "day0_listens": ud[-len(days)][3],
                         "prior_active_180": int(rng.integers(10, 150)), "prior_new_90": int(rng.integers(0, 50)),
                         "asof_pop": int(rng.integers(0, 100)), "split": "train" if u % 3 else "valid"})
    df = pd.DataFrame(rows)
    return df, pd.DataFrame(ud, columns=["user_id", "artist_key", "d", "n"])


def test_policy_grid_lr(S, data):
    df, _ = data
    tr, va = (df[df.split == k].reset_index(drop=True) for k in ("train", "valid"))
    g = S.policy_grid(tr, va, 100, 0.9)
    assert [(r["abnormal_policy"], r["contribution_cap"]) for r in g] == list(S.POLICIES)
    ex = [r for r in g if r["abnormal_policy"] == "exclude"][0]
    assert ex["excluded_abnormal_pairs"] == int(tr.flag_abnormal.sum()) > 0
    cap = [r for r in g if r["abnormal_policy"] == "cap"][0]
    assert cap["weight_share_of_raw"] < 1.0
    for r in g:
        assert 0 <= r["M1_logit"]["brier"] <= 1 and "ece" in r["S_a_only"] and "auc" in r["M1_logit"]


def test_window_features_no_leak(S, data):
    df, ud = data
    f7 = S.window_features(ud, df, 7)
    np.testing.assert_array_equal(f7.init_days.to_numpy(), df.init_days.to_numpy())    # 7일 = 기존 피처
    np.testing.assert_array_equal(f7.init_listens.to_numpy(), df.init_listens.to_numpy())
    np.testing.assert_array_equal(f7.day0_listens.to_numpy(), df.day0_listens.to_numpy())
    for w in (3, 14):
        f = S.window_features(ud, df, w)
        assert f.max_offset_used.max() <= w - 1
    assert (S.window_features(ud, df, 3).init_days <= f7.init_days).all()
    # 창 바로 밖(t0+w) 청취를 추가해도 피처는 그대로
    extra = df[["user_id", "artist_key"]].assign(d=df.t0 + pd.Timedelta(days=3), n=100)
    f3b = S.window_features(pd.concat([ud, extra]), df, 3)
    np.testing.assert_array_equal(f3b.init_listens.to_numpy(), S.window_features(ud, df, 3).init_listens.to_numpy())
    with pytest.raises(ValueError):
        S.window_features(ud, df, 40)


def test_window_compare(S, data):
    df, ud = data
    tr, va = (df[df.split == k].reset_index(drop=True) for k in ("train", "valid"))
    r = S.window_compare(tr, va, ud, (3, 7, 14))
    assert [x["window_days"] for x in r] == [3, 7, 14]
    assert all(x["usable_at_first_recommendation_t0"] is False and x["max_offset_used"] <= x["window_days"] - 1 for x in r)


def test_lightgbm_missing_path(S, data, monkeypatch):
    df, _ = data
    tr, va = (df[df.split == k].reset_index(drop=True) for k in ("train", "valid"))
    monkeypatch.setitem(sys.modules, "lightgbm", None)  # import 시 ImportError
    ok, why = S.lgbm_available()
    assert not ok and why == "dependency_missing: lightgbm (extra 'gbm', install needs approval)"
    r = S.model_compare(tr, va)
    assert r["LR_M1"]["status"] == "DONE" and r["LightGBM_M1"] == {"status": "BLOCKED", "reason": why}


def test_blocked_without_inputs(S, tmp_path):
    paths = {k: tmp_path / f"{k}.parquet" for k in ("pairs", "splits", "user_stats", "events")}
    st = S.run("listenbrainz", tmp_path / "out", paths)
    assert st["status"] == "BLOCKED" and all(v["status"] == "BLOCKED" for v in st["items"].values())
    assert st["data_needed"]
