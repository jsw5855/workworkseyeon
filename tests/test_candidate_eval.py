"""후보 생성 평가 (hamo.audit.candidate_eval) + 3차 지표 추가분 (hamo.audit.metrics) — 합성 입력만."""

import numpy as np
import pandas as pd
import pytest

from hamo.audit.candidate_eval import (ArtistTruth, TrackTruth, TruthLevelError, artist_truth_to_tracks, check_not_mixed,
                                       evaluate_candidates, evaluate_kit_matrix, evaluate_r4_counts, require_level,
                                       validate_r4)
from hamo.audit.metrics import (Timer, artist_diversity, exposure_gini, gini, known_share, missing_exposure,
                                new_artist_ratio, per_user_metrics, per_user_metrics_at, ranked_list_metrics)


# ---------------------------------------------------------------- metrics 추가분
def test_ranked_list_metrics_playlist_length_k():
    m = ranked_list_metrics(["a", "x", "b", "y"], {"a", "b", "c"})        # K = 목록 길이 4
    assert m["k"] == 4 and m["hits"] == 2 and m["recall"] == pytest.approx(2 / 3) and m["hit"] == 1.0
    ideal = sum(1 / np.log2(r + 1) for r in (1, 2, 3))
    assert m["ndcg"] == pytest.approx((1 / np.log2(2) + 1 / np.log2(4)) / ideal)
    assert ranked_list_metrics(["a"], set()) is None
    assert ranked_list_metrics(["x", "a"], {"a"}, k=1)["hits"] == 0


def test_per_user_metrics_at_matches_fixed_k_and_supports_per_user_k():
    rng = np.random.default_rng(1)
    s = rng.random((20, 60))
    s[rng.random((20, 60)) < 0.1] = np.nan
    rel = [set(rng.choice(60, size=rng.integers(0, 5), replace=False).tolist()) for _ in range(20)]
    a = per_user_metrics(s, rel, (10,), "stable")
    b = per_user_metrics_at(s, rel, 10, "stable")
    assert np.array_equal(a["rows"], b["rows"])
    assert np.allclose(a["ndcg@10"], b["ndcg@K"]) and np.allclose(a["recall@10"], b["recall@K"])
    kv = np.arange(20) % 4                                   # K=0 사용자 제외
    c = per_user_metrics_at(s, rel, kv, "stable")
    assert c["excluded_k_zero"] == sum(1 for i, r in enumerate(rel) if r and kv[i] == 0)
    assert set(c["k"]) <= {1, 2, 3}


def test_diversity_gini_missing_exposure_new_artist():
    d = artist_diversity(["a", "a", "b", "c"])
    assert d["distinct_artists"] == 3 and d["max_artist_share"] == 0.5
    assert gini([5, 5, 5]) == pytest.approx(0.0) and gini([0, 0, 10]) == pytest.approx(2 / 3)
    assert gini([]) is None and artist_diversity([])["max_artist_share"] is None
    assert exposure_gini([["a", "b"], ["a"]]) == pytest.approx(gini([2, 1]))
    e = missing_exposure([True, False, False, False], [True] * 2 + [False] * 6)
    assert e["top_share"] == 0.25 and e["pool_share"] == 0.25 and e["ratio"] == pytest.approx(1.0)
    assert missing_exposure([False], [False, False])["ratio"] is None
    assert new_artist_ratio(["a", "b"], {"a"}) == 0.5 and new_artist_ratio(["a"], None) is None
    assert known_share(["t1", "t2"], {"t2"}) == 0.5 and known_share([], {"x"}) is None


def test_timer_records_laps_and_memory():
    with Timer(trace_memory=True) as t:
        x = np.ones(200_000)
        t.lap("alloc")
        del x
    assert t.sec >= t.laps["alloc"] >= 0 and t.peak_mb is not None and t.peak_mb > 1.0


# ---------------------------------------------------------------- 정답 단위
def test_truth_types_never_mix():
    a, tr = ArtistTruth({"u": {"a1"}}), TrackTruth({"u": {"t1"}})
    require_level(a, "artist")
    with pytest.raises(TruthLevelError):
        require_level(a, "track")
    with pytest.raises(TruthLevelError):
        require_level({"u": {"a1"}}, "artist")              # 단위 없는 dict
    with pytest.raises(TruthLevelError):
        check_not_mixed(a, tr)
    with pytest.raises(TruthLevelError):
        artist_truth_to_tracks(a)
    with pytest.raises(TruthLevelError):
        evaluate_candidates(tr, {"u": {"t1"}}, "artist")


# ---------------------------------------------------------------- 후보 평가
def test_candidate_vs_ranking_separation():
    truth = ArtistTruth({"u1": {"a", "b", "c", "d"}, "u2": {"x"}, "u3": set()})
    universe = {"u1": {"a", "b", "c", "p", "q"}, "u2": {"y", "z"}}
    pool = {"u1": {"a", "b", "p", "q"}, "u2": {"y", "z"}}
    reasons = {"u1": {"c": "other", "d": "no_tag"}, "u2": {"x": "both"}}
    ranked = {"u1": ["p", "a", "q", "b"], "u2": ["y", "z"]}
    r = evaluate_candidates(truth, pool, "artist", universe=universe, reasons=reasons, ranked=ranked, ks=(1, 2, 4))
    s, df = r["summary"], r["per_user"].set_index("user")
    assert s["users"] == 2 and s["excluded_no_truth"] == 1
    assert df.loc["u1", "in_rate"] == 0.5 and df.loc["u1", "oracle_recall_all"] == 0.75
    assert s["drops_by_reason"] == {"no_tag": 1, "no_S": 0, "both": 1, "other": 1, "unknown": 0}
    assert s["in_rate_micro"] == pytest.approx(2 / 5)
    assert df.loc["u1", "oracle_recall@1"] == 0.25
    # recall@K = in_rate × recall_given_in_pool@K (사용자별)
    assert df.loc["u1", "recall@2"] == 0.25 and df.loc["u1", "recall_given_in_pool@2"] == 0.5
    assert df.loc["u1", "recall@4"] == pytest.approx(df.loc["u1", "in_rate"] * df.loc["u1", "recall_given_in_pool@4"])
    assert np.isnan(df.loc["u2", "recall_given_in_pool@4"]) or df.loc["u2", "recall_given_in_pool@4"] is None
    assert s["users_with_in_pool_truth@4"] == 1
    with pytest.raises(ValueError):
        evaluate_candidates(truth, {"u1": {"zz"}}, "artist", universe=universe)


def test_kit_matrix_oracle_is_one_by_construction():
    rng = np.random.default_rng(3)
    s = rng.random((6, 30))
    rel = [set(rng.choice(30, 3, replace=False).tolist()) for _ in range(6)]
    r = evaluate_kit_matrix(s, rel, (10, 50))
    assert r["summary"]["oracle_recall_pool"] == 1.0 and r["summary"]["oracle_recall_within_kit_candidates_is_1_by_construction"]
    # 이미 들은(마스크) 열에 정답이 있으면 out_other 로 센다
    s[0, list(rel[0])[0]] = np.nan
    r = evaluate_kit_matrix(s, rel, (10,))
    assert r["summary"]["drops_by_reason"]["other"] == 1


def _r4(rows):
    return pd.DataFrame(rows, columns=["row", "n_sus_outside", "n_disc_outside", "n_outside_no_tag", "n_outside_no_S",
                                       "n_outside_both"]).astype("int64")


def test_r4_counts():
    r4 = _r4([[0, 1, 3, 1, 1, 0], [1, 0, 0, 0, 0, 0], [2, 2, 2, 0, 0, 2]])
    assert validate_r4(r4, 3) == []
    res = evaluate_r4_counts(r4, in_sustained=[1, 2, 0], in_discovered=[3, 4, 1],
                             ranked_hits={"sustained": {10: [1, 1, 0]}}, ks=(10,))
    sus, disc = res["targets"]["sustained"], res["targets"]["discovered"]
    assert sus["truth_total"] == 6 and sus["in_rate_micro"] == pytest.approx(3 / 6)
    assert sus["users_with_truth_only_outside"] == 1                      # row 2: 키트 정의로는 정답 없음
    assert sus["oracle_recall_all_macro"] == pytest.approx(np.mean([0.5, 1.0, 0.0]))
    assert disc["drops_by_reason"] == {"no_tag": 1, "no_S": 1, "both": 2, "other": 1}
    assert sus["recall@10_kit_definition"] == pytest.approx(np.mean([1.0, 0.5]))
    assert sus["recall@10_including_outside_truth"] == pytest.approx(np.mean([0.5, 0.5, 0.0]))


def test_r4_validation_errors():
    assert validate_r4(_r4([[0, 2, 1, 0, 0, 0]]))                # sus > disc
    assert validate_r4(_r4([[0, 0, 1, 1, 1, 0]]))                # 사유 합 > disc
    assert validate_r4(_r4([[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]))   # row 중복
    assert validate_r4(_r4([[5, 0, 0, 0, 0, 0]]), n_rows=3)      # 범위 밖
    assert validate_r4(pd.DataFrame({"row": [0]}))               # 열 누락
    with pytest.raises(ValueError):
        evaluate_r4_counts(_r4([[0, 2, 1, 0, 0, 0]]), [0], [0])
