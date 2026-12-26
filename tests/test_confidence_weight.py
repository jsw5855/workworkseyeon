"""신뢰도 기반 w (hamo.recommend.confidence) — 공식, 상한·하한, coverage 없음 폴백, 계약 위반, 벡터 버전, 랭커 연결.

합성 값만 쓴다 (실제 성능 아님 — coverage 기반 w 의 정확도는 검증되지 않았다)."""

import numpy as np
import pandas as pd
import pytest

from hamo.recommend.confidence import confidence_weight, confidence_weight_array
from hamo.recommend.data import TagSpace, UserProfile
from hamo.recommend.ranker import personal_weight, personal_weight_detail, score_and_rank
from hamo.schemas import Candidate, CandidateSet, Status

CFG = {"source": "n_x_coverage", "k": 100, "coverage_floor": 0.0, "w_max": 1.0}


def test_sources_formulas():
    assert confidence_weight(100, cfg={**CFG, "source": "n"})[0] == pytest.approx(0.5)
    assert confidence_weight(100, coverage=0.4, cfg={**CFG, "source": "coverage"})[0] == pytest.approx(0.4)
    w, st, d = confidence_weight(300, n_total=600, coverage=0.5, cfg=CFG)
    assert w == pytest.approx(0.75 * 0.5) and st == "ok" and d["base"] == pytest.approx(0.375)


def test_w_max_cap_and_floor():
    w, st, _ = confidence_weight(10_000, coverage=1.0, cfg={**CFG, "w_max": 0.5})
    assert w == 0.5 and st == "ok"
    w, st, _ = confidence_weight(10_000, coverage=0.1, cfg={**CFG, "coverage_floor": 0.2})
    assert w == 0.0 and st == "coverage_below_floor"
    # source=n 은 coverage 를 보지 않는다 (하한도 적용 안 함)
    w, st, _ = confidence_weight(100, coverage=0.1, cfg={**CFG, "source": "n", "coverage_floor": 0.2})
    assert w == pytest.approx(0.5) and st == "ok"


@pytest.mark.parametrize("source", ["coverage", "n_x_coverage"])
def test_coverage_none_falls_back_to_n_based(source):
    w, st, d = confidence_weight(100, coverage=None, cfg={**CFG, "source": source, "w_max": 0.4})
    assert st == "coverage_unavailable" and w == pytest.approx(0.4) and d["coverage"] is None
    w, st, _ = confidence_weight(20, n_total=40, coverage=None, cfg={**CFG, "source": source})
    assert st == "coverage_unavailable" and w == pytest.approx(20 / 120)   # n_total 로 coverage 를 지어내지 않음


def test_default_cfg_matches_config_defaults():
    w, st, d = confidence_weight(257, coverage=1.0)
    assert d["source"] == "n_x_coverage" and d["k"] == 257 and w == pytest.approx(0.5) and st == "ok"


@pytest.mark.parametrize("kw", [
    {"n_valid": -1}, {"n_valid": float("nan")}, {"n_valid": float("inf")}, {"n_valid": "x"},
    {"n_valid": 10, "n_total": 5}, {"n_valid": 10, "n_total": float("nan")},
    {"n_valid": 10, "coverage": 1.2}, {"n_valid": 10, "coverage": -0.1}, {"n_valid": 10, "coverage": float("nan")},
])
def test_contract_violations_raise(kw):
    with pytest.raises(ValueError):
        confidence_weight(**kw, cfg=CFG)


@pytest.mark.parametrize("bad", [{"source": "magic"}, {"k": 0}, {"k": float("nan")}, {"w_max": 1.5}, {"coverage_floor": -0.1}])
def test_bad_config_raises(bad):
    with pytest.raises(ValueError):
        confidence_weight(10, coverage=0.5, cfg={**CFG, **bad})


@pytest.mark.parametrize("source", ["n", "coverage", "n_x_coverage"])
def test_array_matches_scalar(source):
    rng = np.random.default_rng(0)
    n = rng.integers(0, 3000, 200).astype(float)
    tot = n + rng.integers(0, 3000, 200)
    cov = n / np.maximum(tot, 1)
    cov[::7] = np.nan                          # 일부 사용자 coverage 없음
    cfg = {"source": source, "k": 257, "coverage_floor": 0.1, "w_max": 0.5}
    w, st = confidence_weight_array(n, tot, cov, cfg)
    for i in range(len(n)):
        ws, ss, _ = confidence_weight(n[i], tot[i], None if np.isnan(cov[i]) else cov[i], cfg)
        assert w[i] == pytest.approx(ws) and st[i] == ss


def test_array_contract_violations():
    with pytest.raises(ValueError):
        confidence_weight_array([1, 2], [1, 1], None, CFG)
    with pytest.raises(ValueError):
        confidence_weight_array([1, 2], None, [0.5, 2.0], CFG)
    with pytest.raises(ValueError):
        confidence_weight_array([1, -2], None, None, CFG)


# ---------------------------------------------------------------- 랭커 연결
def _prof(n=300, total=600, coverage=0.5):
    return UserProfile(user_id="u", as_of="2025-01-01", n_valid_artist_days=n, profile_vec=np.array([1, 0], np.float32),
                       tag_vocab_version="v1", profile_version="t", coverage=coverage, n_artist_days_total=total)


TAGS = TagSpace(["rock", "pop"], "v1", {"a0": np.array([1, 0], np.float32), "a1": np.array([0, 1], np.float32)})


def test_personal_weight_confidence_mode():
    w, n, st, d = personal_weight_detail(_prof(), TAGS, 257.0, None, CFG)
    assert st == "ok" and n == 300 and w == pytest.approx(0.75 * 0.5) and d["status"] == "ok"
    assert personal_weight(_prof(), TAGS, 257.0, None, CFG) == (w, n, st)
    w, _, st, d = personal_weight_detail(_prof(coverage=None), TAGS, 257.0, None, CFG)
    assert st == "ok" and d["status"] == "coverage_unavailable" and w == pytest.approx(0.75)
    # 프로필을 쓸 수 없으면 신뢰도 계산 전에 기존 폴백 상태
    assert personal_weight_detail(None, TAGS, 257.0, None, CFG)[2:] == ("no_profile", None)
    with pytest.raises(ValueError):
        personal_weight(_prof(), TAGS, 257.0, 0.5, CFG)          # 모드 두 개 동시 지정
    with pytest.raises(ValueError):
        personal_weight(_prof(n=700, total=600), TAGS, 257.0, None, CFG)   # n_valid > n_total


def test_fixed_and_variable_modes_unchanged():
    assert personal_weight(_prof(), TAGS, 257.0, 0.5) == (0.5, 300, "ok")
    assert personal_weight(_prof(), TAGS, 300.0) == (0.5, 300, "ok")


def test_score_and_rank_confidence_summary():
    prior = pd.DataFrame({"artist_key": ["a0", "a1"], "S_a": [0.1, 0.2], "n_valid": 50, "k_sustained": 5,
                          "prior_status": "observed", "alpha": 100, "version": "t"})
    cat = pd.DataFrame({"track_key": ["t0", "t1"], "artist_key": ["a0", "a1"], "tags": [["rock"], ["pop"]]})
    cands = CandidateSet(status=Status.OK, candidates=[Candidate(track_key=f"t{i}", artist_key=f"a{i}", duration_sec=200,
                                                                 M_raw=None) for i in range(2)])
    ranked, summ = score_and_rank(cands, cat, prior, 0.1, _prof(), TAGS, 257.0, "percentile_rank", "t", confidence=CFG)
    assert summ["w_mode"] == "confidence" and summ["w_user"] == pytest.approx(0.375)
    assert summ["confidence"]["status"] == "ok" and all(x.w == pytest.approx(0.375) for x in ranked.items)
    _, s2 = score_and_rank(cands, cat, prior, 0.1, _prof(), TAGS, 257.0, "percentile_rank", "t", fixed_w=0.5)
    assert s2["w_mode"] == "fixed" and s2["confidence"] is None
