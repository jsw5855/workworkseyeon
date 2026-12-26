"""E2 기준 시점·미래 정보 위험 검사. 합성 manifest 만 사용 — 실제 데이터 결과 아님."""

import pytest

from hamo.data import timeline as T

MAN = {"as_of": "2025-01-01", "prior_version": "eval_train_users_cap0.99", "profile_version": "taste_eval_v1",
       "tag_vocab_version": "mbtags_20261223-001001_df5"}
LAB = {"label": {"pre_observation_days": 180, "early_window_days": [0, 6], "predict_window_days": [31, 120]}}


def test_tag_dump_date_parse():
    assert str(T.tag_dump_date("20261223-001001")) == "2026-12-23"
    assert str(T.tag_dump_date("catalog_lb_v1_mbtags_20261223-001001_df5")) == "2026-12-23"
    assert T.tag_dump_date("none") is None


def test_kit_research_warns_strict_raises():
    tl = T.from_kit_manifest(MAN, cfg=LAB)
    f = T.check(tl, "research")
    codes = {x["code"]: x for x in f}
    assert codes["TAG_DUMP_AFTER_EVAL_ASOF"]["severity"] == "warning"
    assert codes["TAG_DUMP_AFTER_EVAL_ASOF"]["resolved"] is False
    assert codes["TAG_DUMP_AFTER_EVAL_ASOF"]["evidence"]["lag_days"] == 721
    assert "PRIOR_FULL_PERIOD" not in codes
    assert "PROFILE_ASOF_AFTER_EVAL_EQUAL" in codes and codes["PROFILE_ASOF_AFTER_EVAL_EQUAL"]["severity"] == "info"
    with pytest.raises(T.FutureInformationError) as e:
        T.check(tl, "strict")
    assert [x.code for x in e.value.findings] == ["TAG_DUMP_AFTER_EVAL_ASOF"]


def test_clean_timeline_passes_strict():
    tl = T.from_kit_manifest({**MAN, "tag_vocab_version": "mbtags_20241215-000000_df5"}, cfg=LAB)
    T.check(tl, "strict")  # info(== cutoff) 만 있으면 통과


def test_full_prior_and_future_profile():
    tl = T.Timeline(context="x", eval_cutoff=T._d("2025-01-01"), prior_version="full_all_labeled_cap0.99")
    tl.add(T.RefDate("prior_as_of", T._d("2025-12-31"), "s"))
    tl.add(T.RefDate("profile_as_of", T._d("2026-01-01"), "s"))
    tl.add(T.RefDate("listening_max_day", T._d("2025-05-04"), "s"))
    codes = {x["code"] for x in T.check(tl)}
    assert {"PRIOR_FULL_PERIOD", "PRIOR_ASOF_AFTER_EVAL", "PROFILE_ASOF_AFTER_EVAL", "LISTENING_AFTER_EVAL"} <= codes


def test_label_window_overlap():
    assert T.check_label_windows({"early_end": 6, "predict_start": 31, "predict_end": 120}, (3, 7, 14)) == []
    f = T.check_label_windows({"early_end": 6, "predict_start": 31, "predict_end": 120}, (40,))
    assert f and f[0].code == "LABEL_WINDOW_OVERLAP" and f[0].severity == "error"


def test_mode_invalid():
    with pytest.raises(ValueError):
        T.check(T.Timeline(context="x"), "lenient")
