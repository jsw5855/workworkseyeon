"""W1 규칙 테스트. 합성 fixture만 사용 — 실제 데이터 결과 아님."""

import json

import pandas as pd
import pytest

from hamo.contracts import validate_frame
from hamo.data import events

A = "f1b1cf71-bd35-4e99-8624-24a6e15f133a"   # Deep Dish
N1 = "5b11f4ce-a62d-471e-81fc-a69a8278c7da"  # Nirvana (US)
N2 = "9282c8b4-ca0b-4c6b-b7e3-4f7762dfc4d6"  # Nirvana (UK)
T = "aa7dbea2-a0c0-4d0a-9241-5bb98a372b11"
R1 = "a74b1b7f-71a5-4011-9441-d0b5e4122711"  # Radiohead (우세)
R2 = "7e2b0679-002d-49ad-9748-b5d97ef123ea"  # 소수 MBID

ROWS = [
    # user, ts, artist_mbid, artist_name, track_mbid, track_name
    ("u1", "2009-01-01T10:00:00Z", A, "Deep Dish", T, "Song A"),
    ("u1", "2009-01-01T10:00:00Z", A, "Deep Dish", T, "Song A"),          # 완전 중복 → 제거
    ("u1", "2009-01-01T11:00:00Z", A, "Deep Dish", T, "Song A"),          # 반복 청취 → 보존
    ("u1", "2009-01-02T10:00:00Z", "", " deep  DISH ", "", "song a"),     # 이름 → 유일 MBID 병합
    ("u2", "2009-01-02T10:00:00Z", N1, "Nirvana", "", "Lithium"),
    ("u2", "2009-01-02T11:00:00Z", N2, "Nirvana", "", "Tiny"),
    ("u2", "2009-01-03T10:00:00Z", "", "Nirvana", "", "Lithium"),         # 동명 → 병합 안 함
    ("u2", "2009-01-03T11:00:00Z", "not-a-mbid", "Solo Name", "", ""),   # 잘못된 MBID, 곡명 없음
    *[("u4", f"2009-02-01T10:0{i}:00Z", R1, "Radiohead", "", "Creep") for i in range(9)],
    ("u4", "2009-02-01T11:00:00Z", R2, "Radiohead", "", "Creep"),         # 소수 MBID(태깅 오류) → 제공값 유지
    ("u4", "2009-02-02T10:00:00Z", "", "radiohead", "", "Creep"),         # 90% 우세 MBID로 병합
    ("", "2009-01-03T11:00:00Z", A, "Deep Dish", "", "x"),                # 사용자 없음
    ("u3", "garbage", A, "Deep Dish", "", "x"),                           # 시각 파싱 불가
    ("u3", "1970-01-01T00:00:00Z", A, "Deep Dish", "", "x"),              # 범위 밖
    ("u3", "2009-01-03T11:00:00Z", "", "", "", "x"),                      # 아티스트 없음
]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("w1")
    tsv = d / "raw.tsv"
    tsv.write_text("\n".join("\t".join(r) for r in ROWS) + "\n", encoding="utf-8")
    con = events.connect(d / "tmp", memory_limit="1GB")
    events.stage_lastfm(con, tsv)
    rep = events.build(con, "fixture", d / "out", ts_max_exclusive="2009-05-06")
    ev = pd.read_parquet(d / "out" / "events.parquet")
    return d / "out", rep, ev


def test_exclusions(built):
    _, rep, _ = built
    assert rep["rows_input"] == len(ROWS)
    assert rep["excluded_by_reason"] == {"missing_user": 1, "missing_or_unparsable_ts": 1,
                                         "ts_out_of_range": 1, "missing_artist": 1}


def test_dedup_keeps_repeats(built):
    _, rep, ev = built
    assert rep["exact_duplicates_removed"] == 1
    assert len(ev) == len(ROWS) - 4 - 1
    assert (ev.artist_key == f"mb:{A}").sum() == 3   # 2 MBID 행 + 1 이름 병합


def test_mapping_rules(built):
    _, _, ev = built
    st = dict(zip(ev.ts_utc.astype(str) + ev.user_id, ev.mapping_status))
    assert st["2009-01-02 10:00:00u1"] == "name_to_unique_mbid"
    assert st["2009-01-03 10:00:00u2"] == "ambiguous_name"
    amb = ev[ev.mapping_status == "ambiguous_name"].artist_key.iloc[0]
    assert amb == "nm:nirvana"
    dom = ev[ev.artist_name_orig == "radiohead"].iloc[0]
    assert dom.mapping_status == "name_to_dominant_mbid" and dom.artist_key == f"mb:{R1}"
    assert (ev.artist_key == f"mb:{R2}").sum() == 1
    solo = ev[ev.artist_name_orig == "Solo Name"].iloc[0]
    assert solo.mapping_status == "name_only" and solo.artist_key == "nm:solo name"
    assert pd.isna(solo.track_key)


def test_track_key_normalized_and_artist_scoped(built):
    _, _, ev = built
    dd = ev[ev.artist_key == f"mb:{A}"].track_key.unique()
    assert len(dd) == 1                                  # "Song A" == "song a"
    lith = ev[ev.track_name_orig == "Lithium"].track_key.unique()
    assert len(lith) == 2                                # 다른 아티스트 키 → 다른 곡


def test_events_contract(built):
    _, _, ev = built
    assert validate_frame(ev, "events").ok, validate_frame(ev, "events").errors


def test_outputs_and_no_overwrite(built, tmp_path):
    out, rep, _ = built
    for f in ("excluded.parquet", "artist_mapping.parquet", "artists.parquet", "user_stats.parquet",
              "quality_report.json", "mapping_review_sample.csv"):
        assert (out / f).exists(), f
    us = pd.read_parquet(out / "user_stats.parquet")
    assert set(us.user_id) == {"u1", "u2", "u4"} and not us.flag_abnormal_rate.any()
    json.loads((out / "quality_report.json").read_text(encoding="utf-8"))
    con = events.connect(tmp_path / "tmp", memory_limit="1GB")
    con.execute("CREATE TABLE stage AS SELECT 1")
    with pytest.raises(FileExistsError):
        events.build(con, "fixture", out, ts_max_exclusive="2009-05-06")
