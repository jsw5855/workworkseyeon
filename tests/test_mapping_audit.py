"""E1 매핑 감사·우세 MBID 임계값 민감도. 합성 fixture만 사용 — 실제 데이터 결과 아님."""

import pandas as pd
import pytest

from hamo.catalog import mapping_audit as M
from hamo.data import events

R1 = "a74b1b7f-71a5-4011-9441-d0b5e4122711"
R2 = "7e2b0679-002d-49ad-9748-b5d97ef123ea"
N1 = "5b11f4ce-a62d-471e-81fc-a69a8278c7da"
N2 = "9282c8b4-ca0b-4c6b-b7e3-4f7762dfc4d6"
K1 = "11111111-1111-1111-1111-111111111111"
K2 = "22222222-2222-2222-2222-222222222222"
U1 = "33333333-3333-3333-3333-333333333333"


def _rows():
    """(user, ts, mbid, name). Radiohead 9:1 (=0.9), Nirvana 1:1, Kpop 17:3 (=0.85), Uniq 1 MBID, Lone 이름만."""
    r, i = [], 0

    def add(u, mb, name, k):
        nonlocal i
        for _ in range(k):
            r.append((u, f"2009-01-01T{i // 3600:02d}:{(i // 60) % 60:02d}:{i % 60:02d}Z", mb, name)); i += 1
    add("u1", R1, "Radiohead", 9); add("u1", R2, "Radiohead", 1); add("u2", "", " radiohead ", 2)
    add("u1", N1, "Nirvana", 2); add("u2", N2, "Nirvana", 2); add("u2", "", "NIRVANA", 1)
    add("u3", K1, "Kpop", 17); add("u3", K2, "Kpop", 3); add("u1", "", "kpop", 4)
    add("u3", U1, "Uniq", 1); add("u2", "", "uniq", 3)
    add("u3", "", "Lone", 2)
    return r


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("ma")
    tsv = d / "raw.tsv"
    tsv.write_text("\n".join("\t".join((u, ts, mb, nm, "", "t")) for u, ts, mb, nm in _rows()) + "\n", encoding="utf-8")
    con = events.connect(d / "tmp", memory_limit="1GB")
    events.stage_lastfm(con, tsv)
    events.build(con, "fx", d / "out", ts_max_exclusive="2010-01-01")
    return pd.read_parquet(d / "out" / "events.parquet")


def _evlike(ev):
    e = pd.DataFrame({"user_id": ev.user_id, "artist_name_norm": ev.artist_name_orig.map(M.norm_name),
                      "artist_mbid": ev.artist_mbid_orig.map(M.valid_mbid), "n": 1})
    return e.astype({"artist_mbid": object})


def test_norm_name_mirrors_events():
    assert M.norm_name("  Deep \t DISH ") == "deep dish"
    assert M.norm_name("   ") is None
    assert M.valid_mbid(" " + R1.upper()) == R1 and M.valid_mbid("x") is None


def test_threshold_09_matches_events_py(built):
    m = M.dominant_merge(_evlike(built), events.DOMINANT_SHARE)
    assert (m["artist_key"].to_numpy() == built["artist_key"].to_numpy()).all()
    assert (m["mapping_status"].to_numpy() == built["mapping_status"].to_numpy()).all()
    st = dict(zip(built.artist_name_orig, built.mapping_status))
    assert st[" radiohead "] == "name_to_dominant_mbid"  # 정확히 0.9 → 병합
    assert st["kpop"] == "ambiguous_name"                 # 0.85 → 분리
    assert st["NIRVANA"] == "ambiguous_name" and st["uniq"] == "name_to_unique_mbid" and st["Lone"] == "name_only"


def test_sensitivity_thresholds(built):
    s = M.merge_sensitivity(_evlike(built))
    b = s["by_threshold"]
    assert b["0.8"]["rows"]["name_to_dominant_mbid"] == 6       # radiohead 2 + kpop 4
    assert b["0.9"]["rows"]["name_to_dominant_mbid"] == 2
    assert "name_to_dominant_mbid" not in b["0.95"]["rows"] and "name_to_dominant_mbid" not in b["no_merge"]["rows"]
    assert b["0.9"]["rows_key_changed_vs_ref"] == 0
    assert b["0.8"]["rows_key_changed_vs_ref"] == 4 and b["no_merge"]["rows_key_changed_vs_ref"] == 2
    assert b["no_merge"]["rows"]["name_to_unique_mbid"] == 3    # 유일 MBID 병합은 유지
    assert b["0.8"]["distinct_keys_total"] < b["no_merge"]["distinct_keys_total"]


def _cat():
    return pd.DataFrame({
        "track_key": [f"t{i}" for i in range(7)],
        "artist_key": ["mb:a", "mb:a", "mb:b", "nm:x", "nm:y", "nm:z", "mb:q"],
        "match_status": ["mbid", "mbid", "mbid", "name_unique", "name_ambiguous", "name_not_found", "mbid_not_found"],
        "tags": [["rock"], ["rock"], None, ["pop"], None, None, None],
        "n_listens": [10, 30, 5, 5, 20, 20, 10],
    })


def test_coverage_breakdown():
    r = M.coverage_breakdown(_cat(), tag_vector_artists={"mb:a"})
    assert r["integrity"]["ok"]
    assert r["overall"]["has_tags_track_share"] == round(3 / 7, 4)
    assert r["overall"]["has_tags_listen_share"] == round(45 / 100, 4)
    assert r["overall"]["has_tags_artist_share"] == round(2 / 6, 4)
    assert r["by_match_status"]["mbid"]["has_tags_artist_share"] == 0.5
    assert r["by_match_status"]["name_ambiguous"]["failure_reason"].startswith("동명이인")
    assert r["by_coverage_class"]["matched_no_tags"]["tracks"] == 1
    assert set(r["by_coverage_class"]) == {"tagged", "matched_no_tags", "no_match:name_ambiguous",
                                           "no_match:name_not_found", "no_match:mbid_not_found"}
    assert r["overall"]["has_tag_vector_listen_share"] == 0.4


def test_integrity_flags_tags_without_evidence():
    c = _cat()
    c.loc[4, "tags"] = ["guess"]          # 동명이인에 태그 → 근거 없는 태그
    c.loc[3, "artist_key"] = "mb:x"       # name_unique 인데 mb: 키
    r = M.coverage_breakdown(c)
    assert r["integrity"]["tags_without_match_evidence_rows"] == 1
    assert r["integrity"]["key_prefix_mismatch_rows"] == 1 and not r["integrity"]["ok"]
