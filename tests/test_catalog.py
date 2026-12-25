"""W3 매칭·태그·TF-IDF·무드·곡 길이 규칙을 합성 데이터로 확인한다."""

import numpy as np
import pandas as pd
import pytest

from hamo.catalog import musicbrainz, tags as T, tracks
from hamo.data.events import connect

M1, M2, M3, M4 = ("11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222",
                  "33333333-3333-3333-3333-333333333333", "44444444-4444-4444-4444-444444444444")


@pytest.fixture()
def env(tmp_path):
    mb = [
        {"mbid": M1, "name": "Radiohead", "sort_name": None, "disambiguation": None, "type": "Group", "country": "GB",
         "tags": [{"name": "rock", "count": 5}, {"name": "sad", "count": 2}, {"name": "junk", "count": 0}],
         "genres": [{"name": "rock", "count": 5}]},
        {"mbid": M2, "name": "Solo Act", "sort_name": None, "disambiguation": None, "type": None, "country": None,
         "tags": [{"name": "folk", "count": 3}], "genres": []},
        {"mbid": M3, "name": "V", "sort_name": None, "disambiguation": "a", "type": None, "country": None,
         "tags": [{"name": "k-pop", "count": 1}], "genres": []},
        {"mbid": M4, "name": "V", "sort_name": None, "disambiguation": "b", "type": None, "country": None,
         "tags": [], "genres": []},
    ]
    mbp = tmp_path / "mb.parquet"
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(mb, musicbrainz.SCHEMA), mbp)
    arts = pd.DataFrame({
        "artist_key": [f"mb:{M1}", "mb:99999999-9999-9999-9999-999999999999", "nm:solo act", "nm:v", "nm:nobody"],
        "display_name": ["Radiohead", "Gone", "Solo Act", "V", "Nobody"],
        "n_listens": [100, 5, 10, 50, 1], "n_users": [10, 1, 2, 5, 1]})
    ap = tmp_path / "artists.parquet"
    arts.to_parquet(ap)
    con = connect(tmp_path / "tmp")
    m = T.match_artists(con, mbp, {"listenbrainz": ap})
    return con, mbp, m


def test_parse_line():
    r = musicbrainz.parse_line(b'{"id":"ABC","name":"X","tags":[{"name":" Rock ","count":2}],"genres":[]}')
    assert r["mbid"] == "abc" and r["tags"] == [{"name": "rock", "count": 2}]
    assert musicbrainz.parse_line(b"  ") is None


def test_match_status(env):
    _, _, m = env
    st = m.set_index("artist_key").match_status
    assert st[f"mb:{M1}"] == "mbid"
    assert st["mb:99999999-9999-9999-9999-999999999999"] == "mbid_not_found"
    assert st["nm:solo act"] == "name_unique"
    assert st["nm:v"] == "name_ambiguous"          # 동명이인은 붙이지 않는다
    assert st["nm:nobody"] == "name_not_found"
    assert m.set_index("artist_key").mb_mbid["nm:solo act"] == M2
    assert pd.isna(m.set_index("artist_key").mb_mbid["nm:v"])


def test_artist_tags_positive_votes_and_genre_flag(env):
    con, mbp, m = env
    tg = T.artist_tags(con, mbp, m)
    r = tg[tg.artist_key == f"mb:{M1}"].set_index("tag")
    assert "junk" not in r.index                    # 0표 태그 제외
    assert r.loc["rock", "source"] == "genre" and r.loc["sad", "source"] == "tag"
    assert set(tg.artist_key) == {f"mb:{M1}", "nm:solo act"}


def test_tfidf_l2_and_min_df():
    tg = pd.DataFrame({"artist_key": ["a", "a", "b", "b", "c"], "tag": ["rock", "sad", "rock", "folk", "rock"],
                       "votes": [5, 2, 1, 3, 1]})
    v, vocab = T.tfidf_vectors(tg, min_df=1)
    assert "rock" not in set(v.tag)                 # 모든 아티스트에 있으면 idf=0 -> 제외
    norms = v.groupby("artist_key").weight.apply(lambda s: float(np.sqrt((s ** 2).sum())))
    assert np.allclose(norms.to_numpy(), 1.0)
    v2, vocab2 = T.tfidf_vectors(tg, min_df=2)
    assert set(vocab2.tag) == {"rock"}


def test_mood_nulls_and_confidence():
    tg = pd.DataFrame({"artist_key": ["a", "a", "b"], "tag": ["metal", "unknowntag", "unknowntag"], "votes": [3, 3, 1]})
    lex = {"metal": {"energy": 0.9, "valence": 0.3}}
    md = T.mood_estimates(tg, lex).set_index("artist_key")
    assert md.loc["a", "energy"] == pytest.approx(0.9)
    assert pd.isna(md.loc["a", "acousticness"])     # 사전에 없는 차원은 null
    assert md.loc["a", "mood_confidence"] == pytest.approx(0.5)
    assert "b" not in md.index                      # 걸린 태그가 없으면 추정 없음


def test_track_duration_rules(tmp_path):
    rows = []
    def add(user, track, dur, artist="mb:x", n=1):
        for _ in range(n):
            rows.append({"user_id": user, "track_key": track, "artist_key": artist, "track_name_orig": track,
                         "artist_name_orig": "X", "track_mbid_orig": None, "duration_ms": dur})
    for u in ("u1", "u2", "u3"):
        add(u, "ok", 200_000)
        add(u, "nodur", None)
        add(u, "messy", {"u1": 100_000, "u2": 200_000, "u3": 300_000}[u])
    add("u1", "few", 200_000); add("u2", "few", None); add("u3", "few", None)
    add("u1", "rare", 200_000)                      # 청취자 1명 -> 제외
    add("bot", "ok", 1, n=50)                       # 비정상 사용자는 집계에서 제외
    ev = tmp_path / "events.parquet"; pd.DataFrame(rows).to_parquet(ev)
    us = tmp_path / "us.parquet"
    pd.DataFrame({"user_id": ["u1", "u2", "u3", "bot"], "flag_abnormal_rate": [False, False, False, True]}).to_parquet(us)
    con = connect(tmp_path / "tmp")
    tracks.track_stats(con, ev, us, min_users=3, min_dur_obs=2, max_spread=0.05, dur_range=(30, 1200))
    t = con.execute("SELECT * FROM trk2").df().set_index("track_key")
    assert "rare" not in t.index
    assert t.loc["ok", "duration_sec"] == 200.0 and t.loc["ok", "n_listens"] == 3
    assert t.loc["nodur", "duration_status"] == "no_duration"
    assert t.loc["few", "duration_status"] == "too_few_duration_obs" and pd.isna(t.loc["few", "duration_sec"])
    assert t.loc["messy", "duration_status"] == "duration_inconsistent"
