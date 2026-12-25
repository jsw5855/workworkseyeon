"""W3: 우리 아티스트 키 ↔ MusicBrainz 매칭, 아티스트 태그, TF-IDF 태그 벡터, 태그 기반 무드 추정.

- mb:<MBID> 키는 MBID 로 직접 매칭 (match_status='mbid'). 덤프에 없으면 'mbid_not_found'
  (MusicBrainz 에서 병합된 옛 MBID 일 수 있음).
- nm:<이름> 키는 정규화 이름이 MusicBrainz 전체에서 딱 한 아티스트일 때만 매칭 ('name_unique').
  여러 명이면 'name_ambiguous', 없으면 'name_not_found' 로 두고 태그를 붙이지 않는다.
- 무드(valence/energy/acousticness)는 태그 사전(configs/mood_lexicon.yaml)으로 만든 **대리지표**다.
  음향 측정값이 아니며, 사전에 걸린 태그가 없으면 null(0 으로 대체하지 않음).
"""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

DIMS = ("valence", "energy", "acousticness")


def match_artists(con: duckdb.DuckDBPyConnection, mb_parquet: Path, artist_files: dict[str, Path]) -> pd.DataFrame:
    """artist_files: {dataset: artists.parquet}. con 에는 norm_name 매크로가 있어야 한다(events.connect)."""
    union = " UNION ALL ".join(
        f"SELECT '{ds}' AS ds, artist_key, display_name, n_listens, n_users FROM read_parquet('{p.as_posix()}')"
        for ds, p in artist_files.items())
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ours AS
        SELECT artist_key, any_value(display_name) AS display_name,
               sum(n_listens) FILTER (WHERE ds='listenbrainz') AS n_listens_lb,
               sum(n_listens) FILTER (WHERE ds='lastfm1k') AS n_listens_lfm,
               max(n_users) AS max_users
        FROM ({union}) GROUP BY artist_key;
        CREATE OR REPLACE TEMP TABLE mb AS
        SELECT mbid, name, norm_name(name) AS nname, type, country, disambiguation,
               len(tags) AS n_tags, len(genres) AS n_genres
        FROM read_parquet('{mb_parquet.as_posix()}');
        CREATE OR REPLACE TEMP TABLE mb_name AS
        SELECT nname, count(*) AS n_same, any_value(mbid) AS mbid FROM mb WHERE nname IS NOT NULL GROUP BY nname;
    """)
    return con.execute("""
        SELECT o.artist_key, o.display_name, o.n_listens_lb, o.n_listens_lfm, o.max_users,
               CASE WHEN starts_with(o.artist_key, 'mb:') THEN
                        CASE WHEN m1.mbid IS NOT NULL THEN 'mbid' ELSE 'mbid_not_found' END
                    WHEN mn.n_same = 1 THEN 'name_unique'
                    WHEN mn.n_same > 1 THEN 'name_ambiguous'
                    ELSE 'name_not_found' END AS match_status,
               CASE WHEN starts_with(o.artist_key, 'mb:') THEN m1.mbid
                    WHEN mn.n_same = 1 THEN mn.mbid END AS mb_mbid
        FROM ours o
        LEFT JOIN mb m1 ON starts_with(o.artist_key, 'mb:') AND m1.mbid = substr(o.artist_key, 4)
        LEFT JOIN mb_name mn ON starts_with(o.artist_key, 'nm:') AND mn.nname = substr(o.artist_key, 4)
    """).df()


def artist_tags(con: duckdb.DuckDBPyConnection, mb_parquet: Path, matched: pd.DataFrame) -> pd.DataFrame:
    """매칭된 아티스트의 태그 (양수 득표만). source: genre(큐레이션 장르 목록에 있는 태그) / tag."""
    con.register("matched_df", matched[matched.mb_mbid.notna()][["artist_key", "mb_mbid"]])
    return con.execute(f"""
        WITH t AS (
            SELECT mbid, unnest(tags, recursive := true) FROM read_parquet('{mb_parquet.as_posix()}')
        ), g AS (
            SELECT mbid, unnest(genres, recursive := true) FROM read_parquet('{mb_parquet.as_posix()}')
        ), gset AS (SELECT DISTINCT mbid, name FROM g)
        SELECT m.artist_key, t.name AS tag, t.count::INT AS votes,
               CASE WHEN gs.name IS NOT NULL THEN 'genre' ELSE 'tag' END AS source
        FROM matched_df m JOIN t ON t.mbid = m.mb_mbid
        LEFT JOIN gset gs ON gs.mbid = t.mbid AND gs.name = t.name
        WHERE t.count > 0
    """).df()


def tfidf_vectors(tags: pd.DataFrame, min_df: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """tf = log1p(votes), idf = log(N / df) (태그 있는 아티스트 기준), 아티스트별 L2 정규화.
    반환: (vectors: artist_key, tag, weight), (vocab: tag, df, idf)."""
    n_art = tags.artist_key.nunique()
    df_ = tags.groupby("tag").artist_key.nunique().rename("df").reset_index()
    vocab = df_[df_["df"] >= min_df].copy()
    vocab["idf"] = np.log(n_art / vocab["df"])
    v = tags.merge(vocab[["tag", "idf"]], on="tag")
    v = v.groupby(["artist_key", "tag"], as_index=False).agg(votes=("votes", "max"), idf=("idf", "first"))
    v["weight"] = np.log1p(v["votes"]) * v["idf"]
    v = v[v.weight > 0]
    norm = np.sqrt(v.groupby("artist_key").weight.transform(lambda s: (s ** 2).sum()))
    v["weight"] = v["weight"] / norm
    return v[["artist_key", "tag", "weight"]].reset_index(drop=True), vocab.sort_values("df", ascending=False)


def load_lexicon(path: Path) -> dict[str, dict[str, float]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    lex: dict[str, dict[str, float]] = {}
    for tag, vals in raw["tags"].items():
        lex[str(tag).lower()] = {d: float(vals[d]) for d in DIMS if vals.get(d) is not None}
    return lex


def mood_estimates(tags: pd.DataFrame, lex: dict[str, dict[str, float]]) -> pd.DataFrame:
    """차원별 가중 평균 (가중치 log1p(votes)). confidence = 사전에 걸린 태그 가중치 / 전체 태그 가중치."""
    t = tags.groupby(["artist_key", "tag"], as_index=False).votes.max()
    t["w"] = np.log1p(t["votes"])
    total = t.groupby("artist_key").w.sum()
    rows = []
    for d in DIMS:
        vals = {k: v[d] for k, v in lex.items() if d in v}
        x = t[t.tag.isin(vals)].copy()
        x["x"] = x.tag.map(vals).astype(float)
        x["wx"] = x["w"].astype(float) * x["x"]
        g = x.groupby("artist_key").agg(wx=("wx", "sum"), w=("w", "sum"))
        rows.append((g.wx / g.w).rename(d))
    out = pd.concat(rows, axis=1)
    matched_w = t[t.tag.isin(lex)].groupby("artist_key").w.sum()
    out["mood_confidence"] = (matched_w / total).reindex(out.index)
    out["mood_tags_matched"] = t[t.tag.isin(lex)].groupby("artist_key").tag.count().reindex(out.index)
    return out.reset_index().rename(columns={"index": "artist_key"})


def top_tags(tags: pd.DataFrame, k: int = 5) -> pd.Series:
    t = tags.sort_values(["artist_key", "votes"], ascending=[True, False])
    return t.groupby("artist_key").tag.apply(lambda s: list(s.head(k)))


def safe_round(x: float, nd: int = 4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, nd)
