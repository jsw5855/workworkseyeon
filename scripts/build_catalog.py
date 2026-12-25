"""W3 실행: MusicBrainz 태그 → 아티스트 매칭·태그·TF-IDF 벡터·무드 추정 → ListenBrainz 곡 카탈로그.

    uv run python scripts/build_catalog.py extract    # artist.tar.xz -> data/interim/mb_artists.parquet (수 분)
    uv run python scripts/build_catalog.py tags       # 매칭·태그 + 상위 태그 목록(사전 작성용)
    uv run python scripts/build_catalog.py build      # 벡터·무드·catalog.parquet + docs/results/w3_results.json

산출물 (git 제외, 태그 파생물은 CC BY-NC-SA 3.0):
  data/processed/w3/{mb_artist_match, artist_tags, artist_tag_vectors, tag_vocab, artist_mood}.parquet
  data/processed/listenbrainz/catalog.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamo.catalog import musicbrainz, tags as T, tracks  # noqa: E402
from hamo.config import PROJECT_ROOT, load_config  # noqa: E402
from hamo.contracts import CONTRACTS, validate_frame  # noqa: E402
from hamo.data.events import connect  # noqa: E402

RAW = PROJECT_ROOT / "data" / "raw" / "musicbrainz" / "artist.tar.xz"
MB = PROJECT_ROOT / "data" / "interim" / "mb_artists.parquet"
PROC = PROJECT_ROOT / "data" / "processed"
W3 = PROC / "w3"
RESULTS = PROJECT_ROOT / "docs" / "results" / "w3_results.json"
ART = PROJECT_ROOT / "artifacts" / "w3"
ARTISTS = {"lastfm1k": PROC / "lastfm1k" / "artists.parquet", "listenbrainz": PROC / "listenbrainz" / "artists.parquet"}


def con():
    return connect(PROJECT_ROOT / "data" / "interim" / "duckdb_tmp")


def cmd_extract() -> None:
    t = time.time()
    s = musicbrainz.extract_artists(RAW, MB)
    s["elapsed_sec"] = round(time.time() - t, 1)
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "extract.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in s.items() if k != "members"}, [m["name"] for m in s["members"]])


def cmd_tags() -> None:
    c = con()
    W3.mkdir(parents=True, exist_ok=True)
    m = T.match_artists(c, MB, ARTISTS)
    m.to_parquet(W3 / "mb_artist_match.parquet", index=False)
    tg = T.artist_tags(c, MB, m)
    tg.to_parquet(W3 / "artist_tags.parquet", index=False)
    # 사전 작성용: LB 청취 가중 상위 태그
    w = tg.merge(m[["artist_key", "n_listens_lb", "n_listens_lfm"]], on="artist_key")
    top = (w.groupby("tag").agg(artists=("artist_key", "nunique"), lb_listens=("n_listens_lb", "sum"),
                                lfm_listens=("n_listens_lfm", "sum"), genre=("source", lambda s: (s == "genre").any()))
           .sort_values("lb_listens", ascending=False))
    ART.mkdir(parents=True, exist_ok=True)
    top.head(600).to_csv(ART / "top_tags.csv", encoding="utf-8")
    print(m.match_status.value_counts())
    print(top.head(60).to_string())


def coverage(m: pd.DataFrame, has: set[str], col: str) -> dict:
    out = {}
    x = m[m[col].fillna(0) > 0]
    tot = x[col].sum()
    out["artists"] = len(x)
    out["listen_share_with_tags"] = round(float(x[x.artist_key.isin(has)][col].sum() / tot), 4)
    out["by_match_status"] = {k: {"artists": int(len(g)), "listen_share": round(float(g[col].sum() / tot), 4),
                                  "with_tags": int(g.artist_key.isin(has).sum())}
                              for k, g in x.groupby("match_status")}
    return out


def cmd_build() -> None:
    cfg = load_config()
    cc = cfg["catalog"]
    c = con()
    m = pd.read_parquet(W3 / "mb_artist_match.parquet")
    tg = pd.read_parquet(W3 / "artist_tags.parquet")
    vec, vocab = T.tfidf_vectors(tg, cc["tfidf_min_df"])
    vec["version"] = vocab_version = f"mbtags_{cc['tag_dump']}_df{cc['tfidf_min_df']}"
    vec.to_parquet(W3 / "artist_tag_vectors.parquet", index=False)
    vocab.to_parquet(W3 / "tag_vocab.parquet", index=False)
    lex_path = PROJECT_ROOT / cc["mood_lexicon"]
    lex = T.load_lexicon(lex_path)
    mood = T.mood_estimates(tg, lex)
    mood.to_parquet(W3 / "artist_mood.parquet", index=False)

    tracks.track_stats(c, PROC / "listenbrainz" / "events.parquet", PROC / "listenbrainz" / "user_stats.parquet",
                       min_users=cc["track_min_users"], min_dur_obs=cc["duration_min_obs"],
                       max_spread=cc["duration_max_spread"], dur_range=tuple(cc["duration_range_sec"]))
    trk = c.execute("SELECT * FROM trk2").df()
    prior = pd.read_parquet(PROC / "listenbrainz" / "artist_prior.parquet")
    prior = prior[prior.version.str.startswith("full_all_labeled")][["artist_key", "S_a", "n_eff", "prior_status"]]
    tt = T.top_tags(tg).rename("tags")
    cat = (trk.merge(m[["artist_key", "match_status", "mb_mbid"]], on="artist_key", how="left")
              .merge(tt, left_on="artist_key", right_index=True, how="left")
              .merge(mood, on="artist_key", how="left")
              .merge(prior, on="artist_key", how="left"))
    cat["source"] = "listenbrainz"
    cat["source_id"] = cat["recording_mbid"]
    cat["mood_source"] = "artist_tag_lexicon_v1 (아티스트 태그 대리지표, 곡별 측정 아님)"
    cat["prior_status"] = cat["prior_status"].fillna("unobserved")
    cat["version"] = f"catalog_lb_v1_{vocab_version}"
    cat["match_status"] = cat["match_status"].fillna("not_in_artist_table")
    keep = ["track_key", "artist_key", "title", "artist_name", "duration_sec", "duration_status", "source", "source_id",
            "match_status", "tags", "mood_source", "valence", "energy", "acousticness", "mood_confidence",
            "S_a", "n_eff", "prior_status", "n_listens", "n_users", "version"]
    cat = cat[keep].sort_values("n_users", ascending=False).reset_index(drop=True)
    rep = validate_frame(cat, CONTRACTS["catalog"])
    if not rep.ok:
        raise RuntimeError(rep.errors)
    cat.to_parquet(PROC / "listenbrainz" / "catalog.parquet", index=False)

    has = set(tg.artist_key)
    usable = cat[cat.duration_sec.notna() & cat.tags.notna()]
    res = {
        "tag_source": {"dump": cc["tag_dump"], "license_tags": "CC BY-NC-SA 3.0", "mb_artists": int(pd.read_parquet(MB, columns=["mbid"]).shape[0])},
        "match": {"overall": m.match_status.value_counts().to_dict(),
                  "listenbrainz": coverage(m, has, "n_listens_lb"), "lastfm1k": coverage(m, has, "n_listens_lfm")},
        "tags": {"artists_with_tags": len(has), "tag_rows": len(tg), "distinct_tags": int(tg.tag.nunique()),
                 "vocab_size": len(vocab), "vector_artists": int(vec.artist_key.nunique()), "vocab_version": vocab_version,
                 "genre_share_of_rows": round(float((tg.source == "genre").mean()), 4),
                 "tags_per_artist_median": float(tg.groupby("artist_key").size().median())},
        "mood": {"lexicon_tags": len(lex), "artists_with_any_mood": int(mood[list(T.DIMS)].notna().any(axis=1).sum()),
                 "dim_coverage": {d: int(mood[d].notna().sum()) for d in T.DIMS},
                 "confidence_median": round(float(mood.mood_confidence.median()), 4),
                 "dim_summary": {d: {q: round(float(mood[d].quantile(qq)), 3) for q, qq in (("p10", .1), ("p50", .5), ("p90", .9))} for d in T.DIMS}},
        "catalog": {"tracks": len(cat), "with_duration": int(cat.duration_sec.notna().sum()),
                    "duration_status": cat.duration_status.value_counts().to_dict(),
                    "with_tags": int(cat.tags.notna().sum()), "with_mood": int(cat.energy.notna().sum()),
                    "usable_duration_and_tags": len(usable),
                    "usable_and_S_a_observed": int((usable.prior_status == "observed").sum()),
                    "usable_artists": int(usable.artist_key.nunique()),
                    "duration_sec_p50": float(cat.duration_sec.median())},
        "examples": {}
    }
    names = {"Radiohead": None, "BTS": None, "Taylor Swift": None, "Billie Eilish": None, "Slowdive": None, "Norah Jones": None}
    md = mood.merge(m[["artist_key", "display_name"]], on="artist_key")
    for nm in names:
        r = md[md.display_name == nm].head(1)
        if len(r):
            r = r.iloc[0]
            res["examples"][nm] = {"tags": (tt.get(r.artist_key) or [])[:5], **{d: T.safe_round(r[d], 3) for d in T.DIMS},
                                   "confidence": T.safe_round(r.mood_confidence, 3)}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "tags", "build"])
    a = ap.parse_args()
    {"extract": cmd_extract, "tags": cmd_tags, "build": cmd_build}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
