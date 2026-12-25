"""시연용 데모 데이터 묶음 만들기 (공개 저장소에 올려 클라우드 화면이 돌게 하는 작은 부분 집합).

    uv run python scripts/build_demo_bundle.py            # demo/data/ 아래에 생성 (약 1분)

담는 것 (ListenBrainz 2023–2025 + MusicBrainz 태그 파생, 결정 DS01):
  - catalog: 길이 있는 곡 중 청취자 수 상위 (아티스트당 최대 PER_ARTIST곡, 전체 MAX_TRACKS곡)
  - artist_prior: 위 곡의 아티스트, 시연용 버전(full_all_labeled_*)만
  - w3 태그 벡터: 위 아티스트만, 태그 어휘는 전체
  - 페르소나 3명(기록 많음/보통/적음)의 profiles·user_known_items·user_stats
    · user_id 는 가명(demo_<해시>)으로 바꾼다. 원래 ListenBrainz ID·사용자명은 넣지 않는다.
    · 비정상 의심 사용자는 고르지 않는다.
라이선스: ListenBrainz 청취 데이터 CC0, MusicBrainz 태그·장르 파생물 CC BY-NC-SA 3.0 (demo/README.md 에 출처 표시).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SRC = ROOT / "data" / "processed"
OUT = ROOT / "demo" / "data"
MAX_TRACKS = 40_000
PER_ARTIST = 15
PROFILE_VERSION = "taste_demo_v1"
PRIOR_PREFIX = "full_all_labeled_"
# app/hamo_app.py 의 실데이터 페르소나와 같은 기준 (기록량 artist-day 범위)
PERSONAS = (("rich", 3000, 6000), ("mid", 600, 1200), ("sparse", 5, 40))


def pseudo(uid: str) -> str:
    return "demo_" + hashlib.sha256(("hamo-demo|" + uid).encode()).hexdigest()[:8]


def main() -> None:
    lb, w3 = SRC / "listenbrainz", SRC / "w3"
    for p in (lb / "catalog.parquet", lb / "artist_prior.parquet", lb / "profiles.parquet",
              lb / "user_known_items.parquet", lb / "user_stats.parquet", w3 / "artist_tag_vectors.parquet",
              w3 / "tag_vocab.parquet"):
        if not p.exists():
            sys.exit(f"없음: {p} — W1~W4 산출물이 먼저 필요합니다.")
    (OUT / "listenbrainz").mkdir(parents=True, exist_ok=True)
    (OUT / "w3").mkdir(parents=True, exist_ok=True)
    c = duckdb.connect()

    # 1) 페르소나 선택 (실데이터 화면과 같은 규칙: 정상 사용자 중 해시 순 첫 번째)
    prof = pd.read_parquet(lb / "profiles.parquet", filters=[("profile_version", "==", PROFILE_VERSION)])
    us = pd.read_parquet(lb / "user_stats.parquet")
    cand = prof.merge(us[["user_id", "flag_abnormal_rate"]], on="user_id")
    cand = cand[~cand.flag_abnormal_rate].copy()
    cand["h"] = cand.user_id.map(lambda u: hashlib.sha256(u.encode()).hexdigest()[:6])
    cand = cand.sort_values("h")
    chosen: list[str] = []
    for _, lo, hi in PERSONAS:
        x = cand[cand.n_valid_artist_days.between(lo, hi)]
        if len(x):
            chosen.append(x.iloc[0].user_id)
    mapping = {u: pseudo(u) for u in chosen}

    # 2) 카탈로그 부분 집합
    cat = c.execute(f"""
        select * exclude (rn) from (
          select *, row_number() over (partition by artist_key order by n_users desc, n_listens desc, track_key) rn
          from '{lb / "catalog.parquet"}' where duration_sec is not null)
        where rn <= {PER_ARTIST}
        order by n_users desc, n_listens desc, track_key limit {MAX_TRACKS}""").df()
    artists = set(cat.artist_key)
    cat.to_parquet(OUT / "listenbrainz" / "catalog.parquet", index=False, compression="zstd")

    prior = pd.read_parquet(lb / "artist_prior.parquet")
    prior = prior[prior.version.str.startswith(PRIOR_PREFIX)]
    prior[prior.artist_key.isin(artists)].to_parquet(OUT / "listenbrainz" / "artist_prior.parquet", index=False,
                                                     compression="zstd")

    tv = pd.read_parquet(w3 / "artist_tag_vectors.parquet")
    tv[tv.artist_key.isin(artists)].to_parquet(OUT / "w3" / "artist_tag_vectors.parquet", index=False,
                                               compression="zstd")
    pd.read_parquet(w3 / "tag_vocab.parquet").to_parquet(OUT / "w3" / "tag_vocab.parquet", index=False,
                                                         compression="zstd")

    # 3) 페르소나 개인 데이터 (가명 처리)
    p = prof[prof.user_id.isin(chosen)].copy()
    p["user_id"] = p.user_id.map(mapping)
    p.to_parquet(OUT / "listenbrainz" / "profiles.parquet", index=False, compression="zstd")
    s = us[us.user_id.isin(chosen)].copy()
    s["user_id"] = s.user_id.map(mapping)
    s.to_parquet(OUT / "listenbrainz" / "user_stats.parquet", index=False, compression="zstd")
    k = pd.read_parquet(lb / "user_known_items.parquet", filters=[("user_id", "in", chosen)])
    k["user_id"] = k.user_id.map(mapping)
    k.sort_values(["user_id", "artist_key", "track_key"]).to_parquet(
        OUT / "listenbrainz" / "user_known_items.parquet", index=False, compression="zstd")

    sizes = {str(f.relative_to(OUT)).replace("\\", "/"): round(f.stat().st_size / 1e6, 2)
             for f in sorted(OUT.rglob("*.parquet"))}
    manifest = {
        "built_from": "data/processed (ListenBrainz 2023–2025 + MusicBrainz 2026-12-23 태그)",
        "max_tracks": MAX_TRACKS, "per_artist": PER_ARTIST, "profile_version": PROFILE_VERSION,
        "n_tracks": len(cat), "n_artists": len(artists), "n_personas": len(chosen),
        "known_items_rows": len(k), "size_mb": sizes, "total_mb": round(sum(sizes.values()), 2),
        "license": {"listenbrainz": "CC0 1.0", "musicbrainz_tags": "CC BY-NC-SA 3.0"},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
