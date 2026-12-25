"""W1: 원본 청취 로그 → 공통 events.parquet + 식별자 매핑 + 사용자 통계 + 품질 리포트 (로드맵 §3.2, §3.3, §8.1).

두 데이터셋(Last.fm-1K TSV, ListenBrainz 추출 parquet)을 같은 stage 열로 맞춘 뒤 공통 규칙을 적용한다.

식별자 규칙 (status=PROPOSED, docs/decision_log.md I01~I04):
- 이름 정규화: NFC → 소문자 → 앞뒤 공백 제거 → 연속 공백 1칸. 'the' 제거 등 공격적 정규화는 하지 않는다.
- artist_key
    mbid           : 유효한 artist MBID가 있으면 'mb:<mbid>'
    name_to_unique_mbid : MBID 없는 행인데, 같은 데이터셋에서 그 정규화 이름이 정확히 1개 MBID에만 쓰였으면 그 MBID로 병합
    name_to_dominant_mbid : 그 이름이 여러 MBID에 쓰였지만 한 MBID가 MBID 청취의 DOMINANT_SHARE(90%) 이상이면
                     그 MBID로 병합 (소수 MBID는 태깅 오류로 간주. MBID가 붙은 행 자체는 제공값 유지)
    ambiguous_name : 그 이름이 여러 MBID에 고르게 쓰였으면 병합하지 않고 'nm:<이름>' (동명 아티스트 가능성)
    name_only      : MBID 정보가 전혀 없는 이름은 'nm:<이름>'
- track_key = 'tr:' + md5(artist_key + 0x1f + 정규화 곡명)[:16]. 곡명이 없으면 null.
  (아티스트를 포함해 동명 곡 충돌 방지. 버전/커버 구분은 이름 수준 한계로 남는다.)
- 제외(격리): 사용자/시각/아티스트(이름·MBID 모두) 식별 불가, 시각 범위 밖. 사유별로 excluded.parquet 저장.
- 완전 동일 행(사용자·초 단위 시각·원본 아티스트·곡 필드 동일)은 중복 제출로 보고 1건만 남긴다. 반복 청취는 시각이 달라 보존된다.
- 비정상 청취 속도 사용자는 삭제하지 않고 user_stats.flag_abnormal_rate 로 표시만 한다(W2에서 제외 여부 결정).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

MBID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

# PROPOSED: 하루 500건 ≈ 3분 곡을 24시간 연속 재생하는 수준
ABNORMAL_DAILY = 500
ABNORMAL_SHARE = 0.05
ABNORMAL_MAX_DAILY = 2000

MIN_VALID_TS = "2002-01-01"  # Last.fm 서비스 시작 이전 시각은 오류로 간주
DOMINANT_SHARE = 0.9  # PROPOSED (decision_log I07)


def connect(tmp_dir: Path, memory_limit: str = "20GB") -> duckdb.DuckDBPyConnection:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"""
        CREATE OR REPLACE MACRO norm_name(x) AS
            nullif(lower(trim(regexp_replace(nfc_normalize(x), '\\s+', ' ', 'g'))), '');
        CREATE OR REPLACE MACRO valid_mbid(x) AS
            CASE WHEN regexp_full_match(lower(trim(x)), '{MBID_RE}') THEN lower(trim(x)) END;
    """)
    return con


# ---------------------------------------------------------------- stage (데이터셋별)

def stage_lastfm(con: duckdb.DuckDBPyConnection, tsv: Path) -> None:
    con.execute(f"""
        CREATE OR REPLACE VIEW raw AS
        SELECT * FROM read_csv('{tsv.as_posix()}', delim='\t', header=false, quote='', escape='',
            columns={{'user_id':'VARCHAR','ts':'VARCHAR','artist_mbid':'VARCHAR','artist_name':'VARCHAR',
                      'track_mbid':'VARCHAR','track_name':'VARCHAR'}},
            all_varchar=true, strict_mode=false, null_padding=true);
        CREATE OR REPLACE TABLE stage AS
        SELECT nullif(trim(user_id), '') AS user_id,
               try_strptime(ts, '%Y-%m-%dT%H:%M:%SZ') AS ts_utc,
               nullif(artist_name, '') AS artist_name_orig,
               nullif(artist_mbid, '') AS artist_mbid_orig,
               nullif(track_name, '') AS track_name_orig,
               nullif(track_mbid, '') AS track_mbid_orig,
               CASE WHEN nullif(artist_mbid, '') IS NULL THEN 0 ELSE 1 END AS artist_mbid_count,
               CAST(NULL AS BIGINT) AS duration_ms,
               CAST(NULL AS VARCHAR) AS music_service
        FROM raw;
    """)


def stage_listenbrainz(con: duckdb.DuckDBPyConnection, parquet_dir: Path) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE stage AS
        SELECT 'lb_' || CAST(user_id AS VARCHAR) AS user_id,
               make_timestamp(ts * 1000000) AS ts_utc,
               artist_name AS artist_name_orig,
               CASE WHEN len(artist_mbids) = 1 THEN artist_mbids[1] END AS artist_mbid_orig,
               track_name AS track_name_orig,
               recording_mbid AS track_mbid_orig,
               coalesce(len(artist_mbids), 0) AS artist_mbid_count,
               duration_ms,
               music_service
        FROM read_parquet('{(parquet_dir / "part-*.parquet").as_posix()}');
    """)


# ---------------------------------------------------------------- 공통 처리

def _q(con, sql) -> list[dict]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _one(con, sql):
    return con.execute(sql).fetchone()[0]


def build(con: duckdb.DuckDBPyConnection, dataset: str, out_dir: Path, ts_max_exclusive: str,
          review_sample: int = 50, seed: float = 0.42) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ("events.parquet", "artist_mapping.parquet"):
        if (out_dir / f).exists():
            raise FileExistsError(f"{out_dir / f} 이미 존재. 덮어쓰지 않음 (새 run 경로를 쓰거나 직접 삭제)")
    t0 = time.time()
    rep: dict = {"dataset": dataset, "rules_status": "PROPOSED",
                 "created_at": datetime.now(timezone.utc).isoformat()}

    # 1) 정규화 + 제외 사유
    con.execute(f"""
        CREATE OR REPLACE TABLE s1 AS
        SELECT *,
               norm_name(artist_name_orig) AS artist_norm,
               norm_name(track_name_orig) AS track_norm,
               valid_mbid(artist_mbid_orig) AS artist_mbid,
               valid_mbid(track_mbid_orig) AS track_mbid,
               CASE
                 WHEN user_id IS NULL THEN 'missing_user'
                 WHEN ts_utc IS NULL THEN 'missing_or_unparsable_ts'
                 WHEN ts_utc < TIMESTAMP '{MIN_VALID_TS}' OR ts_utc >= TIMESTAMP '{ts_max_exclusive}'
                      THEN 'ts_out_of_range'
                 WHEN norm_name(artist_name_orig) IS NULL AND valid_mbid(artist_mbid_orig) IS NULL
                      THEN 'missing_artist'
               END AS exclude_reason
        FROM stage;
    """)
    rep["rows_input"] = _one(con, "SELECT count(*) FROM s1")
    rep["excluded_by_reason"] = {r["exclude_reason"]: r["n"] for r in _q(con,
        "SELECT exclude_reason, count(*) n FROM s1 WHERE exclude_reason IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")}
    rep["mbid_raw"] = _q(con, """
        SELECT count(*) FILTER (WHERE artist_mbid_orig IS NOT NULL) AS artist_mbid_present,
               count(*) FILTER (WHERE artist_mbid_orig IS NOT NULL AND artist_mbid IS NULL) AS artist_mbid_invalid,
               count(*) FILTER (WHERE artist_mbid_count > 1) AS multi_artist_mbid_rows,
               count(*) FILTER (WHERE track_mbid_orig IS NOT NULL) AS track_mbid_present,
               count(*) FILTER (WHERE track_mbid_orig IS NOT NULL AND track_mbid IS NULL) AS track_mbid_invalid,
               count(*) FILTER (WHERE track_norm IS NULL) AS track_name_missing
        FROM s1 WHERE exclude_reason IS NULL""")[0]
    con.execute(f"COPY (SELECT * EXCLUDE (artist_norm, track_norm, artist_mbid, track_mbid) FROM s1 "
                f"WHERE exclude_reason IS NOT NULL) TO '{(out_dir / 'excluded.parquet').as_posix()}' (FORMAT parquet)")

    # 2) 완전 동일 행 중복 제거
    con.execute("""
        CREATE OR REPLACE TABLE s2 AS
        SELECT user_id, ts_utc, artist_name_orig, artist_mbid_orig, track_name_orig, track_mbid_orig,
               any_value(artist_norm) artist_norm, any_value(track_norm) track_norm,
               any_value(artist_mbid) artist_mbid, any_value(track_mbid) track_mbid,
               any_value(duration_ms) duration_ms, any_value(music_service) music_service,
               count(*) AS dup_n
        FROM s1 WHERE exclude_reason IS NULL
        GROUP BY user_id, ts_utc, artist_name_orig, artist_mbid_orig, track_name_orig, track_mbid_orig;
    """)
    con.execute("DROP TABLE s1")
    rep["exact_duplicates_removed"] = _one(con, "SELECT coalesce(sum(dup_n - 1), 0) FROM s2")
    rep["rows_after_dedup"] = _one(con, "SELECT count(*) FROM s2")

    # 3) 아티스트 매핑
    con.execute("""
        CREATE OR REPLACE TABLE name_mbid AS
        SELECT artist_norm, artist_mbid, count(*) n FROM s2
        WHERE artist_mbid IS NOT NULL AND artist_norm IS NOT NULL GROUP BY 1, 2;
        CREATE OR REPLACE TABLE name_stats AS
        SELECT artist_norm, count(*) n_mbids, arg_max(artist_mbid, n) top_mbid,
               max(n) / sum(n) AS top_share FROM name_mbid GROUP BY 1;
        CREATE OR REPLACE TABLE s3 AS
        SELECT s2.*,
               CASE WHEN s2.artist_mbid IS NOT NULL THEN 'mb:' || s2.artist_mbid
                    WHEN ns.n_mbids = 1 OR ns.top_share >= {dom} THEN 'mb:' || ns.top_mbid
                    ELSE 'nm:' || s2.artist_norm END AS artist_key,
               CASE WHEN s2.artist_mbid IS NOT NULL THEN 'mbid'
                    WHEN ns.n_mbids = 1 THEN 'name_to_unique_mbid'
                    WHEN ns.top_share >= {dom} THEN 'name_to_dominant_mbid'
                    WHEN ns.n_mbids > 1 THEN 'ambiguous_name'
                    ELSE 'name_only' END AS mapping_status
        FROM s2 LEFT JOIN name_stats ns USING (artist_norm);
    """.replace("{dom}", str(DOMINANT_SHARE)))
    con.execute("DROP TABLE s2")
    rep["mapping_rows"] = {r["mapping_status"]: r["n"] for r in _q(con,
        "SELECT mapping_status, count(*) n FROM s3 GROUP BY 1 ORDER BY 2 DESC")}
    rep["mapping_keys"] = {r["mapping_status"]: r["n"] for r in _q(con,
        "SELECT mapping_status, count(DISTINCT artist_key) n FROM s3 GROUP BY 1 ORDER BY 2 DESC")}
    rep["mbid_with_multiple_names"] = _one(con,
        "SELECT count(*) FROM (SELECT artist_mbid FROM name_mbid GROUP BY 1 HAVING count(*) > 1)")
    rep["names_with_multiple_mbids"] = _one(con, "SELECT count(*) FROM name_stats WHERE n_mbids > 1")
    rep["names_multi_mbid_dominant"] = _one(con,
        f"SELECT count(*) FROM name_stats WHERE n_mbids > 1 AND top_share >= {DOMINANT_SHARE}")

    con.execute(f"""
        COPY (
          SELECT artist_mbid AS source_id, artist_norm AS source_name,
                 any_value(artist_name_orig) AS source_name_example,
                 artist_key, mapping_status,
                 CASE mapping_status WHEN 'mbid' THEN 'provider_mbid'
                      WHEN 'name_to_unique_mbid' THEN 'normalized_name_unique_mbid'
                      WHEN 'name_to_dominant_mbid' THEN 'normalized_name_dominant_mbid'
                      ELSE 'normalized_name' END AS method,
                 CASE mapping_status WHEN 'mbid' THEN 'high' WHEN 'name_to_unique_mbid' THEN 'medium'
                      WHEN 'name_to_dominant_mbid' THEN 'medium' ELSE 'low' END AS confidence,
                 'unreviewed' AS review_status,
                 count(*) AS n_listens, count(DISTINCT user_id) AS n_users
          FROM s3 GROUP BY artist_mbid, artist_norm, artist_key, mapping_status
        ) TO '{(out_dir / 'artist_mapping.parquet').as_posix()}' (FORMAT parquet);
    """)

    # 수기 검수용 표본
    con.execute(f"""
        COPY (
          SELECT 'ambiguous_name' AS kind, ns.artist_norm, nm.artist_mbid, nm.n
          FROM (SELECT * FROM name_stats WHERE n_mbids > 1 AND top_share < {DOMINANT_SHARE}
                ORDER BY hash(artist_norm || '{seed}') LIMIT {review_sample}) ns
          JOIN name_mbid nm USING (artist_norm)
          UNION ALL
          SELECT 'name_to_dominant_mbid', ns.artist_norm, nm.artist_mbid, nm.n
          FROM (SELECT * FROM name_stats WHERE n_mbids > 1 AND top_share >= {DOMINANT_SHARE}
                ORDER BY hash(artist_norm || '{seed}') LIMIT {review_sample}) ns
          JOIN name_mbid nm USING (artist_norm)
          UNION ALL
          SELECT 'name_to_unique_mbid', artist_norm, top_mbid, NULL
          FROM (SELECT DISTINCT ns.artist_norm, ns.top_mbid FROM name_stats ns
                JOIN (SELECT DISTINCT artist_norm FROM s3 WHERE mapping_status='name_to_unique_mbid') x USING (artist_norm)
                ORDER BY hash(artist_norm || '{seed}') LIMIT {review_sample})
          ORDER BY kind, artist_norm, n DESC NULLS LAST
        ) TO '{(out_dir / 'mapping_review_sample.csv').as_posix()}' (HEADER);
    """)

    # 4) events.parquet
    con.execute(f"""
        COPY (
          SELECT user_id, ts_utc, CAST(ts_utc AS DATE) AS day_utc, artist_key,
                 CASE WHEN track_norm IS NOT NULL
                      THEN 'tr:' || substr(md5(artist_key || chr(31) || track_norm), 1, 16) END AS track_key,
                 artist_name_orig, track_name_orig, artist_mbid_orig, track_mbid_orig, mapping_status,
                 duration_ms, music_service
          FROM s3 ORDER BY user_id, ts_utc
        ) TO '{(out_dir / 'events.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000);
    """)
    con.execute(f"CREATE OR REPLACE VIEW ev AS SELECT * FROM read_parquet('{(out_dir / 'events.parquet').as_posix()}')")
    con.execute("DROP TABLE s3")

    # 5) 아티스트·사용자 통계
    con.execute(f"""
        COPY (
          SELECT artist_key, mode(artist_name_orig) AS display_name, any_value(mapping_status) AS mapping_status,
                 count(*) n_listens, count(DISTINCT user_id) n_users,
                 count(DISTINCT (user_id, day_utc)) n_user_days, min(day_utc) first_day, max(day_utc) last_day
          FROM ev GROUP BY artist_key
        ) TO '{(out_dir / 'artists.parquet').as_posix()}' (FORMAT parquet);
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE daily AS SELECT user_id, day_utc, count(*) n FROM ev GROUP BY 1, 2;
        CREATE OR REPLACE TABLE gaps AS
        SELECT user_id, max(gap) max_gap_days FROM (
          SELECT user_id, day_utc - lag(day_utc) OVER (PARTITION BY user_id ORDER BY day_utc) AS gap FROM daily
        ) GROUP BY 1;
        CREATE OR REPLACE TABLE ua AS
        SELECT user_id, count(*) n_artists, max(n) / sum(n) AS top_artist_share
        FROM (SELECT user_id, artist_key, count(*) n FROM ev GROUP BY 1, 2)
        GROUP BY 1;
        CREATE OR REPLACE TABLE ut AS SELECT user_id, count(DISTINCT track_key) n_tracks FROM ev GROUP BY 1;
        COPY (
          SELECT d.user_id, sum(d.n) n_listens, count(*) n_active_days, min(d.day_utc) first_day, max(d.day_utc) last_day,
                 max(d.day_utc) - min(d.day_utc) + 1 AS span_days,
                 max(d.n) max_daily, quantile_cont(d.n, 0.99) p99_daily,
                 avg(CASE WHEN d.n > {ABNORMAL_DAILY} THEN 1 ELSE 0 END) share_days_over_{ABNORMAL_DAILY},
                 any_value(g.max_gap_days) max_gap_days,
                 any_value(ua.n_artists) n_artists, any_value(ut.n_tracks) n_tracks,
                 any_value(ua.top_artist_share) top_artist_share,
                 (avg(CASE WHEN d.n > {ABNORMAL_DAILY} THEN 1 ELSE 0 END) > {ABNORMAL_SHARE}
                  OR max(d.n) > {ABNORMAL_MAX_DAILY}) AS flag_abnormal_rate
          FROM daily d LEFT JOIN gaps g USING (user_id) LEFT JOIN ua USING (user_id) LEFT JOIN ut USING (user_id)
          GROUP BY d.user_id
        ) TO '{(out_dir / 'user_stats.parquet').as_posix()}' (FORMAT parquet);
    """)
    con.execute(f"CREATE OR REPLACE VIEW us AS SELECT * FROM read_parquet('{(out_dir / 'user_stats.parquet').as_posix()}')")
    con.execute(f"CREATE OR REPLACE VIEW ar AS SELECT * FROM read_parquet('{(out_dir / 'artists.parquet').as_posix()}')")

    # 6) 리포트
    rep["events"] = _q(con, """
        SELECT count(*) rows, count(DISTINCT user_id) users, count(DISTINCT artist_key) artists,
               count(DISTINCT track_key) tracks, min(ts_utc) ts_min, max(ts_utc) ts_max,
               avg(CASE WHEN track_key IS NULL THEN 1 ELSE 0 END) track_key_null_share
        FROM ev""")[0]
    qs = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    def quant(view, col):
        row = _q(con, f"SELECT {', '.join(f'quantile_cont({col}, {q}) AS q{int(q*100)}' for q in qs)}, "
                      f"min({col}) AS min, max({col}) AS max, avg({col}) AS mean FROM {view}")[0]
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}
    rep["user_distribution"] = {c: quant("us", c) for c in
        ["n_listens", "n_active_days", "span_days", "n_artists", "n_tracks", "max_daily",
         "max_gap_days", "top_artist_share"]}
    rep["users_flag_abnormal_rate"] = _one(con, "SELECT count(*) FROM us WHERE flag_abnormal_rate")
    rep["users_active_days_ge"] = {d: _one(con, f"SELECT count(*) FROM us WHERE n_active_days >= {d}")
                                   for d in (30, 90, 180, 365)}
    rep["artist_distribution"] = {c: quant("ar", c) for c in ["n_users", "n_user_days", "n_listens"]}
    rep["artists_single_listener_share"] = _one(con, "SELECT avg(CASE WHEN n_users = 1 THEN 1 ELSE 0 END) FROM ar")
    rep["listens_share_top1pct_artists"] = _one(con, """
        SELECT sum(n_listens) FILTER (WHERE rk <= cnt * 0.01) / sum(n_listens)
        FROM (SELECT n_listens, row_number() OVER (ORDER BY n_listens DESC) rk, count(*) OVER () cnt FROM ar)""")
    rep["mapping_status_share_of_listens"] = {k: round(v / rep["events"]["rows"], 4)
                                              for k, v in rep["mapping_rows"].items()}
    rep["music_service_top"] = {r["s"]: r["n"] for r in _q(con,
        "SELECT coalesce(music_service, '(none)') s, count(*) n FROM ev GROUP BY 1 ORDER BY 2 DESC LIMIT 10")}
    rep["yearly_listens"] = {str(r["y"]): r["n"] for r in _q(con,
        "SELECT year(day_utc) y, count(*) n FROM ev GROUP BY 1 ORDER BY 1")}
    rep["fingerprint"] = {
        "rows": rep["events"]["rows"],
        "hash_sum": _one(con, "SELECT sum(hash(user_id, ts_utc, artist_key, track_key)) FROM ev"),
    }
    rep["thresholds"] = {"abnormal_daily": ABNORMAL_DAILY, "abnormal_share": ABNORMAL_SHARE,
                         "abnormal_max_daily": ABNORMAL_MAX_DAILY, "min_valid_ts": MIN_VALID_TS,
                         "dominant_share": DOMINANT_SHARE,
                         "ts_max_exclusive": ts_max_exclusive}
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "quality_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return rep
