"""W3: ListenBrainz 청취 기록에서 시연용 곡 카탈로그(catalog.parquet) 만들기.

- 곡 = W1 track_key (아티스트 키 + 정규화 곡명). 버전·리마스터는 구분하지 않는다(I03 한계).
- duration_sec: 그 곡 청취 기록에 실린 duration_ms 의 중앙값. 기록이 min_dur_obs 개 미만이거나,
  사분위 범위가 중앙값의 max_spread 를 넘거나, 범위 밖이면 null (평균 대체 금지, §3.6).
- 무드는 **아티스트 태그 기반 대리지표**를 곡에 그대로 붙인 것이다(mood_source 에 명시). 곡별 측정값이 아니다.
- 비정상 의심 사용자(I06)의 청취는 n_users·n_listens 집계에서 뺀다(I08 의 인기도 쪽 처리와 같은 취지).
"""

from __future__ import annotations

from pathlib import Path

import duckdb


def track_stats(con: duckdb.DuckDBPyConnection, events: Path, user_stats: Path, *, min_users: int,
                min_dur_obs: int, max_spread: float, dur_range: tuple[int, int]) -> None:
    lo, hi = dur_range
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE trk AS
        WITH e AS (
            SELECT e.track_key, e.artist_key, e.user_id, e.track_name_orig, e.artist_name_orig,
                   e.track_mbid_orig, e.duration_ms
            FROM read_parquet('{events.as_posix()}') e
            JOIN read_parquet('{user_stats.as_posix()}') u USING (user_id)
            WHERE NOT u.flag_abnormal_rate
        )
        SELECT track_key, any_value(artist_key) AS artist_key,
               mode(track_name_orig) AS title, mode(artist_name_orig) AS artist_name,
               mode(track_mbid_orig) AS recording_mbid,
               count(*) AS n_listens, count(DISTINCT user_id) AS n_users,
               count(duration_ms) FILTER (WHERE duration_ms BETWEEN {lo * 1000} AND {hi * 1000}) AS n_dur,
               median(duration_ms) FILTER (WHERE duration_ms BETWEEN {lo * 1000} AND {hi * 1000}) AS dur_med,
               quantile_cont(duration_ms, 0.75) FILTER (WHERE duration_ms BETWEEN {lo * 1000} AND {hi * 1000})
                 - quantile_cont(duration_ms, 0.25) FILTER (WHERE duration_ms BETWEEN {lo * 1000} AND {hi * 1000}) AS dur_iqr
        FROM e GROUP BY track_key
        HAVING count(DISTINCT user_id) >= {min_users}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE trk2 AS
        SELECT *, CASE WHEN n_dur >= {min_dur_obs} AND dur_iqr <= {max_spread} * dur_med
                       THEN round(dur_med / 1000.0, 1) END AS duration_sec,
               CASE WHEN n_dur = 0 THEN 'no_duration'
                    WHEN n_dur < {min_dur_obs} THEN 'too_few_duration_obs'
                    WHEN dur_iqr > {max_spread} * dur_med THEN 'duration_inconsistent'
                    ELSE 'ok' END AS duration_status
        FROM trk
    """)
