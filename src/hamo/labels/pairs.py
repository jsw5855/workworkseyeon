"""W2: (user, artist) 신규 발견 쌍, 지속성 라벨, 분할.

정의 (로드맵 §3.4, configs/default.yaml label 섹션, 모두 PROPOSED):
- 일자는 UTC day 정수(1970-01-01 기준 일수). 창은 양끝 포함.
- t0 = 사용자가 해당 아티스트를 처음 들은 날 (데이터 전체 기준).
- 후보 쌍: t0 가 [데이터 첫날 + pre, 데이터 마지막 날 - predict_end] 안에 있는 쌍.
  즉 사전 관측 pre 일과 예측창 끝까지 데이터가 존재한다.
- 초기 관찰: t0+0 ~ t0+early_end, 예측창: t0+predict_start ~ t0+predict_end.
- Y = 1: 예측창에서 대상 아티스트를 들은 서로 다른 날 수 >= min_days.
- UNKNOWN_PRE: 사용자 첫 기록이 t0-pre 보다 늦거나 사전 pre 일 활동일 < min_prior_active
  (처음 들은 것인지 확신할 관측 부족).
- UNKNOWN_POST: 예측창 동안 사용자 활동일 < min_predict_active (Y=0 을 관측할 기회 부족).
  이 조건은 미래 관측을 이용한 표본 선정이므로, 결과는 '활동을 유지한 사용자'에 한정된다.

as-of 피처는 모두 t0+early_end 이전 정보만 쓴다. asof_pop 은 t0 보다 이른 날 이 아티스트를 처음 들은
사용자 수(전체 사용자의 과거 기록, 관측 시점에 알 수 있는 정보)다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path

import duckdb

EPOCH = date(1970, 1, 1)


@dataclass(frozen=True)
class LabelSpec:
    pre_days: int = 180
    early_end: int = 6
    predict_start: int = 31
    predict_end: int = 120
    min_days: int = 2
    min_prior_active: int = 10
    min_predict_active: int = 10

    @classmethod
    def from_config(cls, cfg: dict) -> "LabelSpec":
        lab = cfg["label"]
        return cls(
            pre_days=lab["pre_observation_days"],
            early_end=lab["early_window_days"][1],
            predict_start=lab["predict_window_days"][0],
            predict_end=lab["predict_window_days"][1],
            min_days=lab["min_distinct_days_positive"],
            min_prior_active=lab["min_prior_active_days"],
            min_predict_active=lab["min_predict_active_days"],
        )


def day_index(d: date | str) -> int:
    if isinstance(d, str):
        d = date.fromisoformat(d)
    return (d - EPOCH).days


def user_split(user_id: str, fractions: dict[str, float], salt: str = "hamo-v1") -> str:
    """md5(salt:user_id) 기반 결정적 사용자 배정."""
    h = int(hashlib.md5(f"{salt}:{user_id}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name in ("train", "valid", "test"):
        acc += fractions[name]
        if h < acc:
            return name
    return "test"


def build_pairs(
    con: duckdb.DuckDBPyConnection,
    events_path: Path,
    out_dir: Path,
    spec: LabelSpec,
    *,
    last_day: date | str,
    user_stats_path: Path | None = None,
    overwrite: bool = False,
) -> dict:
    """events.parquet -> pairs.parquet (후보 쌍 전체: 라벨, 상태, 피처). 반환: 요약 dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "pairs.parquet"
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} 이미 존재 (overwrite=False)")
    s = spec
    ev = events_path.as_posix()
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ud AS
        SELECT user_id, artist_key, datediff('day', DATE '1970-01-01', day_utc)::INT AS d, count(*)::INT AS n
        FROM read_parquet('{ev}') GROUP BY ALL
    """)
    d_first = con.execute("SELECT min(d) FROM ud").fetchone()[0]
    d_last = day_index(last_day)
    t0_min, t0_max = d_first + s.pre_days, d_last - s.predict_end
    if t0_min > t0_max:
        raise ValueError("데이터 기간이 사전 관측 + 예측창보다 짧음")

    con.execute("""
        CREATE OR REPLACE TEMP TABLE fst AS
        SELECT user_id, artist_key, min(d) AS t0 FROM ud GROUP BY ALL;
        CREATE OR REPLACE TEMP TABLE uday AS
        SELECT user_id, d FROM ud GROUP BY ALL;
        CREATE OR REPLACE TEMP TABLE ufirst AS
        SELECT user_id, min(d) AS first_d FROM uday GROUP BY ALL;
        CREATE OR REPLACE TEMP TABLE newc AS
        SELECT user_id, t0 AS d, count(*)::INT AS c FROM fst GROUP BY ALL;
    """)
    # 사용자 × 날짜 누적 활동일·누적 신규 아티스트 (구간 합 = 누적 차)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cal AS
        SELECT u.user_id, r.d,
               sum(CASE WHEN a.d IS NULL THEN 0 ELSE 1 END) OVER w AS cum_act,
               sum(coalesce(nc.c, 0)) OVER w AS cum_new
        FROM ufirst u
        CROSS JOIN (SELECT range::INT AS d FROM range({d_first}, {d_last + 1})) r
        LEFT JOIN uday a ON a.user_id = u.user_id AND a.d = r.d
        LEFT JOIN newc nc ON nc.user_id = u.user_id AND nc.d = r.d
        WINDOW w AS (PARTITION BY u.user_id ORDER BY r.d ROWS UNBOUNDED PRECEDING)
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cand AS
        SELECT * FROM (
            SELECT user_id, artist_key, t0,
                   count(*) OVER (PARTITION BY artist_key ORDER BY t0
                                  RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS asof_pop
            FROM fst
        ) WHERE t0 BETWEEN {t0_min} AND {t0_max}
    """)
    e, p0, p1 = s.early_end, s.predict_start, s.predict_end
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE win AS
        SELECT c.user_id, c.artist_key,
               coalesce(sum(u.n) FILTER (WHERE u.d - c.t0 BETWEEN 0 AND {e}), 0)::INT AS init_listens,
               count(*) FILTER (WHERE u.d - c.t0 BETWEEN 0 AND {e})::INT AS init_days,
               coalesce(sum(u.n) FILTER (WHERE u.d = c.t0), 0)::INT AS day0_listens,
               count(*) FILTER (WHERE u.d - c.t0 BETWEEN {p0} AND 90)::INT AS pred_days_90,
               count(*) FILTER (WHERE u.d - c.t0 BETWEEN {p0} AND {p1})::INT AS pred_days
        FROM cand c
        JOIN ud u ON u.user_id = c.user_id AND u.artist_key = c.artist_key
                 AND u.d BETWEEN c.t0 AND c.t0 + {p1}
        GROUP BY ALL
    """)
    ab_join = ""
    ab_col = "FALSE AS flag_abnormal"
    if user_stats_path is not None:
        ab_join = f"LEFT JOIN read_parquet('{user_stats_path.as_posix()}') us ON us.user_id = c.user_id"
        ab_col = "coalesce(us.flag_abnormal_rate, FALSE) AS flag_abnormal"

    def cum(alias: str, col: str) -> str:
        return f"coalesce({alias}.{col}, 0)"

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pairs AS
        SELECT c.user_id, c.artist_key,
               DATE '1970-01-01' + c.t0 AS t0,
               DATE '1970-01-01' + (c.t0 + {e} + 1) AS as_of,
               DATE '1970-01-01' + (c.t0 + {e}) AS observation_end,
               DATE '1970-01-01' + (c.t0 + {p1}) AS label_end,
               c.t0 AS t0_d,
               w.init_listens, w.init_days, w.day0_listens, w.pred_days_90, w.pred_days,
               c.asof_pop,
               {cum('b1', 'cum_act')} - {cum('b181', 'cum_act')} AS prior_active_180,
               {cum('b1', 'cum_act')} - {cum('b91', 'cum_act')} AS prior_active_90,
               {cum('b1', 'cum_new')} - {cum('b91', 'cum_new')} AS prior_new_90,
               {cum('f120', 'cum_act')} - {cum('f30', 'cum_act')} AS pred_active,
               {cum('f90', 'cum_act')} - {cum('f30', 'cum_act')} AS pred_active_90,
               uf.first_d,
               {ab_col}
        FROM cand c
        JOIN win w USING (user_id, artist_key)
        JOIN ufirst uf ON uf.user_id = c.user_id
        LEFT JOIN cal b1 ON b1.user_id = c.user_id AND b1.d = c.t0 - 1
        LEFT JOIN cal b91 ON b91.user_id = c.user_id AND b91.d = c.t0 - 91
        LEFT JOIN cal b181 ON b181.user_id = c.user_id AND b181.d = c.t0 - {s.pre_days + 1}
        LEFT JOIN cal f30 ON f30.user_id = c.user_id AND f30.d = c.t0 + {p0 - 1}
        LEFT JOIN cal f90 ON f90.user_id = c.user_id AND f90.d = c.t0 + 90
        LEFT JOIN cal f120 ON f120.user_id = c.user_id AND f120.d = c.t0 + {p1}
        {ab_join}
    """)
    con.execute(f"""
        COPY (
            SELECT * EXCLUDE (t0_d, first_d),
                   CASE WHEN first_d > t0_d - {s.pre_days} OR prior_active_180 < {s.min_prior_active}
                            THEN 'UNKNOWN_PRE'
                        WHEN pred_active < {s.min_predict_active} THEN 'UNKNOWN_POST'
                        ELSE 'LABELED' END AS status,
                   CASE WHEN first_d > t0_d - {s.pre_days} THEN 'user_observed_lt_pre_days'
                        WHEN prior_active_180 < {s.min_prior_active} THEN 'prior_active_lt_min'
                        WHEN pred_active < {s.min_predict_active} THEN 'predict_active_lt_min'
                        ELSE NULL END AS reason,
                   CASE WHEN first_d > t0_d - {s.pre_days} OR prior_active_180 < {s.min_prior_active}
                             OR pred_active < {s.min_predict_active} THEN NULL
                        ELSE (pred_days >= {s.min_days})::INT END AS y
            FROM pairs ORDER BY user_id, artist_key
        ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    summ = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE status='LABELED'),
               count(*) FILTER (WHERE status='UNKNOWN_PRE'), count(*) FILTER (WHERE status='UNKNOWN_POST'),
               avg(y), count(DISTINCT user_id) FILTER (WHERE status='LABELED'),
               count(DISTINCT artist_key) FILTER (WHERE status='LABELED')
        FROM read_parquet('{out.as_posix()}')
    """).fetchone()
    return {
        "spec": asdict(spec),
        "t0_min": str(EPOCH + timedelta(days=t0_min)),
        "t0_max": str(EPOCH + timedelta(days=t0_max)),
        "candidates": summ[0], "labeled": summ[1], "unknown_pre": summ[2], "unknown_post": summ[3],
        "positive_rate": summ[4], "labeled_users": summ[5], "labeled_artists": summ[6],
    }


def build_splits(
    con: duckdb.DuckDBPyConnection,
    pairs_path: Path,
    out_dir: Path,
    *,
    cutoff: date | str,
    fractions: dict[str, float],
    scheme: str = "user_time_v1",
    version: str = "1",
    overwrite: bool = False,
) -> dict:
    """사용자 홀드아웃 + 시간 cutoff. train = train 사용자 & label_end < cutoff,
    valid/test = 해당 사용자 & t0 >= cutoff, 그 외 unused (purge 구간 포함)."""
    out = out_dir / "splits.parquet"
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} 이미 존재 (overwrite=False)")
    users = [r[0] for r in con.execute(f"SELECT DISTINCT user_id FROM read_parquet('{pairs_path.as_posix()}')").fetchall()]
    con.execute("CREATE OR REPLACE TEMP TABLE usplit (user_id VARCHAR, ugroup VARCHAR)")
    con.executemany("INSERT INTO usplit VALUES (?, ?)", [(u, user_split(u, fractions)) for u in users])
    cut = date.fromisoformat(cutoff) if isinstance(cutoff, str) else cutoff
    con.execute(f"""
        COPY (
            SELECT p.user_id, p.artist_key,
                   CASE WHEN g.ugroup = 'train' AND p.label_end < DATE '{cut}' THEN 'train'
                        WHEN g.ugroup IN ('valid', 'test') AND p.t0 >= DATE '{cut}' THEN g.ugroup
                        ELSE 'unused' END AS split,
                   DATE '{cut}' AS cutoff, '{scheme}' AS split_scheme, '{version}' AS split_version,
                   g.ugroup AS user_group
            FROM read_parquet('{pairs_path.as_posix()}') p JOIN usplit g USING (user_id)
            ORDER BY p.user_id, p.artist_key
        ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    rows = con.execute(f"""
        SELECT s.split, count(*), count(*) FILTER (WHERE p.status='LABELED'), count(DISTINCT s.user_id)
        FROM read_parquet('{out.as_posix()}') s
        JOIN read_parquet('{pairs_path.as_posix()}') p USING (user_id, artist_key)
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    return {"cutoff": str(cut), "fractions": fractions,
            "by_split": {r[0]: {"pairs": r[1], "labeled": r[2], "users": r[3]} for r in rows}}


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
