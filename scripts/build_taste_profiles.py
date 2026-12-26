"""3차: 기간별(30/90/180일)·감쇠(반감기 30/90/180일) 취향 프로필과 사용자별 신뢰도 정보 생성 (ListenBrainz).

    uv run python scripts/build_taste_profiles.py                   # eval(2025-01-01)·demo(2026-01-01) 둘 다
    uv run python scripts/build_taste_profiles.py --as-of 2025-01-01

입력 (run_w4 와 같은 경로):
  data/processed/listenbrainz/events.parquet   (user_id, artist_key, day_utc 열 사용; day_utc = UTC 날짜)
  data/processed/w3/tag_vocab.parquet, artist_tag_vectors.parquet
출력 (새 파일 — 기존 profiles.parquet 는 건드리지 않는다):
  data/processed/listenbrainz/profiles_recent.parquet              (user_id, as_of, profile_kind 당 한 행)
  data/processed/listenbrainz/profiles_reliability.parquet         (user_id, as_of 당 한 행, reliability_json)
  artifacts/taste_profiles/build.json                              (as_of·날짜 경계 정책·요약)
식·경계: hamo.models.taste_profiles 문서 참고 (UTC day, as_of 미포함, recent_W = day ∈ [as_of−W, as_of)).
입력이 없으면 종료 코드 2 와 메시지로 끝난다. 출력 파일이 이미 있으면 --overwrite 없이는 덮어쓰지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamo.config import PROJECT_ROOT  # noqa: E402
from hamo.models import taste  # noqa: E402
from hamo.models import taste_profiles as tp  # noqa: E402

DS = PROJECT_ROOT / "data" / "processed" / "listenbrainz"
W3 = PROJECT_ROOT / "data" / "processed" / "w3"
EVAL_ASOF = "2025-01-01"
DEMO_ASOF = "2026-01-01"
PROTECTED = {"profiles.parquet"}   # 기존 W4 산출물 — 절대 덮어쓰지 않음


def check_inputs(events: Path, w3: Path) -> list[str]:
    need = [events, w3 / "tag_vocab.parquet", w3 / "artist_tag_vectors.parquet"]
    return [str(p) for p in need if not p.exists()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--as-of", action="append", help="기준 시점 YYYY-MM-DD (미포함, UTC). 여러 번 가능")
    ap.add_argument("--events", type=Path, default=DS / "events.parquet")
    ap.add_argument("--w3", type=Path, default=W3)
    ap.add_argument("--out", type=Path, default=DS / "profiles_recent.parquet")
    ap.add_argument("--out-reliability", type=Path, default=DS / "profiles_reliability.parquet")
    ap.add_argument("--meta", type=Path, default=PROJECT_ROOT / "artifacts" / "taste_profiles" / "build.json")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    as_ofs = a.as_of or [EVAL_ASOF, DEMO_ASOF]

    missing = check_inputs(a.events, a.w3)
    if missing:
        print("입력 파일 없음 — 프로필을 만들 수 없습니다 (실데이터가 필요, 합성 값으로 대신하지 않음):", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 2
    for p in (a.out, a.out_reliability):
        if p.name in PROTECTED:
            print(f"{p}: 기존 W4 산출물 이름이라 쓰지 않습니다. 다른 --out 을 지정하세요.", file=sys.stderr)
            return 2
        if p.exists() and not a.overwrite:
            print(f"{p} 이미 존재. 덮어쓰려면 --overwrite", file=sys.stderr)
            return 2

    from hamo.data.events import connect  # duckdb 연결은 입력 확인 후에만
    t = time.time()
    con = connect(PROJECT_ROOT / "data" / "interim" / "duckdb_tmp")
    vocab = list(pd.read_parquet(a.w3 / "tag_vocab.parquet", columns=["tag"]).tag)
    vec = pd.read_parquet(a.w3 / "artist_tag_vectors.parquet")
    vver = str(vec.version.iloc[0])
    amat, arow = taste.artist_matrix(vec, vocab)

    vec_frames, rel_frames = [], []
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "day_policy": tp.DAY_POLICY,
               "time_zone": "UTC (day_utc, 시간대 변환 없음)", "as_of_exclusive": True,
               "windows_days": list(tp.WINDOWS), "half_lives_days": list(tp.HALF_LIVES),
               "formula": "L2norm(Σ_a log1p(g_ua)·v_a); g = 기간 내 청취 날 수 또는 Σ_day 2^(−Δ/h)",
               "coverage_note": tp.COVERAGE_NOTE, "tag_vocab_version": vver, "runs": {}}
    for as_of in as_ofs:
        agg = tp.aggregate_user_artist_sql(con, a.events, as_of)
        pset = tp.build_profile_set(agg, amat, arow, as_of=as_of)
        prefix = f"taste_{as_of}_v3"
        vec_frames.append(tp.profile_rows(pset, vver, prefix))
        rel_frames.append(tp.reliability_rows(pset, prefix))
        summary["runs"][as_of] = {
            "users": len(pset.users),
            "future_rows_ignored": tp.count_future_rows_sql(con, a.events, as_of),
            "with_profile": {k: int(pset.has[k].sum()) for k in pset.kinds},
        }
    prof = pd.concat(vec_frames, ignore_index=True)
    schema = pa.schema([("user_id", pa.string()), ("as_of", pa.string()), ("profile_kind", pa.string()),
                        ("evidence_artist_days", pa.float64()), ("tag_vocab_version", pa.string()),
                        ("profile_vec", pa.list_(pa.float32())), ("profile_version", pa.string())])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(prof, schema=schema, preserve_index=False), a.out, compression="zstd")
    rel = pd.concat(rel_frames, ignore_index=True)
    rel.to_parquet(a.out_reliability, index=False, compression="zstd")
    summary["outputs"] = [str(a.out), str(a.out_reliability)]
    summary["elapsed_sec"] = round(time.time() - t, 1)
    a.meta.parent.mkdir(parents=True, exist_ok=True)
    a.meta.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
