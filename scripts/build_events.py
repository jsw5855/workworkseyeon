"""W1 실행: 원본 → data/processed/<dataset>/ (events, artist_mapping, artists, user_stats, excluded, quality_report).

사용:
  uv run python scripts/build_events.py lastfm1k
  uv run python scripts/build_events.py listenbrainz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamo.config import PROJECT_ROOT  # noqa: E402
from hamo.data import events  # noqa: E402

DATASETS = {
    "lastfm1k": dict(
        stage=lambda con: events.stage_lastfm(
            con, PROJECT_ROOT / "data/raw/lastfm-dataset-1K/userid-timestamp-artid-artname-traid-traname.tsv"),
        ts_max_exclusive="2009-05-06",   # 제공자 기록: 2009-05-05 까지
    ),
    "listenbrainz": dict(
        stage=lambda con: events.stage_listenbrainz(con, PROJECT_ROOT / "data/interim/listenbrainz_2023_2025"),
        ts_max_exclusive="2026-01-01",   # 추출 창 [2023-01-01, 2026-01-01)
    ),
}


def main(name: str) -> int:
    spec = DATASETS[name]
    out = PROJECT_ROOT / "data/processed" / name
    con = events.connect(PROJECT_ROOT / "data/interim/duckdb_tmp")
    spec["stage"](con)
    rep = events.build(con, name, out, spec["ts_max_exclusive"])
    print(json.dumps({k: rep[k] for k in ("rows_input", "excluded_by_reason", "exact_duplicates_removed",
                                          "events", "mapping_rows", "users_flag_abnormal_rate", "elapsed_sec")},
                     indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
