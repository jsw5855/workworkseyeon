"""ListenBrainz listens 덤프(.tar.zst, 앞부분만 받은 잘린 파일 허용)에서 기간 내 청취만 뽑아 parquet로 저장.

덤프는 사용자 단위로 묶여 있다(한 사용자의 기록이 연속, 시간 역순). 파일이 중간에 잘리면 마지막 사용자의
기록이 불완전하므로 그 사용자는 통째로 버린다 → 저장된 사용자는 모두 '기간 내 기록이 완전한' 사용자.

- 기간: [start, end) UTC, half-open
- user_name(공개 사용자명)은 저장하지 않는다.
- 사용:  uv run python scripts/extract_listenbrainz.py <dump.tar.zst> <out_dir> [--start 2023-01-01] [--end 2026-01-01]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

TS_RE = re.compile(rb'"timestamp":\s*(\d+)')
UID_RE = re.compile(rb'"user_id":\s*(\d+)')

SCHEMA = pa.schema([
    ("user_id", pa.int64()),
    ("ts", pa.int64()),                 # unix seconds, UTC
    ("artist_name", pa.string()),
    ("track_name", pa.string()),
    ("release_name", pa.string()),
    ("recording_msid", pa.string()),
    ("recording_mbid", pa.string()),
    ("artist_mbids", pa.list_(pa.string())),
    ("isrc", pa.string()),
    ("spotify_id", pa.string()),
    ("duration_ms", pa.int64()),
    ("music_service", pa.string()),
    ("submission_client", pa.string()),
])


def to_epoch(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def _str(x):
    return x if isinstance(x, str) and x else None


def to_row(d: dict) -> dict:
    tm = d.get("track_metadata") or {}
    ai = tm.get("additional_info") or {}
    dur = ai.get("duration_ms")
    if dur is None and isinstance(ai.get("duration"), (int, float)):
        dur = int(ai["duration"] * 1000)
    mbids = ai.get("artist_mbids")
    return {
        "user_id": int(d["user_id"]),
        "ts": int(d["timestamp"]),
        "artist_name": _str(tm.get("artist_name")),
        "track_name": _str(tm.get("track_name")),
        "release_name": _str(tm.get("release_name")),
        "recording_msid": _str(d.get("recording_msid")),
        "recording_mbid": _str(ai.get("recording_mbid")),
        "artist_mbids": [m for m in mbids if isinstance(m, str)] if isinstance(mbids, list) else None,
        "isrc": _str(ai.get("isrc")),
        "spotify_id": _str(ai.get("spotify_id")),
        "duration_ms": int(dur) if isinstance(dur, (int, float)) and dur > 0 else None,
        "music_service": _str(ai.get("music_service") or ai.get("music_service_name")),
        "submission_client": _str(ai.get("submission_client")),
    }


class PartWriter:
    def __init__(self, out_dir: Path, rows_per_part: int = 2_000_000):
        self.out_dir, self.rows_per_part = out_dir, rows_per_part
        self.buf: list[dict] = []
        self.parts = 0

    def add(self, rows: list[dict]):
        self.buf.extend(rows)
        if len(self.buf) >= self.rows_per_part:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        pq.write_table(pa.Table.from_pylist(self.buf, schema=SCHEMA),
                       self.out_dir / f"part-{self.parts:05d}.parquet", compression="zstd")
        self.parts += 1
        self.buf = []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out_dir")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2026-01-01")
    args = ap.parse_args()

    lo, hi = to_epoch(args.start), to_epoch(args.end)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("part-*.parquet")):
        print(f"{out} 에 기존 산출물이 있습니다. 덮어쓰지 않습니다.", file=sys.stderr)
        return 2

    writer = PartWriter(out)
    st = collections.Counter()
    services = collections.Counter()
    seen_users: set[int] = set()
    users_in_range: set[int] = set()
    cur_uid: int | None = None
    cur_rows: list[dict] = []
    ts_min, ts_max = None, None
    truncated = False
    truncation_error = None
    t0 = time.time()

    def finish_user():
        nonlocal ts_min, ts_max
        st["users_complete"] += 1
        if cur_rows:
            users_in_range.add(cur_uid)
            st["rows_kept"] += len(cur_rows)
            for r in cur_rows:
                services[r["music_service"] or "(none)"] += 1
                ts_min = r["ts"] if ts_min is None else min(ts_min, r["ts"])
                ts_max = r["ts"] if ts_max is None else max(ts_max, r["ts"])
            writer.add(cur_rows)

    with open(args.dump, "rb") as fh:
        reader = zstandard.ZstdDecompressor().stream_reader(fh, read_size=1 << 20)
        try:
            tar = tarfile.open(fileobj=reader, mode="r|")
            for member in tar:
                if not member.name.endswith(".listens"):
                    continue
                st["listens_files"] += 1
                f = tar.extractfile(member)
                for line in f:
                    st["rows_scanned"] += 1
                    mu = UID_RE.search(line)
                    mt = TS_RE.search(line)
                    if not (mu and mt):
                        st["rows_unparsable"] += 1
                        continue
                    uid, ts = int(mu.group(1)), int(mt.group(1))
                    if uid != cur_uid:
                        if cur_uid is not None:
                            finish_user()
                        if uid in seen_users:
                            st["user_noncontiguous"] += 1
                        seen_users.add(uid)
                        cur_uid, cur_rows = uid, []
                    if lo <= ts < hi:
                        try:
                            cur_rows.append(to_row(json.loads(line)))
                        except (ValueError, KeyError, TypeError):
                            st["rows_json_error"] += 1
                    if st["rows_scanned"] % 10_000_000 == 0:
                        print(f"  scanned {st['rows_scanned']:,} kept {st['rows_kept']:,} "
                              f"users {len(seen_users):,} {time.time()-t0:.0f}s", flush=True)
        except (tarfile.ReadError, zstandard.ZstdError, EOFError, OSError) as e:
            truncated = True
            truncation_error = f"{type(e).__name__}: {e}"

    if cur_uid is not None:
        if truncated:
            st["dropped_truncated_user_rows"] = len(cur_rows)
            st["dropped_truncated_user"] = 1
        else:
            finish_user()
    writer.flush()

    manifest = {
        "source": "ListenBrainz listens full dump (CC0 1.0)",
        "dump_file": Path(args.dump).name,
        "dump_bytes": Path(args.dump).stat().st_size,
        "window_utc": [args.start, args.end],
        "window_semantics": "half-open [start, end)",
        "truncated_input": truncated,
        "truncation_error": truncation_error,
        "counts": dict(st),
        "users_seen": len(seen_users),
        "users_with_rows_in_window": len(users_in_range),
        "kept_ts_range_utc": [
            datetime.fromtimestamp(ts_min, timezone.utc).isoformat() if ts_min else None,
            datetime.fromtimestamp(ts_max, timezone.utc).isoformat() if ts_max else None,
        ],
        "music_service_top": services.most_common(15),
        "parts": writer.parts,
        "dropped_fields": ["user_name", "other additional_info"],
        "elapsed_sec": round(time.time() - t0, 1),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    # _ 접두사: pyarrow dataset 읽기에서 자동 제외
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
