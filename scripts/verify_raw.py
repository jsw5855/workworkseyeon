"""W0/W1: Last.fm-1K 원본 무결성 확인 + manifest 기록.

원본은 Zenodo(https://doi.org/10.5281/zenodo.6090214)에서 직접 받아 data/raw/ 에 둔다 (약 673MB 압축, 비상업·인용 조건).
사용:  uv run python scripts/verify_raw.py <TSV 경로> [압축파일 경로]
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamo.config import PROJECT_ROOT, load_config  # noqa: E402


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def count_lines(path: Path) -> tuple[int, int]:
    """(전체 줄 수, 6열이 아닌 줄 수)"""
    total = bad = 0
    with path.open("rb") as f:
        for line in f:
            total += 1
            if line.rstrip(b"\r\n").count(b"\t") != 5:
                bad += 1
    return total, bad


def main(tsv: str, archive: str | None = None) -> int:
    cfg = load_config()["data"]
    p = Path(tsv)
    digest = md5sum(p)
    total, bad = count_lines(p)
    manifest = {}
    if archive:
        a = Path(archive)
        a_md5 = md5sum(a)
        manifest.update({
            "archive": a.name,
            "archive_bytes": a.stat().st_size,
            "archive_md5": a_md5,
            "archive_md5_expected": cfg["archive_md5"],
            "archive_md5_match": a_md5 == cfg["archive_md5"],
        })
    manifest |= {
        "file": p.name,
        "bytes": p.stat().st_size,
        "md5": digest,
        "md5_expected": cfg["provider_md5"],
        "md5_match": digest == cfg["provider_md5"],
        "lines": total,
        "lines_expected": cfg["expected_rows"],
        "non_6col_lines": bad,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out = PROJECT_ROOT / "data" / "raw_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    ok = manifest["md5_match"] and manifest.get("archive_md5_match", True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
