"""Recommendation Trace (로드맵 §5.3). 실행별 단계·근거·제약·버전·오류를 JSONL로 남긴다.

원본 전체 이력, 개인식별정보, secret은 기록하지 않는다.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORBIDDEN_KEYS = {"api_key", "ANTHROPIC_API_KEY", "LASTFM_API_KEY", "raw_history", "password"}


class Tracer:
    def __init__(self, out_path: str | Path, request_id: str | None = None):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.request_id = request_id or uuid.uuid4().hex[:12]
        self._t0 = time.perf_counter()

    def log(self, stage: str, **fields: Any) -> dict:
        bad = FORBIDDEN_KEYS & fields.keys()
        if bad:
            raise ValueError(f"trace에 금지 필드: {sorted(bad)}")
        rec = {
            "request_id": self.request_id,
            "stage": stage,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": round((time.perf_counter() - self._t0) * 1000, 2),
            **fields,
        }
        with self.out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec
