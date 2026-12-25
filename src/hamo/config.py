"""설정 로더. 버전 관리되는 YAML을 읽어 dict로 반환한다."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else DEFAULT_CONFIG
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "config_version" not in cfg:
        raise ValueError(f"{p}: config_version 누락")
    return cfg
