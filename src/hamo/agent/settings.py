"""에이전트 설정: configs/default.yaml(공용, 수정 금지 대상) + configs/agent.yaml(에이전트 전용)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from hamo.config import PROJECT_ROOT, load_config

AGENT_CONFIG = PROJECT_ROOT / "configs" / "agent.yaml"


def load_agent_settings(default_path: str | Path | None = None, agent_path: str | Path | None = None) -> dict[str, Any]:
    base = load_config(default_path)
    with Path(agent_path or AGENT_CONFIG).open(encoding="utf-8") as f:
        agent = yaml.safe_load(f)
    if "agent_config_version" not in agent:
        raise ValueError("agent.yaml: agent_config_version 누락")
    return {
        "config_version": f"{base['config_version']}+agent:{agent['agent_config_version']}",
        "tolerance_sec": int(base["playlist"]["duration_tolerance_sec"]),
        "novelty_default": float(base["playlist"]["novelty_default"]),
        "parse_retry": int(base["agent"]["parse_retry"]),
        "max_llm_calls": int(base["agent"]["max_llm_calls_per_request"]),
        "timeout_sec": float(base["agent"]["timeout_sec"]),
        "min_support_display": int(base["prior"]["min_support_display"]),
        **{k: agent[k] for k in ("llm", "data", "defaults", "personal", "ranking", "candidates", "playlist",
                                 "explain", "context_moods", "mood_words")},
        "agents": agent.get("agents", {}),
        "assistant": agent.get("assistant", {}),
    }
