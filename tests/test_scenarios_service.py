"""scripts/run_agent_scenarios.py 의 목적 준수 검사·결과 분류 테스트 (SYNTH, 실제 API 호출 없음).

목적 준수 검사는 기계적 검사이며 취향 정확도 지표가 아니다.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_agent_scenarios as ras  # noqa: E402


def _runner(tmp_path):
    return ras.Runner(tmp_path)


def test_synth_scenario_runs_and_checks(tmp_path):
    r = _runner(tmp_path)
    sc = ras.Scenario("t", "SYNTH", "syn:normal", "synth", "u_rich", ["비 오는 퇴근길 30분", "왜 이 곡들이야?"],
                      [ras.PLAY_OR_UNMET, ras.PLAY_OR_UNMET])
    rows = r.run_scenario(sc, {})
    assert [x["outcome"] for x in rows if x["outcome"] == "crash"] == []
    assert all(x["pass"] for x in rows)
    assert rows[0]["c_not_in_catalog"] == 0 and rows[0]["c_duplicate_tracks"] == 0
    assert rows[0]["c_explanation_lists_only_playlist"] is True
    assert rows[0]["sec"] > 0
    assert r.stage_ms and "total_ms" in r.stage_ms[0]


def test_compliance_detects_violation_and_duplicates(tmp_path):
    r = _runner(tmp_path)
    ds, s = r.ds("synth")
    c = ras.ConciergeAgent(ds, s, None, tmp_path / "t.jsonl", root=tmp_path, role_clients={})
    sess = c.start("u_rich")
    resp = c.handle("비 오는 퇴근길 30분", sess).response
    idx = ras.CatalogIndex(ds.catalog())
    first = resp.tracks[0]
    bad = resp.model_copy(update={"tracks": resp.tracks + [first],
                                  "spec": resp.spec.model_copy(update={"exclude_artist_keys": [first.artist_key]})})
    out = ras.check_compliance(bad, idx, {})
    assert out["exclusion_violations"] >= 2 and out["duplicate_tracks"] == 1
    assert out["track_list_matches_playlist"] is False
    flags = ras.compliance_flags(out, bad.spec)
    assert {"exclusion_violation", "duplicate_track", "tracklist_mismatch"} <= set(flags)


def test_unhandled_exception_is_classified_crash_not_success(tmp_path):
    r = _runner(tmp_path)
    sc = ras.Scenario("bad", "SYNTH", "syn", "synth:no_duration", "u_rich", ["비 오는 퇴근길 30분"], [{"unmet", "failed"}])
    rows = r.run_scenario(sc, {})
    assert rows[0]["outcome"] in {"unmet", "failed"}          # 곡 0개를 성공으로 보고하지 않음
    assert "c_n_tracks" not in rows[0]
    assert ras.classify(None, True) == "crash"


def test_mock_llm_failure_is_fallback(tmp_path):
    r = _runner(tmp_path)
    sc = ras.Scenario("m", "SYNTH+MOCK_LLM", "syn", "synth", "u_rich", ["비 오는 퇴근길 30분"], [{"fallback"}], llm="mock_fail")
    row = r.run_scenario(sc, {})[0]
    assert row["outcome"] == "fallback" and row["parse_source"] == "rule_fallback"
    assert "llm_unavailable:connection" in row["fallbacks"]
