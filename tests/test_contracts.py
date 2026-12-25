"""W0 계약 테스트. 합성 fixture만 사용 — 실제 데이터 결과 아님."""

import json

import pandas as pd
import pytest
from pydantic import ValidationError

from hamo.config import load_config
from hamo.contracts import CONTRACTS, validate_frame
from hamo.schemas import ParsedRequest, RankedCandidate
from hamo.trace import Tracer


def test_config_loads_and_is_proposed():
    cfg = load_config()
    assert cfg["config_version"]
    for section in ("data", "label", "prior", "personal", "ranking", "playlist", "agent"):
        assert cfg[section]["status"] == "PROPOSED"


def _prior_df(**over):
    row = dict(artist_key="a1", n_valid=10, k_sustained=3, global_mu=0.2, alpha=20,
               S_a=(3 + 20 * 0.2) / (10 + 20), prior_status="observed", as_of="2009-01-01", version="v0")
    row.update(over)
    return pd.DataFrame([row])


def test_valid_frame_passes():
    assert validate_frame(_prior_df(), "artist_prior").ok


def test_missing_column_fails():
    rep = validate_frame(_prior_df().drop(columns=["S_a"]), "artist_prior")
    assert not rep.ok and "S_a" in rep.errors[0]


def test_null_in_non_nullable_fails():
    assert not validate_frame(_prior_df(S_a=None), "artist_prior").ok


def test_nullable_allows_null_label():
    df = pd.DataFrame([dict(user_id="u1", artist_key="a1", t0="2008-01-01", as_of="2008-01-08",
                            observation_end="2008-01-07", label_end="2008-04-30", y=None,
                            status="censored", reason="insufficient_observation")])
    assert validate_frame(df, "pairs").ok


def test_duplicate_key_fails():
    df = pd.concat([_prior_df(), _prior_df()])
    assert not validate_frame(df, "artist_prior").ok


def test_every_contract_has_required_columns():
    for c in CONTRACTS.values():
        assert c.required and c.nullable <= set(c.required)


def test_parsed_request_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        ParsedRequest(intent="recommend", track_ids=["x"])  # LLM이 ID를 만들 수 없음


def test_ranked_candidate_allows_null_personal_score():
    rc = RankedCandidate(track_key="t", artist_key="a", S_raw=0.2, P_raw=None, M_raw=None,
                         S_norm=0.5, P_norm=None, w=0.0, R=0.5,
                         prior_support={"n": 0, "k": 0, "status": "unobserved"})
    assert rc.P_raw is None


def test_tracer_writes_jsonl_and_blocks_secrets(tmp_path):
    t = Tracer(tmp_path / "trace.jsonl", request_id="r1")
    t.log("search", output_count=3)
    rec = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip())
    assert rec["request_id"] == "r1" and rec["stage"] == "search"
    with pytest.raises(ValueError):
        t.log("bad", api_key="sk-...")
