"""멀티턴 REAL_DEMO 통합: 실제 ListenBrainz 부분집합(demo/data)으로 ConciergeAgent.handle 서비스 경로 확인 (정답 없음, LLM 없음).

demo/data 가 없으면 건너뛴다. trace·기억은 tmp 폴더에만 쓴다.
"""

import copy
import hashlib

import pandas as pd
import pytest
from hamo.agent.concierge import ConciergeAgent
from hamo.agent.settings import load_agent_settings
from hamo.config import PROJECT_ROOT
from hamo.recommend.data import ParquetDataSource

DEMO = PROJECT_ROOT / "demo/data/listenbrainz/catalog.parquet"
pytestmark = pytest.mark.skipif(not DEMO.exists(), reason="demo/data 없음")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    s = copy.deepcopy(load_agent_settings())
    s["data"]["processed_dir"] = "demo/data"
    ds = ParquetDataSource(PROJECT_ROOT, s["data"])
    prof = pd.read_parquet(PROJECT_ROOT / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "profile_version"])
    users = sorted(prof[prof.profile_version == s["data"]["profile_version"]].user_id,
                   key=lambda u: hashlib.sha256(u.encode()).hexdigest())
    td = tmp_path_factory.mktemp("mt_demo")
    return ConciergeAgent(ds, s, None, trace_path=td / "trace.jsonl", root=td), users[0]


def _ids(turn):
    return list(turn.response.playlist.selected_ids)


def test_demo_genre_kept_and_replace_and_dislike(demo):
    ca, user = demo
    sess = ca.start(user)
    a = ca.handle("재즈 30분 추천해줘", sess, use_llm_explain=False)
    assert a.kind == "playlist" and a.response.spec.genre_names == ["재즈"]
    b = ca.handle("10분 더 길게", sess, use_llm_explain=False)
    assert b.response.spec.genre_names == ["재즈"] and b.response.spec.duration_sec == 2400
    c = ca.handle("아까 추천한 것과 다르게", sess, use_llm_explain=False)
    assert c.kind == "playlist" and not set(_ids(b)) & set(_ids(c)) and c.response.spec.genre_names == ["재즈"]
    first = _ids(c)[0]
    d = ca.handle("첫 번째 곡 별로야", sess, use_llm_explain=False)
    assert first not in _ids(d) and d.response.spec.exclude_tags == [] and d.response.spec.genre_names == ["재즈"]
    assert [e["feedback"] for e in sess.state.feedback_log] == ["replace", "dislike"]


def test_demo_last_track_similar_and_reference_clarifications(demo):
    ca, user = demo
    sess = ca.start(user)
    q = ca.handle("첫 번째 곡이랑 비슷하게", sess, use_llm_explain=False)
    assert q.kind == "clarification" and sess.state.spec is None
    a = ca.handle("비 오는 퇴근길 30분", sess, use_llm_explain=False)
    last_artist = a.response.tracks[-1].artist_key
    b = ca.handle("마지막 곡과 비슷하게", sess, use_llm_explain=False)
    assert b.response.spec.purpose == "artist_focus" and b.response.spec.seed_artist_keys == [last_artist]
    assert b.response.spec.mood == a.response.spec.mood
    t = ca.handle("이 노래 말고", sess, use_llm_explain=False)
    assert t.kind == "clarification" and sess.state.spec == b.response.spec
