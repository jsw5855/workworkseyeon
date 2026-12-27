"""비서형 분할 에이전트 (Router / Memory / Taste / Briefing / Concierge) — fixture, API 호출 없음."""

from datetime import datetime

import pytest

from hamo.agent.briefing import BriefingAgent
from hamo.agent.concierge import ConciergeAgent
from hamo.agent.memory import MemoryAgent, expand_tag
from hamo.agent.router import RouterAgent
from hamo.agent.settings import load_agent_settings
from hamo.recommend.data import FIXTURE_VOCAB, FixtureDataSource
from agent_fakes import read_trace

S = load_agent_settings()


@pytest.fixture()
def concierge(tmp_path):
    return ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "trace.jsonl", root=tmp_path)


@pytest.mark.parametrize("text,intent", [
    ("비 오는 퇴근길 30분", "music"), ("좀 더 신나게", "music"), ("왜 이 곡들이야?", "music"),
    ("내 취향 알려줘", "taste"), ("앞으로 메탈은 빼줘", "remember"), ("기본 길이는 40분으로 해줘", "remember"),
    ("기억 지워줘", "forget"), ("아까 플레이리스트 다시 보여줘", "history"), ("안녕", "help"),
])
def test_router_rules(text, intent):
    assert RouterAgent(S).route(text).intent == intent


def test_router_unclear_goes_to_music_without_llm():
    r = RouterAgent(S).route("음")
    assert r.intent == "music" and r.source == "default"


def test_memory_extract_genre_duration_artist(tmp_path):
    m = MemoryAgent(S, tmp_path)
    up = m.extract("앞으로 재즈는 빼줘", FIXTURE_VOCAB)
    assert up.added["exclude_tags"] == ["jazz"]
    assert m.extract("기본 길이는 40분으로 해줘", FIXTURE_VOCAB).added == {"duration_min": 40}
    assert m.extract("앞으로 Neon Sprint 노래는 빼줘", FIXTURE_VOCAB).added == {"exclude_artist_names": ["Neon Sprint"]}
    assert m.extract("새로운 곡 위주로 기억해줘", FIXTURE_VOCAB).added == {"novelty": 0.6}
    assert m.extract("고마워", FIXTURE_VOCAB).added == {}


def test_expand_tag_word_boundary():
    vocab = ["metal", "heavy metal", "metalcore", "death metal", "rock"]
    assert expand_tag("metal", vocab) == ["death metal", "heavy metal", "metal"]


def test_memory_file_does_not_contain_raw_user_id(tmp_path):
    m = MemoryAgent(S, tmp_path)
    m.apply("secret-user-123", m.extract("앞으로 재즈는 빼줘", FIXTURE_VOCAB))
    files = list((tmp_path / S["assistant"]["memory_dir"]).glob("*.json"))
    assert len(files) == 1 and "secret-user-123" not in files[0].name
    assert m.load("secret-user-123")["exclude_tags"] == ["jazz"]
    m.forget("secret-user-123")
    assert m.load("secret-user-123") == {}


def test_remember_reapplies_to_current_playlist(concierge):
    s = concierge.start("u_rich")
    first = concierge.handle("비 오는 퇴근길 30분", s)
    assert first.kind == "playlist"
    jazz_artists = {"fx:a06", "fx:a10"}                       # 태그에 jazz 가 있는 아티스트
    t = concierge.handle("앞으로 재즈는 빼줘", s)
    assert t.kind == "playlist" and "기억했어요" in t.text
    assert not ({x.artist_key for x in t.response.tracks} & jazz_artists)
    assert t.response.validation.ok
    # 새 세션에도 기억이 이어진다
    s2 = concierge.start("u_rich")
    assert s2.state.saved_settings["exclude_tags"] == ["jazz"]
    r = concierge.handle("비 오는 퇴근길 30분", s2)
    assert not ({x.artist_key for x in r.response.tracks} & jazz_artists)
    assert r.response.rejected_counts.get("excluded_tag", 0) > 0


def test_taste_card_rich_and_cold(concierge):
    rich = concierge.taste.card("u_rich")
    assert rich.personal_status == "ok" and rich.top_tags[0][0] == "indie" and rich.top_artists
    cold = concierge.taste.card("u_notag")
    assert cold.personal_status != "ok" and "많은 사람이 오래 듣는" in cold.text


def test_history_keeps_snapshots_as_made(concierge):
    s = concierge.start("u_rich")
    a = concierge.handle("비 오는 퇴근길 30분", s)
    concierge.handle("좀 더 신나게", s)
    h = concierge.handle("아까 플레이리스트 다시 보여줘", s)
    assert h.kind == "history" and len(h.history) == 2
    assert h.history[-1]["result"]["selected_ids"] == a.response.playlist.selected_ids


def test_every_turn_has_suggestions_and_trace_has_agents(concierge):
    s = concierge.start("u_rich")
    for text in ("안녕", "비 오는 퇴근길 30분", "내 취향 알려줘"):
        t = concierge.handle(text, s)
        assert t.suggestions, text
    stages = {(x["stage"], x.get("agent")) for x in read_trace(concierge.trace_path)}
    assert ("route", "router") in stages and ("rank", "curator") in stages and ("taste", "taste") in stages


def test_briefing_daypart():
    b = BriefingAgent(S)
    assert "퇴근" in " ".join(b.greet(datetime(2026, 12, 25, 19, 0)).chips)
    assert "잠들기" in " ".join(b.greet(datetime(2026, 12, 25, 23, 30)).chips)
    assert b.greet(datetime(2026, 12, 25, 2, 0)).daypart == "밤"


def test_memory_scope_separates_shared_demo_sessions(concierge):
    """공유 데모: 같은 페르소나라도 브라우저 세션(scope)마다 기억이 따로다."""
    a = concierge.start("u_rich", memory_scope="sessA")
    b = concierge.start("u_rich", memory_scope="sessB")
    concierge.handle("앞으로 기본 길이는 40분으로 해줘", a)
    assert concierge.memory.load(a.memory_id)
    assert not concierge.memory.load(b.memory_id)
    assert not concierge.memory.load("u_rich")
    plain = concierge.start("u_rich")
    assert plain.memory_id == "u_rich"


def test_no_mood_understood_is_told_to_user(concierge):
    sess = concierge.start("u_rich")
    t = concierge.handle("아무거나 틀어줘", sess)
    assert t.kind == "playlist" and "알아듣지 못해서" in t.notice
    t2 = concierge.handle("잠들기 전 20분", concierge.start("u_rich"))
    assert t2.notice == ""
