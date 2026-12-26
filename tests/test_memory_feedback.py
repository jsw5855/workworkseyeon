"""기억·피드백 라우팅과 장기 기억 CRUD (4차 감사, 작업 B) — SYNTH (FixtureDataSource), API 호출 없음.

모든 기억 파일은 tmp_path 아래에만 쓴다 (저장소 runs/memory 에 쓰지 않음).
"""

import json
import os

import pytest

from hamo.agent.concierge import ConciergeAgent
from hamo.agent.memory import MemoryAgent, MemoryStoreError, MemoryUpdate
from hamo.agent.router import RouterAgent
from hamo.agent.settings import load_agent_settings
from hamo.recommend.data import FIXTURE_VOCAB, FixtureDataSource

S = load_agent_settings()
JAZZ_ARTISTS = {"fx:a06", "fx:a10"}            # fixture 에서 태그에 jazz 가 있는 아티스트
V = FIXTURE_VOCAB + ["metal", "heavy metal", "punk", "funk", "rap"]


@pytest.fixture()
def c(tmp_path):
    return ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "trace.jsonl", root=tmp_path)


def mem_files(tmp_path):
    return list((tmp_path / S["assistant"]["memory_dir"]).glob("*.json"))


def artists(turn):
    return {x.artist_key for x in turn.response.tracks}


# ---------------------------------------------------------------- B1/B2/B3 라우팅
@pytest.mark.parametrize("text,intent,matched", [
    ("앞으로 이 아티스트 빼줘", "remember", None), ("이 아티스트 빼줘", "music", None), ("이 곡 별로야", "music", None),
    ("오늘만 재즈 위주로", "music", "session_scope"), ("이번 플레이리스트에서만 메탈 제외", "music", "session_scope"),
    ("오늘은 메탈 빼줘", "music", "session_scope"), ("앞으로 메탈은 빼줘", "remember", None),
    ("나는 재즈를 좋아해", "remember", "like_statement"), ("좋아하는 노래 틀어줘", "music", None),
    ("이 곡 좋아", "music", None), ("아까 제외한 장르를 다시 넣어줘", "music", "undo_session"),
    ("앞으로 재즈는 다시 넣어줘", "forget", "undo_persistent"), ("이전에 기억해 둔 취향을 잊어줘", "forget", None),
    ("메탈 제외는 잊어줘", "forget", None), ("기억한 거 보여줘", "recall", None), ("뭘 기억하고 있어?", "recall", None),
    ("다음부터 이 노래 말고", "music", "persistent_track_scope"), ("앞으로 이 재즈 곡은 빼줘", "music", "persistent_track_scope"),
    ("앞으로 랩탑 작업할 때 들을 노래 30분", "music", None), ("앞으로는 잔잔하게 해줘", "music", None),
    ("기본 길이는 40분으로 해줘", "remember", None), ("항상 30분으로", "remember", None),
    ("새로운 곡 위주로 기억해줘", "remember", None), ("메탈 위주로 30분", "music", None),
])
def test_feedback_and_memory_routing(text, intent, matched):
    r = RouterAgent(S).route(text)
    assert r.intent == intent, (text, r)
    if matched:
        assert r.matched == matched


# ---------------------------------------------------------------- B2 장르 사전
def test_genre_dictionary_shared_and_false_positives(tmp_path):
    m = MemoryAgent(S, tmp_path)
    up = m.extract("앞으로 펑크는 빼줘", V)                       # punk/funk 모호 → 저장 안 하고 되묻기
    assert up.added == {} and up.ambiguous == ["펑크"] and "펑키" in up.message
    assert m.extract("앞으로 펑크 록은 빼줘", V).added["exclude_tags"] == ["punk"]
    assert m.extract("앞으로 오락실 음악은 빼줘", V).added == {}    # '오락' 안의 '락' 은 록이 아님
    assert m.extract("앞으로 랩탑 노래는 빼줘", V).added.get("exclude_tags") is None   # '랩탑' 안의 '랩'
    assert set(m.extract("앞으로 랩은 빼줘", V).added["exclude_tags"]) >= {"rap"}
    # 메탈: 사전 family 확장 (heavy metal 포함), 단어 경계
    assert m.extract("앞으로 메탈은 빼줘", V).added["exclude_tags"] == ["heavy metal", "metal"]


def test_track_feedback_never_becomes_genre_or_artist_dislike(tmp_path):
    m = MemoryAgent(S, tmp_path)
    up = m.extract("앞으로 이 재즈 곡은 빼줘", V)
    assert up.added == {} and up.scope_note == "track"
    assert m.extract("다음부터 이 노래 말고", V).added == {}
    up = m.extract("앞으로 이 아티스트 빼줘", V)                 # 지시어는 이름으로 저장하지 않는다
    assert up.added == {} and up.deictic == "exclude_artist"


# ---------------------------------------------------------------- B1 재추천 (지시어 → 실제 아티스트)
def test_deictic_artist_resolved_from_current_playlist(c, tmp_path):
    s = c.start("u_rich")
    first = c.handle("비 오는 퇴근길 30분", s)
    target = first.response.tracks[1]
    t = c.handle("앞으로 두 번째 곡 아티스트는 빼줘", s)
    assert t.kind == "playlist" and target.artist_key not in artists(t)
    mem = c.memory.load(s.memory_id)
    assert mem["exclude_artist_names"] == [target.artist_name]
    assert not any("아티스트" in n for n in mem["exclude_artist_names"])


def test_deictic_without_playlist_asks_and_stores_nothing(c, tmp_path):
    s = c.start("u_rich")
    t = c.handle("앞으로 이 아티스트 빼줘", s)
    assert t.kind == "clarification" and not mem_files(tmp_path)


def test_unknown_artist_not_stored(c, tmp_path):
    s = c.start("u_rich")
    t = c.handle("앞으로 없는가수123abc 노래는 빼줘", s)
    assert not c.memory.load(s.memory_id).get("exclude_artist_names")
    assert "기억" in t.text


# ---------------------------------------------------------------- B2 세션 vs 장기
def test_session_only_requests_do_not_persist(c, tmp_path):
    s = c.start("u_rich")
    c.handle("비 오는 퇴근길 30분", s)
    for text in ("오늘만 재즈 위주로", "이번 플레이리스트에서만 재즈 제외", "이 곡 별로야", "이 아티스트 빼줘", "다음부터 이 노래 말고"):
        c.handle(text, s)
    assert not mem_files(tmp_path)
    assert not s.state.saved_settings.get("exclude_tags")
    s2 = c.start("u_rich")
    assert s2.state.saved_settings == {}


def test_like_is_not_exclusion_and_changes_ranking_boundedly(c):
    """4.5차: 좋아하는 장르는 제외가 아니고, 실제 추천에 제한적으로 반영된다 (앞 10곡 중 최소 30%, 기존 곡을 빼지 않음)."""
    s = c.start("u_rich")
    a = c.handle("비 오는 퇴근길 30분", s)
    t = c.handle("나는 재즈를 좋아해", s)
    assert t.kind == "memory" and "앞쪽에 섞" in t.text
    mem = c.memory.load(s.memory_id)
    assert mem["like_genres"] == ["재즈"] and "exclude_tags" not in mem
    assert "exclude_tags" not in s.state.saved_settings
    b = c.handle("비 오는 퇴근길 30분", s)
    cat = c.data.catalog().drop_duplicates("track_key").set_index("track_key")
    jazz = lambda ids: sum("jazz" in (cat.loc[i, "tags"] or []) for i in ids)          # noqa: E731
    assert jazz(b.response.playlist.selected_ids) >= max(1, jazz(a.response.playlist.selected_ids))
    pref = b.response.rank_summary["preference"]
    assert pref["applied"] and pref["share"] == 0.3 and pref["top10_pref_share"] >= 0.3
    assert "기억해 둔 좋아하는" in b.response.explanation.text      # 무엇을 반영했는지 추천 이유에 정직하게
    assert "재즈 위주로 30분" in c.handle("내 취향 알려줘", s).suggestions
    assert any("좋아하는 장르: 재즈" in x for x in c.handle("기억한 거 보여줘", s).memory)
    card = c.taste.card("u_rich", memory=mem)
    assert card.remembered and "재즈" in card.text


def test_conflict_newest_statement_wins(c):
    s = c.start("u_rich")
    c.handle("앞으로 재즈는 빼줘", s)
    t = c.handle("나는 재즈를 좋아해", s)
    mem = c.memory.load(s.memory_id)
    assert "jazz" not in mem.get("exclude_tags", []) and mem["like_genres"] == ["재즈"]
    assert "제외를 풀고" in t.text
    c.handle("앞으로 재즈는 빼줘", s)                          # 다시 고침
    mem = c.memory.load(s.memory_id)
    assert mem["exclude_tags"] == ["jazz"] and not mem.get("like_genres")


# ---------------------------------------------------------------- B4 CRUD
def test_single_item_forget_keeps_others_and_removes_effect(c):
    s = c.start("u_rich")
    c.handle("비 오는 퇴근길 30분", s)
    c.handle("앞으로 재즈는 빼줘", s)
    c.handle("앞으로 기본 길이는 40분으로 해줘", s)
    t = c.handle("재즈 제외는 잊어줘", s)
    mem = c.memory.load(s.memory_id)
    assert mem.get("duration_min") == 40 and not mem.get("exclude_tags")
    assert not s.state.saved_settings.get("exclude_tags")          # 살아 있는 세션에서도 효과 제거
    assert t.kind == "playlist" and t.response.rejected_counts.get("excluded_tag", 0) == 0
    # 캐시 재사용 경로(길이만 바꿈)에서도 제외가 되살아나지 않는다
    r = c.handle("10분 더 길게", s)
    assert r.response.rejected_counts.get("excluded_tag", 0) == 0


def test_forget_named_item_not_in_memory_does_not_wipe(c):
    s = c.start("u_rich")
    c.handle("앞으로 재즈는 빼줘", s)
    t = c.handle("메탈 제외는 잊어줘", s)
    assert "지운 게 없어요" in t.text
    assert c.memory.load(s.memory_id)["exclude_tags"] == ["jazz"]
    c.handle("Neon Sprint 제외는 잊어줘", s)
    assert c.memory.load(s.memory_id)["exclude_tags"] == ["jazz"]


def test_forget_all_and_no_resurrection(c, tmp_path):
    s = c.start("u_rich")
    c.handle("비 오는 퇴근길 30분", s)
    c.handle("앞으로 재즈는 빼줘", s)
    t = c.handle("이전에 기억해 둔 취향을 잊어줘", s)
    assert not mem_files(tmp_path) and s.state.saved_settings == {} and s.memory == {}
    assert t.response is not None and t.response.rejected_counts.get("excluded_tag", 0) == 0
    assert c.start("u_rich").state.saved_settings == {}


def test_view_update_dedupe(c, tmp_path):
    s = c.start("u_rich")
    assert "아직" in c.handle("기억한 거 보여줘", s).text
    c.handle("앞으로 재즈는 빼줘", s)
    before = c.memory._path(s.memory_id).read_text(encoding="utf-8")
    t = c.handle("앞으로 재즈는 빼줘", s)
    assert "이미 기억" in t.text
    assert c.memory._path(s.memory_id).read_text(encoding="utf-8") == before   # 다시 쓰지 않음
    c.handle("앞으로 기본 길이는 40분으로 해줘", s)
    t = c.handle("앞으로 기본 길이는 25분으로 해줘", s)
    assert c.memory.load(s.memory_id)["duration_min"] == 25 and "40분 → 25분" in t.text
    assert len(mem_files(tmp_path)) == 1


def test_undo_exclusion_added_this_session_removes_memory(c):
    s = c.start("u_rich")
    c.handle("비 오는 퇴근길 30분", s)
    c.handle("앞으로 재즈는 빼줘", s)
    t = c.handle("아까 제외한 장르를 다시 넣어줘", s)
    assert t.route.intent == "forget" and not c.memory.load(s.memory_id).get("exclude_tags")


def test_undo_old_memory_exclusion_lifts_for_session_only(c):
    MemoryAgent(S, c.memory.dir.parent.parent).apply("u_rich", MemoryAgent(S, c.memory.dir.parent.parent).extract(
        "앞으로 재즈는 빼줘", FIXTURE_VOCAB))
    s = c.start("u_rich")
    assert s.state.saved_settings["exclude_tags"] == ["jazz"]
    c.handle("비 오는 퇴근길 30분", s)
    t = c.handle("아까 제외한 장르를 다시 넣어줘", s)
    assert "이번 대화에서만 풀었어요" in t.text
    assert c.memory.load("u_rich")["exclude_tags"] == ["jazz"]          # 기억은 유지
    assert not s.state.saved_settings.get("exclude_tags")
    assert c.start("u_rich").state.saved_settings["exclude_tags"] == ["jazz"]


# ---------------------------------------------------------------- B4 저장 실패
def test_corrupted_file_no_crash_not_overwritten(c, tmp_path):
    p = c.memory._path("u_rich")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json", encoding="utf-8")
    s = c.start("u_rich")                                      # 멈추지 않음
    assert s.memory_error == "corrupt" and s.state.saved_settings == {}
    assert c.welcome(s).memory                                 # 화면에 문제를 알림
    t = c.handle("앞으로 재즈는 빼줘", s)
    assert "손상" in t.text and "이번 대화에서만" in t.text
    assert p.read_text(encoding="utf-8") == "{not json"          # 기존 파일 그대로
    assert s.state.saved_settings["exclude_tags"] == ["jazz"]   # 이번 대화에는 적용
    with pytest.raises(MemoryStoreError):
        c.memory.apply("u_rich", MemoryUpdate(added={"duration_min": 30}))


def test_write_failure_keeps_existing_memory(c, monkeypatch):
    s = c.start("u_rich")
    c.handle("앞으로 재즈는 빼줘", s)
    good = c.memory._path(s.memory_id).read_text(encoding="utf-8")

    def boom(*a, **k):
        raise PermissionError("denied")
    monkeypatch.setattr(os, "replace", boom)
    t = c.handle("앞으로 기본 길이는 40분으로 해줘", s)
    assert "저장하지 못했어요" in t.text
    assert c.memory._path(s.memory_id).read_text(encoding="utf-8") == good
    assert not list(c.memory.dir.glob("*.tmp"))                # 임시 파일 정리
    assert s.memory["duration_min"] == 40                       # 이번 대화에서는 적용


def test_load_drops_malformed_fields(tmp_path):
    m = MemoryAgent(S, tmp_path)
    p = m._path("u")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"exclude_tags": ["jazz", 3, "jazz"], "duration_min": "x", "novelty": 5, "evil": 1}), encoding="utf-8")
    assert m.load("u") == {"exclude_tags": ["3", "jazz"]}


# ---------------------------------------------------------------- B5 우선순위
def test_explicit_request_beats_memory_exclusion_for_this_request_only(c):
    s = c.start("u_rich")
    c.handle("앞으로 재즈는 빼줘", s)
    t = c.handle("재즈 위주로 30분", s)
    assert t.kind == "playlist" and artists(t) & JAZZ_ARTISTS
    assert "지금 요청을 먼저" in t.text
    assert c.memory.load(s.memory_id)["exclude_tags"] == ["jazz"]       # 기억은 그대로
    assert s.state.saved_settings["exclude_tags"] == ["jazz"]
    m = c.handle("좀 더 신나게", s)                               # 같은 장르 요청을 이어서 고침 → 계속 우선
    assert m.kind == "playlist" and artists(m) & JAZZ_ARTISTS
    n = c.handle("비 오는 퇴근길 30분", s)                          # 새 요청 → 다시 기억대로 제외
    assert not artists(n) & JAZZ_ARTISTS


def test_explicit_duration_beats_memory_default(c):
    s = c.start("u_rich")
    c.handle("앞으로 기본 길이는 40분으로 해줘", s)
    r = c.handle("비 오는 퇴근길 20분", s)
    assert r.response.spec.duration_sec == 1200
    assert c.handle("비 오는 퇴근길", c.start("u_rich")).response.spec.duration_sec == 2400


# ---------------------------------------------------------------- B6 분리
def test_user_and_scope_isolation(c, tmp_path):
    a = c.start("u_rich")
    c.handle("앞으로 재즈는 빼줘", a)
    assert c.start("u_cold" if "u_cold" in FixtureDataSource.PERSONAS else "u_notag").state.saved_settings == {}
    x = c.start("u_rich", memory_scope="sessA")
    y = c.start("u_rich", memory_scope="sessB")
    c.handle("나는 재즈를 좋아해", x)
    assert not y.memory and not c.memory.load(y.memory_id)
    assert c.memory.load("u_rich")["exclude_tags"] == ["jazz"] and not c.memory.load("u_rich").get("like_genres")
    c.handle("기억 지워줘", x)
    assert c.memory.load("u_rich")["exclude_tags"] == ["jazz"]          # 다른 범위 기억은 그대로
    for f in mem_files(tmp_path):
        assert "u_rich" not in f.name


def test_two_tabs_same_user_do_not_clobber(c):
    a = c.start("u_rich")
    b = c.start("u_rich")
    c.handle("앞으로 재즈는 빼줘", a)
    c.handle("앞으로 기본 길이는 40분으로 해줘", b)               # b 는 시작 때 재즈 기억을 몰랐다
    mem = c.memory.load("u_rich")
    assert mem["exclude_tags"] == ["jazz"] and mem["duration_min"] == 40
