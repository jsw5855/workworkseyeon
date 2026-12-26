"""4.5차: 긍정 피드백이 실제 추천(후보·랭킹)에 제한적으로 반영되는지 (SYNTH fixture).

검증하는 것은 '선호 노출·요청 준수'이지 추천 정확도가 아니다. 강도(share)는 최적화하지 않은 고정 가안이다.
"""

import pytest

from hamo.agent.concierge import ConciergeAgent
from hamo.agent.curator import min_share_merge
from hamo.agent.settings import load_agent_settings
from hamo.recommend.data import FixtureDataSource

S = load_agent_settings()
REQ = "비 오는 퇴근길 30분"


@pytest.fixture
def c(tmp_path):
    return ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "t.jsonl", root=tmp_path)


def _cat(c):
    return c.data.catalog().drop_duplicates("track_key").set_index("track_key")


def _ids(t):
    return list(t.response.playlist.selected_ids)


def _ranked(c, s):
    return [x.track_key for x in s.state.cache["ranked"].items]


def _scores(c, s):
    return {x.track_key: (x.P_raw, x.S_raw, x.P_norm, x.S_norm, x.w, x.R) for x in s.state.cache["ranked"].items}


def _jazz(c, ids):
    cat = _cat(c)
    return sum("jazz" in (cat.loc[i, "tags"] or []) for i in ids)


def _top_share(c, s, pred, k=10):
    top = _ranked(c, s)[:k]
    return sum(pred(i) for i in top) / len(top)


# ------------------------------------------------------------------ 순수 함수
def test_min_share_merge_bounded_and_lossless():
    items = list(range(20))
    tgt = {15, 16, 17, 18, 19}
    out = min_share_merge(items, lambda x: x in tgt, 0.3)
    assert sorted(out) == items                                    # 빼거나 만들지 않음
    assert [x for x in out if x in tgt] == sorted(tgt)              # 묶음 안 순서 유지
    assert [x for x in out if x not in tgt] == [x for x in items if x not in tgt]
    for p in range(1, 11):
        assert sum(x in tgt for x in out[:p]) >= min(len(tgt), int(0.3 * p + 0.5))
    assert sum(x in tgt for x in out[:10]) == 3                     # 상한도 있음: 할당량 이상 끌어올리지 않음
    # 이미 위에 있던 목표 곡은 그대로 (위로만 움직임)
    assert min_share_merge([1, 2, 3], lambda x: x == 1, 0.3) == [1, 2, 3]
    assert min_share_merge(items, lambda x: x in tgt, 0.0) == items


# ------------------------------------------------------------------ 장기 선호 (장르)
def test_persistent_genre_like_changes_ranking_without_touching_scores(c):
    s = c.start("u_rich")
    c.handle(REQ, s)
    base_rank, base_scores = _ranked(c, s), _scores(c, s)
    cat = _cat(c)
    is_jazz = lambda k: "jazz" in (cat.loc[k, "tags"] or [])     # noqa: E731
    base_top = _top_share(c, s, is_jazz)
    c.handle("나는 재즈를 좋아해", s)
    b = c.handle(REQ, s)
    assert _scores(c, s) == base_scores                             # P·S·R 점수는 그대로 (순서만 제한적으로)
    assert sorted(_ranked(c, s)) == sorted(base_rank)               # 후보를 빼거나 만들지 않음
    assert _ranked(c, s) != base_rank
    assert _top_share(c, s, is_jazz) >= max(0.3, base_top)
    assert b.response.rank_summary["preference"]["share"] == 0.3


def test_persistent_like_applies_in_new_session_and_not_to_other_user(c):
    s = c.start("u_rich")
    c.handle(REQ, s)
    base = _ranked(c, s)
    c.handle("앞으로 재즈 음악을 많이 추천해 줘", s)
    assert c.memory.load(s.memory_id)["like_genres"] == ["재즈"]
    s2 = c.start("u_rich")                                         # 새 대화: 장기 선호 유지
    c.handle(REQ, s2)
    assert _ranked(c, s2) != base and s2.state.cache["ranked"] is not None
    other = c.start("u_sparse")                                    # 다른 사용자에게는 없음
    o = c.handle(REQ, other)
    assert not o.response.rank_summary["preference"]["applied"]


def test_explicit_request_wins_over_persistent_like(c):
    s = c.start("u_rich")
    c.handle("나는 재즈를 좋아해", s)
    r = c.handle("록 위주로 30분", s)
    pref = r.response.rank_summary["preference"]
    assert pref["persistent_skipped"] == "explicit_request" and not pref["applied"]
    assert _jazz(c, _ids(r)) == 0                                   # 재즈를 섞지 않음


def test_exclusion_wins_over_like(c):
    s = c.start("u_rich")
    c.handle("나는 재즈를 좋아해", s)
    r = c.handle("재즈는 빼고 비 오는 퇴근길 30분", s)
    assert _jazz(c, _ids(r)) == 0


def test_opposite_statement_replaces_like(c):
    s = c.start("u_rich")
    c.handle("나는 재즈를 좋아해", s)
    c.handle("앞으로 재즈는 빼줘", s)
    mem = c.memory.load(s.memory_id)
    assert "재즈" not in mem.get("like_genres", []) and "jazz" in mem["exclude_tags"]
    assert _jazz(c, _ids(c.handle(REQ, s))) == 0


# ------------------------------------------------------------------ 삭제 → 원래 추천으로 (캐시 포함)
def test_partial_and_full_delete_restore_original(c):
    s = c.start("u_rich")
    base = _ids(c.handle(REQ, s))
    base_rank = _ranked(c, s)
    c.handle("나는 재즈를 좋아해", s)
    c.handle(REQ, s)
    assert _ranked(c, s) != base_rank
    c.handle("재즈 좋아하는 건 잊어줘", s)
    assert "like_genres" not in c.memory.load(s.memory_id)
    assert _ids(c.handle(REQ, s)) == base and _ranked(c, s) == base_rank
    # 다시 저장 → 모두 지우기 → 원래대로
    c.handle("나는 재즈를 좋아해", s)
    c.handle(REQ, s)
    c.handle("기억 모두 지워줘", s)
    assert _ids(c.handle(REQ, s)) == base and _ranked(c, s) == base_rank


def test_delete_invalidates_cached_ranking_for_modify(c):
    """삭제 뒤 '10분 더 길게'(재사용 경로)도 삭제한 선호를 쓰지 않는다."""
    s = c.start("u_rich")
    c.handle(REQ, s)
    base_long = _ids(c.handle("10분 더 길게", s))
    s2 = c.start("u_rich")
    c.handle("나는 재즈를 좋아해", s2)
    c.handle(REQ, s2)
    c.handle("재즈 좋아하는 건 잊어줘", s2)
    assert not s2.state.saved_settings.get("like_genres")
    r = c.handle("10분 더 길게", s2)
    assert not r.response.rank_summary["preference"]["applied"]
    assert _ids(r) == base_long


# ------------------------------------------------------------------ 이번 대화 선호
def test_session_more_genre_is_bounded_not_a_filter_and_not_saved(c):
    s = c.start("u_rich")
    a = c.handle(REQ, s)
    r = c.handle("이번에는 재즈를 더 많이 넣어줘", s)
    ids = _ids(r)
    assert _jazz(c, ids) >= _jazz(c, _ids(a)) and _jazz(c, ids) < len(ids)   # 필터 아님: 다른 곡도 남음
    pref = r.response.rank_summary["preference"]
    assert pref["share"] == 0.5 and pref["top10_pref_share"] >= 0.5
    assert s.state.spec.purpose == "everyday" and not s.state.spec.genre_tags
    assert "like_genres" not in c.memory.load(s.memory_id)                  # 저장 안 함
    s2 = c.start("u_rich")                                                  # 새 대화에는 없음
    assert not c.handle(REQ, s2).response.rank_summary["preference"]["applied"]


def test_repeated_more_does_not_grow(c):
    s = c.start("u_rich")
    c.handle(REQ, s)
    one = _ids(c.handle("이번에는 재즈를 더 많이 넣어줘", s))
    for _ in range(3):
        r = c.handle("이번에는 재즈를 더 많이 넣어줘", s)
    assert _ids(r) == one and r.response.rank_summary["preference"]["share"] == 0.5
    assert s.state.spec.prefer_tags == sorted(set(s.state.spec.prefer_tags), key=s.state.spec.prefer_tags.index)


def test_repeated_like_statement_is_idempotent(c):
    s = c.start("u_rich")
    c.handle("나는 재즈를 좋아해", s)
    one = _ids(c.handle(REQ, s))
    t = c.handle("나는 재즈를 좋아해", s)
    assert "이미 기억" in t.text
    assert _ids(c.handle(REQ, s)) == one


def test_this_style_more_uses_current_playlist_tags(c):
    s = c.start("u_rich")
    c.handle(REQ, s)
    r = c.handle("이번에는 이런 스타일을 더 많이 넣어줘", s)
    assert r.kind == "playlist" and s.state.spec.prefer_tags and not s.state.spec.prefer_artist_keys


def test_this_style_without_playlist_asks(c):
    s = c.start("u_rich")
    r = c.handle("이번에는 이런 스타일을 더 많이 넣어줘", s)
    assert r.kind in ("clarification", "playlist")
    assert not (s.state.spec and s.state.spec.prefer_tags)


def test_artist_like_scope_is_artist_only(c):
    s = c.start("u_rich")
    c.handle(REQ, s)
    c.handle("첫 번째 곡 아티스트 좋아해", s)
    mem = c.memory.load(s.memory_id)
    assert mem.get("like_artist_names") and not mem.get("like_genres")       # 아티스트 → 장르로 넓히지 않음
    r = c.handle(REQ, s)
    assert r.response.rank_summary["preference"]["applied"]


def test_track_like_keeps_only_that_track(c):
    s = c.start("u_rich")
    a = c.handle(REQ, s)
    second = _ids(a)[1]
    t = c.handle("두 번째 곡 좋아", s)
    assert _ids(t) == _ids(a) and "유지" in t.text
    assert s.state.spec.prefer_track_keys == [second]
    assert not s.state.spec.prefer_artist_keys and not s.state.spec.prefer_tags   # 곡 → 아티스트·장르 추론 안 함
    assert "like_artist_names" not in c.memory.load(s.memory_id)
    r = c.handle("10분 더 길게", s)
    assert second in _ids(r)
    d = c.handle("두 번째 곡 별로야", s)                          # 반대 피드백이 좋아요를 지움
    assert second not in s.state.spec.prefer_track_keys and second not in _ids(d)


def test_similar_track_note_is_honest(c):
    s = c.start("u_rich")
    c.handle(REQ, s)
    r = c.handle("첫 번째 곡과 비슷한 음악 추천해 줘", s)
    assert "곡 단위 유사도 정보가 없어" in r.text or "곡 단위 유사도 정보가 없어" in " ".join(r.response.notes)


def test_session_preference_respects_session_exclusion(c):
    s = c.start("u_rich")
    c.handle("재즈는 빼고 " + REQ, s)
    r = c.handle("이번에는 재즈를 더 많이 넣어줘", s)
    # 이번 대화에서 뺀 장르를 '더 넣어 달라'고 하면 제외가 먼저 (제외를 풀려면 '재즈 빼지 말고')
    assert _jazz(c, _ids(r)) == 0


def test_partial_delete_keeps_other_preference(c):
    s = c.start("u_rich")
    c.handle(REQ, s)
    c.handle("나는 재즈를 좋아해", s)
    c.handle("첫 번째 곡 아티스트 좋아해", s)
    c.handle("재즈 좋아하는 건 잊어줘", s)
    mem = c.memory.load(s.memory_id)
    assert "like_genres" not in mem and mem.get("like_artist_names")
    r = c.handle(REQ, s)
    pref = r.response.rank_summary["preference"]
    assert pref["applied"] and pref["persistent_labels"] == mem["like_artist_names"]
