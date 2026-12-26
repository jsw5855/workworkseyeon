"""장르 중심 추천 (3.5차): 표현 감지, 카탈로그 태그로만 확정, 후보 필터, 플레이리스트 예외 (합성 데이터)."""

import pandas as pd
import pytest

from hamo.agent.parser import rule_parse
from hamo.agent.settings import load_agent_settings
from hamo.recommend.genre import catalog_tags, detect_genres, genre_mask, resolve
from hamo.recommend.playlist import build_playlist
from hamo.recommend.validator import validate_playlist
from hamo.schemas import (Mood, RankedCandidate, RankedCandidates, RequestSpec, SessionVersions, Status)

S = load_agent_settings()
G = S["genres"]


@pytest.mark.parametrize("text,keys", [
    ("jazz 위주로 30분", ["jazz"]), ("재즈 음악 추천해줘", ["jazz"]), ("재즈음악 1시간", ["jazz"]),
    ("케이팝 30분", ["k-pop"]), ("힙합이랑 알앤비", ["hip hop", "r&b"]), ("alternative rock 위주로", ["alternative rock"]),
    ("발라드곡 추천", ["ballad"]),
    # 오탐 방지: 다른 낱말 안의 글자, 영어 단어 일부, 무드·상황 문장
    ("내 기록 보여줘", []), ("팝콘 먹으며 들을 노래", []), ("랩탑 작업용", []), ("popular songs", []),
    ("비 오는 퇴근길 30분", []), ("신나는 파티 음악", []),
])
def test_detect_genres(text, keys):
    assert detect_genres(text, G) == keys


def test_resolve_uses_only_catalog_tags_and_family():
    avail = frozenset({"jazz", "vocal jazz", "jazz rap", "rock", "indie rock"})
    tags, labels, unres, detail = resolve(["재즈"], G, avail)
    assert set(tags) == {"jazz", "vocal jazz", "jazz rap"} and labels == ["재즈"] and unres == []
    tags, labels, unres, _ = resolve(["트로트"], G, avail)     # 사전엔 있지만 카탈로그 태그 없음 → 만들지 않음
    assert tags == [] and unres == ["트로트"]
    tags, _, unres, _ = resolve(["indie rock"], G, avail)       # 사전 key 아님이어도 실제 태그 이름이면 그대로
    assert "indie rock" in tags and unres == []
    tags, _, unres, _ = resolve(["없는장르"], G, avail)
    assert tags == [] and unres == ["없는장르"]


def test_genre_mask_requires_tag_and_untagged_is_false():
    cat = pd.DataFrame({"tags": [["jazz", "soul"], ["rock"], None, []]})
    assert genre_mask(cat, ["jazz"]).tolist() == [True, False, False, False]
    assert catalog_tags(cat) == frozenset({"jazz", "soul", "rock"})


def test_rule_parse_genre_and_artist_separation():
    p = rule_parse("재즈 음악 추천해줘", None, S)
    assert p.purpose == "genre_focus" and p.genre_names == ["jazz"] and p.seed_artist_names == []
    p = rule_parse("jazz 위주로 30분", None, S)
    assert p.purpose == "genre_focus" and p.genre_names == ["jazz"] and p.seed_artist_names == []
    p = rule_parse("Rain Static 위주로 30분", None, S)
    assert p.purpose == "artist_focus" and p.seed_artist_names == ["Rain Static"] and p.genre_names == []
    p = rule_parse("새로운 재즈 30분", None, S)                     # 목적(발견) + 장르 조건 함께
    assert p.purpose == "discovery" and p.genre_names == ["jazz"]


def _item(t, a):
    return RankedCandidate(track_key=t, artist_key=a, S_raw=0.1, P_raw=None, M_raw=None, S_norm=0.5, P_norm=None, w=0.0,
                           R=0.5, prior_support={"status": "observed"}, is_new_track=False)


def _spec(sec=600):
    return RequestSpec(intent="recommend", mood=Mood(), context=None, duration_sec=sec, novelty=0.3, exclude_artist_keys=[],
                       defaulted_fields=["novelty"],
                       versions=SessionVersions(user_id="u", as_of="x", profile_version=None, request_version=1,
                                                data_version="t", model_version=None, config_version="t"))


def test_playlist_exempt_artist_and_validator_allow():
    items = [_item(f"s{i}", "seed") for i in range(5)] + [_item("o1", "other")]
    ranked = RankedCandidates(status=Status.OK, items=items, config_version="t")
    dur = {x.track_key: 200 for x in items}
    base = build_playlist(ranked, _spec(), dur, 120, 0.15, "t", max_per_artist=2)
    assert sum(x == "seed" for x in [i.artist_key for i in items if i.track_key in base.selected_ids]) <= 2
    ex = build_playlist(ranked, _spec(), dur, 120, 0.15, "t", max_per_artist=2, exempt_artists={"seed"}, novelty_mode="off")
    assert ex.status == Status.OK and sum(t.startswith("s") for t in ex.selected_ids) == 3
    nov = next(c for c in ex.constraints if c.name.startswith("novelty"))
    assert isinstance(nov.target, str) and nov.passed
    cat = pd.DataFrame({"track_key": list(dur), "artist_key": [x.artist_key for x in items], "duration_sec": 200.0})
    assert not validate_playlist(ex, _spec(), cat, 120).ok                          # 예외 없이 검사하면 연속 위반
    assert validate_playlist(ex, _spec(), cat, 120, allow_consecutive={"seed"}).ok  # 명시 아티스트 예외
    with pytest.raises(ValueError):
        build_playlist(ranked, _spec(), dur, 120, 0.15, "t", novelty_mode="bad")


def test_catalog_tags_cache_does_not_mix_catalogs():
    a = pd.DataFrame({"tags": [["jazz"]]})
    assert catalog_tags(a) == frozenset({"jazz"})
    b = pd.DataFrame({"tags": [["rock"]]})
    assert catalog_tags(b) == frozenset({"rock"})
    del a
    c = pd.DataFrame({"tags": [["soul"]]})
    assert catalog_tags(c) == frozenset({"soul"})


def test_family_restricted_bases_and_exclude():
    """클래식은 classical 만 하위 확장(rock opera·orchestral pop 은 제외), 인디에서 indie game soundtrack 제외."""
    avail = frozenset({"classical", "modern classical", "opera", "rock opera", "orchestral", "orchestral pop",
                       "indie", "indie rock", "indie game soundtrack"})
    tags, *_ = resolve(["클래식"], G, avail)
    assert set(tags) == {"classical", "modern classical", "opera", "orchestral"}
    tags, *_ = resolve(["인디"], G, avail)
    assert "indie game soundtrack" not in tags and {"indie", "indie rock"} <= set(tags)
