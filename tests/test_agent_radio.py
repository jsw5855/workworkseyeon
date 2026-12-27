"""화면 버튼 기능 (가중치 조절 · 곡 라디오 · 가수 빼기 · 재생목록 추천곡 · 처음 고른 아티스트) — fixture, API 호출 없음."""

import pytest

from hamo.agent.concierge import ConciergeAgent
from hamo.agent.settings import load_agent_settings
from hamo.recommend.data import FixtureDataSource

S = load_agent_settings()


@pytest.fixture()
def concierge(tmp_path):
    return ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "trace.jsonl", root=tmp_path)


def test_set_weight_reruns_with_override(concierge):
    sess = concierge.start("u_rich")
    assert concierge.set_weight(sess, 0.0) is None            # 플레이리스트 전에는 값만 저장
    concierge.handle("퇴근길 30분", sess)
    t = concierge.set_weight(sess, 1.0)
    assert t.kind == "playlist" and t.response.tracks
    assert all(x.w == 1.0 for x in t.response.tracks)
    assert sess.state.w_override == 1.0


def test_radio_starts_with_seed_and_skips_seed_artist(concierge):
    sess = concierge.start("u_rich")
    cat = concierge.data.catalog()
    seed = cat[cat.artist_key == "fx:a01"].iloc[0]
    t = concierge.radio_from_track(sess, seed.track_key)
    keys = [x.track_key for x in t.response.tracks]
    assert keys[0] == seed.track_key
    assert all(x.artist_key != "fx:a01" for x in t.response.tracks[1:])
    assert len({x.artist_key for x in t.response.tracks[1:]}) == len(t.response.tracks) - 1   # 아티스트당 1곡


def test_exclude_artist_applies_to_playlist_and_radio(concierge):
    sess = concierge.start("u_rich", memory_scope="t")
    first = concierge.handle("퇴근길 30분", sess).response.tracks[0]
    t = concierge.exclude_artist(sess, first.artist_name)
    assert first.artist_name not in [x.artist_name for x in t.response.tracks]
    cat = concierge.data.catalog()
    other = cat[cat.artist_name != first.artist_name].iloc[0]
    r = concierge.radio_from_track(sess, other.track_key)
    assert first.artist_name not in [x.artist_name for x in r.response.tracks]


def test_suggest_for_excludes_inside_tracks(concierge):
    sess = concierge.start("u_rich")
    cat = concierge.data.catalog()
    inside = list(cat[cat.artist_key == "fx:a04"].track_key[:1])
    sug = concierge.suggest_for(sess, inside, None, n=3)
    assert sug and all(x.track_key not in inside and x.artist_key != "fx:a04" for x in sug)


def test_seed_taste_turns_on_personal_weight(concierge):
    sess = concierge.start("__new_user__")
    picks = [a["artist_key"] for a in concierge.starter_artists()[:3]]
    assert len(picks) == 3 and concierge.seed_taste(sess, picks)
    t = concierge.handle("퇴근길 30분", sess)
    assert t.response.rank_summary["personal_status"] == "ok"
    assert concierge.seed_taste(sess, ["no-such-artist"]) is False
