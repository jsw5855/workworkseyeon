"""최종 평가 반영: ranking.missing_cap_scale (cap_share 결측 상한 배율). 기본 서비스 값 0.25, 1.0 = 3.5차 동작.

상한은 결측(태그 없는) 후보를 '뒤로 미룰' 뿐 지우지 않는다. 사용자 명시 요청·후보 부족 상황에서 추천을 막지 않는다.
"""

import copy
import math
from pathlib import Path

import numpy as np
import pytest

from agent_fakes import make_agent, read_trace
from hamo.agent.settings import load_agent_settings
from hamo.recommend import missing as mp
from hamo.recommend.ranker import resolve_policy

ROOT = Path(__file__).resolve().parents[1]
DEMO = (ROOT / "demo" / "data" / "listenbrainz" / "catalog.parquet").exists()


def _order(R, miss, scale):
    R = np.asarray(R, float)
    miss = np.asarray(miss, bool)
    S = R.copy()
    P = np.where(miss, np.nan, R)
    order, _, info = mp.apply_missing_policy("cap_share", R, S, P, miss, 0.5, tie=list(range(len(R))), cap_scale=scale)
    return order, info


def _prefix_ok(order, miss, share):
    m = 0
    for p, j in enumerate(order, 1):
        m += bool(miss[j])
        if m > math.floor(share * p + 0.5) and not all(miss[k] for k in order[p - 1:]):
            return False
    return True


# ------------------------------------------------------------------ 순수 함수
def test_scale_one_reproduces_previous_cap_share():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(5, 60))
        R = rng.random(n)
        miss = rng.random(n) < rng.uniform(0.05, 0.6)
        old = mp.cap_share_order(R, miss, mp.sort_order(R, list(range(n))))        # 3.5차 호출 (share=None)
        new, _ = _order(R, miss, 1.0)
        assert new == old


def test_normal_pool_cap_respected_and_nothing_removed():
    rng = np.random.default_rng(1)
    R = rng.random(40)
    miss = np.zeros(40, bool)
    miss[np.argsort(-R)[:12]] = True             # 결측 후보가 점수 상위에 몰린 최악의 경우
    order, info = _order(R, miss, 0.25)
    assert sorted(order) == list(range(40))
    assert info["cap_scale"] == 0.25 and info["cap_share"] == pytest.approx(0.25 * 12 / 40)
    assert _prefix_ok(order, miss, 0.25 * 12 / 40)
    assert sum(miss[j] for j in order[:10]) <= sum(miss[j] for j in _order(R, miss, 1.0)[0][:10])


def test_very_low_missing_share_defers_but_keeps():
    R = np.linspace(1, 0, 50)
    miss = np.zeros(50, bool)
    miss[0] = True                                # 최고 점수 결측 1개 (비율 2%)
    order, _ = _order(R, miss, 0.25)              # 상한 0.005·p → 정상 후보가 남아 있는 동안 0개
    assert sorted(order) == list(range(50)) and order[-1] == 0
    o1, _ = _order(R, miss, 1.0)                  # 1.0 이면 p=25 에서 1개 허용
    assert o1.index(0) == 24


def test_only_missing_candidates_unchanged():
    R = [0.9, 0.5, 0.7]
    order, info = _order(R, [True, True, True], 0.25)
    assert order == [0, 2, 1] and not info["applied"]      # 정상 후보가 없으면 정책 미적용 = 점수 순


def test_few_normal_candidates_still_fill():
    R = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    miss = [True, True, True, True, True, True, False, False]
    order, _ = _order(R, miss, 0.25)
    assert order[:2] == [6, 7] and order[2:] == [0, 1, 2, 3, 4, 5]   # 정상이 바닥나면 결측으로 채움
    assert len(order) == 8


def test_small_playlist_rounding():
    R = np.linspace(1, 0.3, 8)
    miss = np.array([True, True, False, False, False, False, False, False])     # 결측 25%
    o25, _ = _order(R, miss, 0.25)                # 상한 0.0625·p → p=8 에서 처음 1
    assert [sum(miss[j] for j in o25[:p]) for p in range(1, 9)] == [0, 0, 0, 0, 0, 0, 1, 2]
    o1, _ = _order(R, miss, 1.0)                  # 상한 0.25·p → p=2 에서 1, p=6 에서 2
    assert [sum(miss[j] for j in o1[:p]) for p in range(1, 9)] == [0, 1, 1, 1, 1, 2, 2, 2]


def test_scale_zero_is_last_resort_not_removal():
    R = [0.9, 0.1, 0.5]
    order, _ = _order(R, [True, False, False], 0.0)
    assert order == [2, 1, 0]


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf"), "abc", None])
def test_invalid_scale_rejected(bad):
    with pytest.raises(ValueError):
        mp.check_cap_scale(bad)
    if bad is not None:                           # None 은 설정에서 '미지정' → 기본 1.0
        with pytest.raises(ValueError):
            resolve_policy({"missing_p_policy": "cap_share", "missing_cap_scale": bad})


def test_policy_defaults():
    assert resolve_policy(None)["missing_cap_scale"] == 1.0                 # 설정이 없으면 3.5차와 같음
    assert resolve_policy({"missing_cap_scale": None})["missing_cap_scale"] == 1.0
    s = load_agent_settings()
    assert s["ranking"]["missing_p_policy"] == "cap_share" and s["ranking"]["missing_cap_scale"] == 0.25


def test_other_policies_ignore_scale():
    rng = np.random.default_rng(2)
    R = rng.random(30)
    miss = rng.random(30) < 0.3
    for pol in ("s_only", "neutral", "interleave"):
        a = mp.apply_missing_policy(pol, R, R, np.where(miss, np.nan, R), miss, 0.5, list(range(30)), cap_scale=1.0)[0]
        b = mp.apply_missing_policy(pol, R, R, np.where(miss, np.nan, R), miss, 0.5, list(range(30)), cap_scale=0.25)[0]
        assert a == b


# ------------------------------------------------------------------ 서비스 경로 (합성 fixture)
def _settings(scale):
    s = load_agent_settings()
    s["ranking"]["missing_cap_scale"] = scale
    return s


def test_service_scale_one_equals_previous_default(tmp_path):
    """missing_cap_scale 키를 지운 설정(= 3.5차) 과 1.0 은 같은 플레이리스트."""
    s_old = load_agent_settings()
    s_old["ranking"].pop("missing_cap_scale")
    old, new = make_agent(tmp_path / "a", settings=s_old), make_agent(tmp_path / "b", settings=_settings(1.0))
    for req in ("30분 아무거나", "새로운 음악 30분", "비 오는 퇴근길 30분"):
        ra = old.handle(req, old.new_session("u_rich"))
        rb = new.handle(req, new.new_session("u_rich"))
        assert ra.playlist.selected_ids == rb.playlist.selected_ids


def test_explicit_tagless_artist_is_not_blocked(tmp_path):
    """사용자가 태그 없는 아티스트(No Tag Unit)를 직접 요청하면 그 곡이 나온다 (상한이 명시 요청을 막지 않음)."""
    a = make_agent(tmp_path, settings=_settings(0.25))
    r = a.handle("No Tag Unit 위주로 30분", a.new_session("u_rich"))
    cat = a.data.catalog().set_index("track_key")
    arts = [cat.loc[i, "artist_key"] for i in r.playlist.selected_ids]
    assert arts and all(x == "fx:a12" for x in arts)
    assert r.status in ("ok", "fallback", "unmet")          # 곡이 4개뿐이라 길이 미충족일 수는 있음, 실패 아님
    assert r.status != "failed"


def test_trace_records_cap(tmp_path):
    a = make_agent(tmp_path, settings=_settings(0.25))
    a.handle("30분 아무거나", a.new_session("u_rich"))
    rk = [x for x in read_trace(tmp_path / "trace.jsonl") if x.get("stage") == "rank"][-1]
    me = rk["missing_exposure"]
    assert me["policy"] == "cap_share" and me["cap_scale"] == 0.25
    assert me["cap_share"] == pytest.approx(0.25 * me["after"]["pool_share"])


# ------------------------------------------------------------------ 실제 최종 플레이리스트 (데모 묶음, REAL_DEMO)
@pytest.mark.skipif(not DEMO, reason="demo/data 묶음 없음")
def test_demo_final_playlist_missing_exposure(tmp_path):
    import pandas as pd

    from hamo.recommend.data import ParquetDataSource
    base = load_agent_settings()
    base["data"]["processed_dir"] = "demo/data"
    ds = ParquetDataSource(ROOT, base["data"])
    users = list(pd.read_parquet(ROOT / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "n_valid_artist_days"])
                 .sort_values("n_valid_artist_days").user_id)[:3]
    cat = ds.catalog().drop_duplicates("track_key").set_index("track_key")

    def tagless(i):
        t = cat.loc[i, "tags"]
        return t is None or len(t) == 0

    res = {}
    for sc in (1.0, 0.25):
        s = copy.deepcopy(base)
        s["ranking"]["missing_cap_scale"] = sc
        ag = make_agent(tmp_path / str(sc), data=ds, settings=s)
        n = m = 0
        st = []
        for u in users:
            for req in ("30분 아무거나", "새로운 음악 위주로 30분", "비 오는 퇴근길 30분", "신나는 운동 30분"):
                r = ag.handle(req, ag.new_session(u))
                ids = r.playlist.selected_ids
                n += len(ids)
                m += sum(tagless(i) for i in ids)
                st.append(r.status)
        res[sc] = (m / n, st, n)
    assert res[0.25][0] < res[1.0][0]                       # 최종 플레이리스트의 태그 없는 곡 비율 감소
    assert res[0.25][1] == res[1.0][1]                      # 상태(정상·미충족) 변화 없음 — 추천을 막지 않음
    assert res[0.25][2] == res[1.0][2]                      # 곡 수 같음
