"""3차 curator 연결: 기본 설정 = 기존 호출과 동일, 목적별 신규 비율·아티스트당 곡 수, artist_focus 중심 곡 비율 (합성 fixture)."""


from agent_fakes import make_agent
from hamo.agent.curator import CuratorAgent, DataBundle
from hamo.recommend.candidates import search_candidates
from hamo.recommend.data import FixtureDataSource
from hamo.recommend.playlist import build_playlist
from hamo.recommend.ranker import score_and_rank
from hamo.schemas import Mood, RankedCandidate, RankedCandidates, RequestSpec, SessionVersions, Status

REQ = "비 오는 퇴근길 30분"


def _spec(purpose="everyday", seeds=(), defaulted=("novelty",), novelty=0.3, mood=None):
    return RequestSpec(intent="recommend", mood=Mood(**(mood or {})), context=None, duration_sec=1800, novelty=novelty,
                       exclude_artist_keys=[], defaulted_fields=list(defaulted), purpose=purpose,
                       seed_artist_keys=list(seeds),
                       versions=SessionVersions(user_id="u", as_of="unspecified", profile_version=None, request_version=1,
                                                data_version="t", model_version=None, config_version="t"))


def _legacy_settings():
    from hamo.agent.settings import load_agent_settings
    s = load_agent_settings()
    s["candidates"]["pool_policy"] = "legacy"
    s["ranking"].update(missing_p_policy="s_only", tie_break="track_key")
    return s


def test_legacy_settings_equal_legacy_calls(tmp_path):
    """기존 정책 값으로 되돌리면 에이전트 결과 = 기존 방식(새 인자 없이) 직접 호출 결과 (되돌릴 수 있음)."""
    agent = make_agent(tmp_path, settings=_legacy_settings())
    s = agent.settings
    for uid in ("u_rich", "u_sparse"):
        r = agent.handle(REQ, agent.new_session(uid))
        ds = FixtureDataSource()
        cur = CuratorAgent(ds, s)
        prof = ds.profile(uid)
        b = DataBundle(catalog=ds.catalog(), prior=ds.artist_prior(), mu=ds.global_mu(), tags=ds.tag_space(), profile=prof)
        spec = r.spec
        c = search_candidates(spec, b.catalog, s["candidates"], s["tolerance_sec"], exclude_tags=[],
                              artist_priority=cur._artist_priority(b))
        ranked, _ = score_and_rank(c, b.catalog, b.prior, b.mu, prof, b.tags, float(s["personal"]["k"]),
                                   s["ranking"]["normalization"], s["config_version"], fixed_w=cur._fixed_w())
        pl = build_playlist(ranked, spec, {x.track_key: x.duration_sec for x in c.candidates}, s["tolerance_sec"],
                            s["playlist"]["novelty_tolerance"], "x", max_per_artist=s["playlist"]["max_per_artist"])
        assert r.playlist.selected_ids == pl.selected_ids


def test_purpose_novelty_override_only_when_defaulted():
    from hamo.agent.settings import load_agent_settings
    cur = CuratorAgent(FixtureDataSource(), load_agent_settings())
    sp, info = cur._effective_spec(_spec("discovery"))
    assert info["novelty_overridden"] and sp.novelty == 1.0
    sp, info = cur._effective_spec(_spec("discovery", defaulted=(), novelty=0.4))   # 사용자가 직접 말함 → 유지
    assert not info["novelty_overridden"] and sp.novelty == 0.4
    sp, info = cur._effective_spec(_spec("everyday"))
    assert not info["novelty_overridden"] and sp.novelty == 0.3
    assert cur._max_per_artist(_spec("discovery")) == 1
    assert cur._max_per_artist(_spec("everyday")) == cur.s["playlist"]["max_per_artist"]


def _item(t, a, R):
    return RankedCandidate(track_key=t, artist_key=a, S_raw=0.1, P_raw=None, M_raw=None, S_norm=R, P_norm=None, w=0.0,
                           R=R, prior_support={"status": "observed"})


def test_seed_mix_share_and_no_drop():
    from hamo.agent.settings import load_agent_settings
    cur = CuratorAgent(FixtureDataSource(), load_agent_settings())
    items = [_item(f"o{i}", f"x{i}", 1 - i / 100) for i in range(20)] + [_item(f"s{i}", "seed", 0.5 - i / 100) for i in range(5)]
    ranked = RankedCandidates(status=Status.OK, items=items, config_version="t")
    out, info = cur._seed_mix(_spec("artist_focus", seeds=["seed"]), ranked)
    assert {x.track_key for x in out.items} == {x.track_key for x in items}          # 빼지 않음
    top10 = [x.artist_key for x in out.items[:10]]
    assert top10.count("seed") == 5                                                    # 중심 곡 5개가 모두 앞쪽으로 (목표 0.6, 부족분은 다른 곡)
    assert [x.track_key for x in out.items if x.artist_key == "seed"] == [f"s{i}" for i in range(5)]   # 묶음 안 순서 유지
    assert info["seed_tracks_in_pool"] == 5
    same, none = cur._seed_mix(_spec("everyday"), ranked)
    assert same is ranked and none is None


def test_replay_without_history_is_unmet_not_failed(tmp_path):
    """들은 기록이 없는 사용자의 '다시 듣기': 실패가 아니라 미충족 + 쉬운 안내."""
    agent = make_agent(tmp_path)
    r = agent.handle("자주 듣던 노래 30분", agent.new_session("u_notag"))
    assert r.spec.purpose == "replay"
    assert r.status == "unmet" and not r.tracks
    assert any("들은 기록이 없어" in e for e in r.errors)


def test_genre_request_is_genre_focus_not_silent_everyday(tmp_path):
    """'jazz 위주로' 는 장르 요청 → 아티스트 오류 없이 genre_focus. 합성 카탈로그엔 재즈 곡이 적어 길이 미충족을 명시한다."""
    agent = make_agent(tmp_path)
    r = agent.handle("jazz 위주로 30분", agent.new_session("u_rich"))
    assert not any("중심 아티스트" in e for e in r.errors)
    assert r.spec.purpose == "genre_focus" and "jazz" in r.spec.genre_tags
    cat = FixtureDataSource().catalog().set_index("track_key")
    assert r.tracks and all("jazz" in cat.loc[t.track_key, "tags"] for t in r.tracks)
    assert r.status == "unmet" and "장르 곡이" in r.explanation.text and "요청하신 장르" in r.explanation.text


def test_default_settings_activate_structural_fixes(tmp_path):
    """기본 설정으로 실행하면 새 정책이 실제로 적용된다 (옵션 존재 여부가 아니라 실행 경로 확인)."""
    import json
    agent = make_agent(tmp_path)
    r = agent.handle("30분 추천해줘", agent.new_session("u_rich"))
    logs = [json.loads(x) for x in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    cand = next(x for x in logs if x["stage"] == "candidates" and x["request_id"] == r.request_id)
    rank = next(x for x in logs if x["stage"] == "rank" and x["request_id"] == r.request_id)
    assert cand["diagnostics"]["policy"]["pool_policy"] == "fill" and cand["diagnostics"]["stages"]
    assert rank["ranking_policy"]["missing_p_policy"] == "cap_share"
    assert rank["ranking_policy"]["tie_break"] == "popularity"


def test_genre_unavailable_is_explained_not_replaced(tmp_path):
    """데이터에 없는 장르(트로트)는 만들어 내지 않고, 평소 추천으로 바꾸지도 않고 안내한다."""
    agent = make_agent(tmp_path)
    r = agent.handle("트로트 30분", agent.new_session("u_rich"))
    assert r.spec.purpose == "genre_focus" and r.spec.genre_tags == []
    assert r.status == "unmet" and not r.tracks
    assert any("장르 정보가 지금 데이터에 없어" in e for e in r.errors)


def test_artist_focus_exempts_seed_from_general_diversity(tmp_path):
    """중심 아티스트 요청: 아티스트당 곡 수·연속 금지 기본값보다 사용자 명시가 우선, 기본 신규 비율을 좇지 않음."""
    agent = make_agent(tmp_path)
    r = agent.handle("Rain Static 위주로 20분", agent.new_session("u_rich"))
    assert r.spec.purpose == "artist_focus" and r.validation.ok
    seeds = set(r.spec.seed_artist_keys)
    n_seed = sum(t.artist_key in seeds for t in r.tracks)
    assert n_seed >= 3                                   # 기존(아티스트당 2곡 제한) 보다 많이
    nov = next(c for c in r.playlist.constraints if c.name.startswith("novelty"))
    assert isinstance(nov.target, str) and nov.passed   # 기본 신규 비율 미적용 (목적 우선)
    assert "요청하신 아티스트라" in r.explanation.text and "따로 맞추지 않았어요" in r.explanation.text


def test_explicit_novelty_beats_purpose_default(tmp_path):
    """사용자가 신규 비율을 직접 말하면 artist_focus 에서도 그 목표를 쓴다."""
    agent = make_agent(tmp_path)
    r = agent.handle("Rain Static 위주로 20분 새 곡 50%", agent.new_session("u_rich"))
    nov = next(c for c in r.playlist.constraints if c.name.startswith("novelty"))
    assert nov.target == 0.5


def test_discovery_note_only_when_exclusion_applied(tmp_path):
    """신규 발견: 들은 기록이 없으면 '이미 들은 아티스트를 뺐다'고 말하지 않는다 (사실과 다른 설명 금지)."""
    agent = make_agent(tmp_path)
    r = agent.handle("새로운 음악 30분", agent.new_session("u_notag"))
    assert r.spec.purpose == "discovery"
    assert "이미 들어 본 아티스트는 빼고" not in r.explanation.text
    assert "확인하지 못했어요" in r.explanation.text
    r = agent.handle("새로운 음악 30분", agent.new_session("u_rich"))
    assert "이미 들어 본 아티스트는 빼고" in r.explanation.text


class _MostlyUntagged(FixtureDataSource):
    """합성: 12명 중 3명만 태그 벡터 → 정상(P 있는) 후보가 부족한 상황."""
    def tag_space(self):
        ts = super().tag_space()
        keep = {"fx:a01", "fx:a04", "fx:a06"}
        ts.artist_vecs = {k: v for k, v in ts.artist_vecs.items() if k in keep}
        return ts


def test_cap_share_never_blocks_when_complete_candidates_are_scarce(tmp_path):
    """F 는 결측 후보를 뒤로 미룰 뿐: 정상 후보가 부족해도 길이를 채우고, 기존 S_only 와 같은 성공 여부."""
    data = _MostlyUntagged()
    new = make_agent(tmp_path / "n", data=data)
    old = make_agent(tmp_path / "o", data=data, settings=_legacy_settings())
    for text in ("30분 추천해줘", "새로운 음악 30분"):
        rn = new.handle(text, new.new_session("u_rich"))
        ro = old.handle(text, old.new_session("u_rich"))
        assert rn.validation.ok and ro.validation.ok
        assert rn.status == ro.status
        assert abs(rn.playlist.duration_actual_sec - rn.playlist.duration_target_sec) <= 120
        assert any(t.P_norm is None for t in rn.tracks)        # 결측 후보도 실제로 추천됨 (제거 아님)


def test_unobserved_S_candidates_are_kept(tmp_path):
    """지속률 근거 없는 아티스트(fx:a11)의 곡도 후보에서 빠지지 않는다 (기본 설정)."""
    import json
    agent = make_agent(tmp_path)
    r = agent.handle("30분 추천해줘", agent.new_session("u_rich"))
    logs = [json.loads(x) for x in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    cand = next(x for x in logs if x["stage"] == "candidates" and x["request_id"] == r.request_id)
    assert cand["diagnostics"]["attributes"]["output"]["s_unobserved"] > 0


def test_explicit_seed_without_tags_is_not_pushed_out_by_cap(tmp_path):
    """사용자가 지정한 중심 아티스트에 태그가 없어도(P 결측) 노출 상한 때문에 밀려나지 않는다 (명시 조건 우선)."""
    agent = make_agent(tmp_path)
    r = agent.handle("No Tag Unit 위주로 15분", agent.new_session("u_rich"))
    assert r.spec.purpose == "artist_focus"
    assert sum(t.artist_key == "fx:a12" for t in r.tracks) >= 2
