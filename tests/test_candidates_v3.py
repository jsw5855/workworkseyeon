"""후보 검색 3차 옵션: 풀 채움(fill), S 미관측 예약, 목적별 필터, 단계별 진단.

모든 데이터는 합성이다 (FixtureDataSource 48곡 + 이 파일의 합성 프레임). 실제 데이터 아님, 정확도 주장 없음.
기본 설정(legacy, reserve 0, purpose 없음)은 원래 알고리즘 사본과 결과가 완전히 같아야 한다.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from hamo.agent.settings import load_agent_settings
from hamo.recommend.candidates import mood_dims, mood_match_frame, search_candidates
from hamo.recommend.data import FixtureDataSource
from hamo.schemas import Candidate, CandidateSet, Mood, RequestSpec, SessionVersions, Status

S = load_agent_settings()
CFG = dict(S["candidates"], pool_policy="legacy")   # 기존 동작 비교용 (3.5차부터 기본값은 fill)
PURPOSES = S["purposes"]


# ---------------------------------------------------------------- 원래 알고리즘 사본 (변경 전 코드 그대로, 회귀 비교용)

def _original_search_candidates(spec, catalog, cand_cfg, tolerance_sec=120, exclude_tags=None, artist_priority=None):
    rejected: dict[str, int] = {}

    def reject(mask, reason, df):
        n = int(mask.sum())
        if n:
            rejected[reason] = rejected.get(reason, 0) + n
        return df[~mask]

    df = catalog
    df = reject(df["track_key"].duplicated(keep=False), "duplicate_track_key", df)
    df = reject(df["match_status"].isin(cand_cfg["exclude_match_status"]), "unclear_match", df)
    df = reject(df["duration_sec"].isna() | (df["duration_sec"] <= 0), "duration_missing", df)
    df = reject(df["artist_key"].isin(spec.exclude_artist_keys), "excluded_artist", df)
    if exclude_tags:
        bad = set(exclude_tags)
        has_bad = df["tags"].map(lambda t: t is not None and not isinstance(t, float) and bool(bad & set(t)))
        df = reject(has_bad, "excluded_tag", df)
    dims = mood_dims(spec)
    df = df.assign(M_raw=mood_match_frame(df, spec, dims))
    relaxations: list[str] = []
    if dims:
        unknown = df["M_raw"].isna()
        df = reject(unknown, "mood_unknown", df)
        need = spec.duration_sec * cand_cfg["pool_factor"]
        thresholds = [cand_cfg["mood_min_match"], *cand_cfg["mood_relax_steps"]]
        current = thresholds[0]
        chosen = df[df["M_raw"] >= current]
        for t in thresholds[1:]:
            if chosen["duration_sec"].sum() >= need:
                break
            relaxations.append(f"mood_min_match {current} -> {t}")
            current = t
            chosen = df[df["M_raw"] >= current]
        rejected["mood_mismatch"] = int(len(df) - len(chosen))
        df = chosen
    max_pool = cand_cfg.get("max_pool")
    if max_pool and len(df) > max_pool:
        df = df.assign(_m=df["M_raw"].fillna(0).round(2))
        pop_col = "n_users" if "n_users" in df.columns else None
        by_pop = df.sort_values(["_m", pop_col] if pop_col else ["_m"], ascending=False).head(max_pool // 2)
        if artist_priority:
            pr = df["artist_key"].map(artist_priority).fillna(-1.0)
            by_p = df.assign(_p=pr).sort_values(["_p", "_m"], ascending=False).head(max_pool // 2)
        else:
            by_p = df.sort_values(["_m"], ascending=False).head(max_pool // 2)
        kept = pd.concat([by_pop, by_p]).drop_duplicates("track_key")
        rejected["pool_cap"] = int(len(df) - len(kept))
        df = kept.drop(columns=["_m"])
    total = float(df["duration_sec"].sum())
    if total < spec.duration_sec - tolerance_sec:
        status = Status.UNMET
    elif relaxations:
        status = Status.FALLBACK
    else:
        status = Status.OK
    df = df.sort_values("track_key")
    cands = [Candidate(track_key=r.track_key, artist_key=r.artist_key, duration_sec=int(round(r.duration_sec)),
                       M_raw=None if pd.isna(r.M_raw) else round(float(r.M_raw), 6))
             for r in df.itertuples()]
    return CandidateSet(status=status, candidates=cands, rejected_counts=rejected, relaxations=relaxations)


# ---------------------------------------------------------------- 합성 데이터

def _spec(mood=None, duration_min=30, exclude=(), purpose="everyday", seeds=()):
    v = SessionVersions(user_id="u", as_of="2025-01-01", profile_version=None, request_version=1,
                        data_version="synthetic", model_version=None, config_version="test")
    return RequestSpec(intent="recommend", mood=Mood(**(mood or {})), context=None, duration_sec=duration_min * 60,
                       novelty=0.3, exclude_artist_keys=list(exclude), defaulted_fields=[], versions=v,
                       purpose=purpose, seed_artist_keys=list(seeds))


def _synthetic_frame(n_artists=60, per_artist=5, seed=7) -> pd.DataFrame:
    """합성 카탈로그 (실데이터 아님). 무드 동점대·청취자 수 동점·태그 결측·prior 미관측·카탈로그 행 순서 섞임 포함."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_artists):
        tagless = a % 7 == 0
        status = "unobserved" if a % 5 == 0 else ("low_support" if a % 11 == 0 else "observed")
        base = rng.uniform(0, 1, 3).round(2)
        for j in range(per_artist):
            rows.append(dict(
                track_key=f"tr:syn{a:03d}{j}", artist_key=f"syn:a{a:03d}", artist_name=f"Synthetic {a}",
                duration_sec=float(180 + (a * 7 + j * 13) % 120), match_status="synthetic",
                tags=None if tagless else (["indie"] if a % 2 else np.array(["rock", "pop"], dtype=object)),
                valence=None if tagless else float(base[0]), energy=None if tagless else float(base[1]),
                acousticness=None if tagless else float(base[2]),
                n_users=int(rng.integers(1, 6)),            # 일부러 동점이 많게
                prior_status=status,
            ))
    df = pd.DataFrame(rows)
    df.loc[3, "duration_sec"] = None
    df.loc[8, "match_status"] = "ambiguous"
    df = pd.concat([df, df.iloc[[20]].assign(duration_sec=999.0)], ignore_index=True)    # 중복 track_key
    return df.sample(frac=1.0, random_state=3).reset_index(drop=True)                   # 행 순서 섞기


SYN = _synthetic_frame()
FX = FixtureDataSource().catalog()
FX_DUP = FixtureDataSource(with_duplicate=True).catalog()
PRIORITY = {f"syn:a{a:03d}": round(((a * 37) % 17) / 17, 3) for a in range(0, 60, 2)}
FX_PRIORITY = {"fx:a01": 0.9, "fx:a04": 0.8, "fx:a06": 0.5, "fx:a03": 0.1}


def _same(a: CandidateSet, b: CandidateSet) -> bool:
    return (a.status == b.status and [c.model_dump() for c in a.candidates] == [c.model_dump() for c in b.candidates]
            and a.rejected_counts == b.rejected_counts and a.relaxations == b.relaxations)


LEGACY_CASES = list(itertools.product(
    [None, {"energy": 0.3}, {"valence": 0.4, "energy": 0.4, "acousticness": 0.6}],
    [5, 120],
    [(), ("fx:a02", "syn:a001")],
    [None, ["rock", "acoustic"]],
    [False, True],
    [None, 7, 40, 4000],
))


@pytest.mark.parametrize("catalog_name", ["fixture", "fixture_dup", "synthetic"])
def test_legacy_default_identical_to_original(catalog_name):
    cat = {"fixture": FX, "fixture_dup": FX_DUP, "synthetic": SYN}[catalog_name]
    prio = PRIORITY if catalog_name == "synthetic" else FX_PRIORITY
    for mood, dur, excl, tags, use_p, max_pool in LEGACY_CASES:
        cfg = dict(CFG, max_pool=max_pool)
        spec = _spec(mood, dur, excl)
        ap = prio if use_p else None
        old = _original_search_candidates(spec, cat, cfg, 120, tags, ap)
        new = search_candidates(spec, cat, cfg, 120, tags, ap)
        assert _same(old, new), (catalog_name, mood, dur, excl, tags, use_p, max_pool)
        # everyday 목적 설정·알려진 키를 넘겨도 기존과 같다
        new2 = search_candidates(spec, cat, cfg, 120, exclude_tags=tags, artist_priority=ap,
                                 known_artist_keys={"fx:a01"}, known_track_keys={"tr:fx011"},
                                 purpose_cfg=PURPOSES, artist_similarity={"fx:a02": 0.5}, prior_status={})
        assert _same(old, new2)
        assert all(c.source is None for c in new.candidates)


def test_default_config_is_fill_and_legacy_still_selectable():
    assert S["candidates"]["pool_policy"] == "fill" and float(S["candidates"]["unobserved_reserve"]) == 0.0
    assert search_candidates(_spec(), FX, S["candidates"]).diagnostics["policy"]["pool_policy"] == "fill"
    assert search_candidates(_spec(), FX, CFG).diagnostics["policy"]["pool_policy"] == "legacy"


def test_cfg_without_new_keys_still_works():
    cfg = {k: v for k, v in CFG.items() if k not in ("pool_policy", "unobserved_reserve")}
    assert _same(search_candidates(_spec(), FX, cfg), _original_search_candidates(_spec(), FX, cfg))


# ---------------------------------------------------------------- fill

def test_legacy_loses_half_without_profile_and_fill_reaches_max_pool():
    cfg = dict(CFG, max_pool=100)
    legacy = search_candidates(_spec(), SYN, cfg)
    assert len(legacy.candidates) < 100                     # 두 절반이 겹쳐 풀이 줄어드는 기존 동작 (재현)
    fill = search_candidates(_spec(), SYN, dict(cfg, pool_policy="fill"))
    assert len(fill.candidates) == 100
    assert fill.rejected_counts["pool_cap"] == fill.diagnostics["pool"]["eligible"] - 100
    assert {c.source for c in fill.candidates} == {"popularity"}
    # 무드 없음 + 프로필 없음: 청취자 수 상위가 남는다 (동점은 track_key)
    elig = SYN[~SYN.track_key.duplicated(keep=False) & (SYN.match_status != "ambiguous") & SYN.duration_sec.notna()]
    top = elig.sort_values(["n_users", "track_key"], ascending=[False, True]).head(100)
    assert {c.track_key for c in fill.candidates} == set(top.track_key)


def test_fill_with_profile_merges_taste_popularity_and_tops_up():
    cfg = dict(CFG, max_pool=80, pool_policy="fill")
    r = search_candidates(_spec(), SYN, cfg, artist_priority=PRIORITY)
    assert len(r.candidates) == 80
    srcs = {c.source for c in r.candidates}
    assert {"popularity", "taste"} <= srcs and srcs <= {"popularity", "taste", "fill"}
    assert len({c.track_key for c in r.candidates}) == 80


def test_fill_is_independent_of_catalog_row_order():
    cfg = dict(CFG, max_pool=60, pool_policy="fill")
    a = search_candidates(_spec(), SYN, cfg, artist_priority=PRIORITY)
    b = search_candidates(_spec(), SYN.iloc[::-1].reset_index(drop=True), cfg, artist_priority=PRIORITY)
    assert _same(a, b)


def test_fill_reports_shortage_when_eligible_below_max_pool():
    r = search_candidates(_spec(), FX, dict(CFG, max_pool=4000, pool_policy="fill"))
    pool = r.diagnostics["pool"]
    assert not pool["cap_applied"] and pool["kept"] == len(r.candidates) == pool["eligible"] < 4000
    assert pool["shortfall"] == 4000 - pool["eligible"] and "eligible" in pool["reason"]


def test_unknown_pool_policy_rejected():
    with pytest.raises(ValueError):
        search_candidates(_spec(), FX, dict(CFG, pool_policy="bogus"))


# ---------------------------------------------------------------- S 미관측 예약

def test_unobserved_tracks_not_dropped_and_reserve_holds_slots():
    full = search_candidates(_spec(), SYN, dict(CFG, max_pool=None))
    unobs_artists = set(SYN.loc[SYN.prior_status == "unobserved", "artist_key"])
    assert any(c.artist_key in unobs_artists for c in full.candidates)      # S 가 없다고 빼지 않음
    for policy in ("legacy", "fill"):
        cfg = dict(CFG, max_pool=50, pool_policy=policy, unobserved_reserve=0.2)
        r = search_candidates(_spec(), SYN, cfg)
        res = [c for c in r.candidates if c.source == "unobserved_reserve"]
        assert len(res) == 10 and all(c.artist_key in unobs_artists for c in res)
        assert len(r.candidates) <= 50
        pool = r.diagnostics["pool"]
        assert pool["reserved_unobserved"] == 10 and pool["after"]["s_unobserved"] >= 10
        assert pool["before"]["s_unobserved"] >= pool["after"]["s_unobserved"]


def test_reserve_uses_prior_status_arg_when_column_absent():
    cat = SYN.drop(columns=["prior_status"])
    st = dict(zip(SYN.artist_key, SYN.prior_status))
    st = {k: v for k, v in st.items() if v != "unobserved"}               # prior 에 없음 = 미관측
    r = search_candidates(_spec(), cat, dict(CFG, max_pool=50, pool_policy="fill", unobserved_reserve=0.1),
                          prior_status=st)
    assert r.diagnostics["policy"]["prior_status_source"] == "arg"
    assert sum(c.source == "unobserved_reserve" for c in r.candidates) == 5
    none = search_candidates(_spec(), cat, dict(CFG, max_pool=50, pool_policy="fill", unobserved_reserve=0.1))
    assert none.diagnostics["policy"]["prior_status_source"] == "unavailable"
    assert "reserve_note" in none.diagnostics["pool"] and len(none.candidates) == 50


def test_low_support_counts_as_observed():
    cat = pd.DataFrame([dict(track_key=f"t{i}", artist_key=f"a{i}", duration_sec=200.0, match_status="x",
                             tags=["x"], valence=0.5, energy=0.5, acousticness=0.5, prior_status=s)
                        for i, s in enumerate(["observed", "low_support", "unobserved", None])])
    r = search_candidates(_spec(), cat, CFG)
    assert r.diagnostics["attributes"]["input"]["s_unobserved"] == 2


# ---------------------------------------------------------------- 목적

def test_discovery_drops_known_artists_or_records_unavailable():
    known = {"fx:a01", "fx:a02"}
    r = search_candidates(_spec(purpose="discovery"), FX, CFG, known_artist_keys=known, purpose_cfg=PURPOSES)
    assert r.candidates and not any(c.artist_key in known for c in r.candidates)
    assert r.rejected_counts["purpose_known_artist"] > 0
    u = search_candidates(_spec(purpose="discovery"), FX, CFG, known_artist_keys=None, purpose_cfg=PURPOSES)
    assert any(c.artist_key in known for c in u.candidates)
    assert any("known_unavailable" in n for n in u.diagnostics["purpose"]["notes"])


def test_replay_keeps_only_known_tracks_or_unmet():
    known = {"tr:fx011", "tr:fx012", "tr:fx041"}
    r = search_candidates(_spec(purpose="replay", duration_min=5), FX, CFG, known_track_keys=known,
                          purpose_cfg=PURPOSES["replay"])
    assert {c.track_key for c in r.candidates} == known
    u = search_candidates(_spec(purpose="replay"), FX, CFG, known_track_keys=None, purpose_cfg=PURPOSES)
    assert u.candidates == [] and u.status == Status.UNMET
    assert "known_unavailable" in u.diagnostics["purpose"]["unmet_reason"]


def test_artist_focus_seed_plus_similar():
    sim = {"fx:a04": 0.9, "fx:a06": 0.8, "fx:a10": 0.7, "fx:a01": 1.0, "fx:a05": float("nan"), "fx:zz": 0.99}
    cfg_p = dict(PURPOSES["artist_focus"], similar_artists=2)
    r = search_candidates(_spec(purpose="artist_focus", seeds=["fx:a01"]), FX, CFG,
                          purpose_cfg=cfg_p, artist_similarity=sim)
    arts = {c.artist_key for c in r.candidates}
    assert arts == {"fx:a01", "fx:a04", "fx:a06"}                      # 중심 + 상위 2명 (카탈로그 밖·NaN 무시)
    assert all(c.source == ("seed_artist" if c.artist_key == "fx:a01" else "similar_artist") for c in r.candidates)
    assert r.diagnostics["purpose"]["similar_artists"] == ["fx:a04", "fx:a06"]
    no_sim = search_candidates(_spec(purpose="artist_focus", seeds=["fx:a01"]), FX, CFG, purpose_cfg=cfg_p)
    assert {c.artist_key for c in no_sim.candidates} == {"fx:a01"}


def test_artist_focus_without_seeds_behaves_like_everyday():
    base = search_candidates(_spec(), FX, CFG)
    r = search_candidates(_spec(purpose="artist_focus"), FX, CFG, purpose_cfg=PURPOSES)
    assert _same(base, r)
    assert any("no_seed_artists" in n for n in r.diagnostics["purpose"]["notes"])


def test_purpose_without_cfg_is_noted_not_applied():
    r = search_candidates(_spec(purpose="discovery"), FX, CFG, known_artist_keys={"fx:a01"})
    assert _same(r, search_candidates(_spec(), FX, CFG))
    assert any("purpose_cfg_missing" in n for n in r.diagnostics["purpose"]["notes"])


# ---------------------------------------------------------------- 진단

@pytest.mark.parametrize("kw", [
    dict(),
    dict(mood={"energy": 0.3}, exclude=("syn:a001",)),
    dict(mood={"valence": 0.5}, policy="fill", reserve=0.1, tags=["rock"]),
])
def test_diagnostics_stage_sums_consistent(kw):
    cfg = dict(CFG, max_pool=40, pool_policy=kw.get("policy", "legacy"), unobserved_reserve=kw.get("reserve", 0.0))
    r = search_candidates(_spec(kw.get("mood"), exclude=kw.get("exclude", ())), SYN, cfg,
                          exclude_tags=kw.get("tags"), artist_priority=PRIORITY)
    d = r.diagnostics
    st = d["stages"]
    assert st[0]["before"] == len(SYN) == d["attributes"]["input"]["tracks"]
    for a, b in zip(st, st[1:]):
        assert a["after"] == b["before"]
    for s in st:
        assert s["before"] - s["removed"] == s["after"] and s["removed"] >= 0
        assert 0 <= s["removed_tag_missing"] <= s["removed"] and 0 <= s["removed_s_unobserved"] <= s["removed"]
    assert st[-1]["after"] == len(r.candidates) == d["attributes"]["output"]["tracks"]
    names = [s["stage"] for s in st]
    assert names[:4] == ["duplicate_track_key", "unclear_match", "duration_missing", "excluded_artist"]
    assert names[-3:] == ["mood_unknown", "mood_mismatch", "pool_cap"]
    for s in st:                                     # 적용된 단계의 removed 는 rejected_counts 와 같다
        if s["applied"] and s["stage"] in r.rejected_counts:
            assert r.rejected_counts[s["stage"]] == s["removed"]
    tm = sum(s["removed_tag_missing"] for s in st)
    assert d["attributes"]["input"]["tag_missing"] - tm == d["attributes"]["output"]["tag_missing"]


def test_diagnostics_show_tag_missing_lost_at_mood_unknown():
    r = search_candidates(_spec({"energy": 0.5}), SYN, dict(CFG, max_pool=None))
    mu = next(s for s in r.diagnostics["stages"] if s["stage"] == "mood_unknown")
    assert mu["removed_tag_missing"] > 0 and mu["after_tag_missing"] == 0
