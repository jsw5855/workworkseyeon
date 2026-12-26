"""서비스 경로 평가 러너 (3차 D3) — 실제 서비스 함수를 그대로 호출해 정책별 구조 지표를 잰다.

    search_candidates → score_and_rank → build_playlist (→ validate_playlist)

CuratorAgent.run 과 같은 순서·인자를 쓰되, 정책(설정 덮어쓰기)마다 한 번씩 돌린다. LLM 은 쓰지 않는다.
- 다른 작업자가 추가하는 선택 인자(search_candidates 의 known_artist_keys·known_track_keys·purpose_cfg·
  artist_similarity·prior_status, score_and_rank 의 policy·track_popularity, build_playlist 의 missing_cap)는
  inspect.signature 로 지원될 때만 넘긴다.
- 기본값(configs/agent.yaml)과 다른 정책을 요청했는데 그 기능이 코드에 없으면 기존 동작으로 몰래 돌리지 않고
  run_status="feature_unavailable" 로 기록한다.
- 정답: TrackTruth(곡) 는 곡 단위로만, ArtistTruth(아티스트) 는 플레이리스트·상위 목록의 아티스트(중복 제거, 순서 유지)
  단위로만 평가한다. 둘을 한 실행에 섞으면 TruthLevelError. 정답이 없으면(데모 묶음) 구조 지표만 보고한다.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hamo.audit.candidate_eval import ArtistTruth, TrackTruth, TruthLevelError, check_not_mixed
from hamo.audit.metrics import (Timer, artist_diversity, known_share, missing_exposure, new_artist_ratio,
                                peak_memory_mb, ranked_list_metrics)

__all__ = ["RequestCase", "PolicyCase", "ServiceContext", "run_case", "evaluate_truth", "feature_report",
           "ArtistTruth", "TrackTruth", "TruthLevelError", "deep_merge"]

TOP_K = 50


@dataclass
class RequestCase:
    """요청 하나. novelty=None 이면 목적(purpose) 값 → 없으면 settings novelty_default."""
    name: str
    mood: dict = field(default_factory=dict)
    duration_sec: int = 1800
    novelty: float | None = None
    purpose: str = "everyday"
    seed_artist_keys: list[str] = field(default_factory=list)
    exclude_artist_keys: list[str] = field(default_factory=list)


@dataclass
class PolicyCase:
    """정책 하나 = 설정 덮어쓰기 (예: {"ranking": {"missing_p_policy": "interleave"}})."""
    name: str
    overrides: dict = field(default_factory=dict)


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# ---------------------------------------------------------------- 기능 확인
def _sig_has(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _src_has(module: str, token: str) -> bool:
    try:
        return token in inspect.getsource(importlib.import_module(module))
    except Exception:
        return False


def _module_exists(module: str) -> bool:
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


def _funcs():
    from hamo.recommend.candidates import search_candidates
    from hamo.recommend.playlist import build_playlist
    from hamo.recommend.ranker import score_and_rank
    return search_candidates, score_and_rank, build_playlist


def feature_checks() -> dict[tuple[str, str], tuple[bool, str]]:
    """(설정 섹션, 키) → (구현 여부, 확인 근거). 기본값과 다른 값을 요청할 때만 필요하다."""
    sc, sr, bp = _funcs()
    pol = _sig_has(sr, "policy")
    pop = _sig_has(sr, "track_popularity")
    return {
        ("candidates", "pool_policy"): (_src_has("hamo.recommend.candidates", "pool_policy"),
                                        "hamo.recommend.candidates 소스에 'pool_policy'"),
        ("candidates", "unobserved_reserve"): (_src_has("hamo.recommend.candidates", "unobserved_reserve")
                                               and _sig_has(sc, "prior_status"),
                                               "candidates 소스 'unobserved_reserve' + search_candidates(prior_status=)"),
        ("ranking", "missing_p_policy"): (pol and (_src_has("hamo.recommend.ranker", "missing_p_policy")
                                                   or _module_exists("hamo.recommend.missing")),
                                          "score_and_rank(policy=) + missing_p_policy 구현"),
        ("ranking", "tie_break"): (pol and pop and _src_has("hamo.recommend.ranker", "tie_break"),
                                   "score_and_rank(policy=, track_popularity=) + 'tie_break'"),
        ("ranking", "normalization_unit"): (pol and _src_has("hamo.recommend.ranker", "normalization_unit"),
                                            "score_and_rank(policy=) + 'normalization_unit'"),
        ("ranking", "unobserved_S_policy"): (pol and pop and _src_has("hamo.recommend.ranker", "unobserved_S_policy"),
                                             "score_and_rank(policy=, track_popularity=) + 'unobserved_S_policy'"),
        ("playlist", "missing_cap"): (_sig_has(bp, "missing_cap"), "build_playlist(missing_cap=)"),
        ("personal", "mode"): (_sig_has(sr, "confidence"), "score_and_rank(confidence=)"),
        ("purpose", "non_everyday"): (_sig_has(sc, "purpose_cfg"), "search_candidates(purpose_cfg=)"),
    }


def _leaves(d: dict, prefix=()):
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("confidence",):
            yield from _leaves(v, prefix + (k,))
        else:
            yield prefix + (k,), v


def _get(d: dict, path: tuple):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def feature_report(base_settings: dict, policy: PolicyCase, request: RequestCase | None = None,
                   checks: dict | None = None) -> list[str]:
    """요청한 정책 중 코드에 없는 기능 목록 (비면 실행 가능)."""
    checks = checks or feature_checks()
    missing = []
    for path, val in _leaves(policy.overrides):
        if len(path) != 2 or val == _get(base_settings, path):
            continue
        if path == ("personal", "mode") and val != "confidence":
            continue
        ok, why = checks.get(path, (True, ""))
        if not ok:
            missing.append(f"{'.'.join(path)}={val} ({why})")
    if request is not None and request.purpose != "everyday":
        ok, why = checks[("purpose", "non_everyday")]
        if not ok:
            missing.append(f"purpose={request.purpose} ({why})")
    return missing


# ---------------------------------------------------------------- 데이터 캐시
class ServiceContext:
    """DataSource 한 개를 한 번만 읽어 여러 실행이 공유한다 (프로필·P 순위 캐시 포함)."""

    def __init__(self, ds, settings: dict):
        self.ds = ds
        self.base = copy.deepcopy(settings)
        self.catalog = ds.catalog()
        self.prior = ds.artist_prior()
        self.mu = ds.global_mu()
        self.tags = ds.tag_space()
        cat = self.catalog.drop_duplicates("track_key", keep=False)
        self.track_keys = set(cat["track_key"])
        self.artist_keys = set(self.catalog["artist_key"])
        pop_col = "n_users" if "n_users" in cat.columns else None
        self.track_popularity = (dict(zip(cat["track_key"], cat[pop_col].astype(float))) if pop_col else None)
        self.prior_status = dict(zip(self.prior["artist_key"], self.prior["prior_status"].astype(str)))
        self._profiles: dict = {}
        self._priority: dict = {}
        self.checks = feature_checks()

    def profile(self, user_id):
        if user_id is None:
            return None
        if user_id not in self._profiles:
            self._profiles[user_id] = self.ds.profile(user_id)
        return self._profiles[user_id]

    def top_known_artist(self, user_id, in_catalog: bool = True, top: int = 200) -> str | None:
        """사용자가 가장 많이 들은 아티스트 (listening_summary, 기준 시점 이전 기록). in_catalog 면 카탈로그에 곡이 있는
        아티스트 중 최상위 (없으면 None). 순위는 self.seed_info[user_id] 에 남긴다."""
        f = getattr(self.ds, "listening_summary", None)
        if f is None or user_id is None:
            return None
        df = f(user_id, top=top)
        if df is None or df.empty:
            return None
        tagged = self.tags.artist_vecs if self.tags is not None else {}
        for rank, a in enumerate(df["artist_key"].astype(str), 1):
            if not in_catalog or a in self.artist_keys:
                self.seed_info = getattr(self, "seed_info", {})
                self.seed_info[user_id] = {"seed_rank_in_known": rank, "seed_has_tag_vector": a in tagged}
                return a
        return None

    def artist_similarity(self, seed_keys: list[str]) -> dict[str, float] | None:
        """중심 아티스트 태그 벡터와 모든 아티스트의 cosine (artist_focus 용). 태그가 없으면 None."""
        if not seed_keys or self.tags is None:
            return None
        vecs = [self.tags.artist_vecs[a] for a in seed_keys if a in self.tags.artist_vecs]
        if not vecs:
            return None
        u = np.mean(vecs, axis=0)
        if hasattr(self.tags.artist_vecs, "cosine_all"):
            return self.tags.artist_vecs.cosine_all(u)
        nu = float(np.linalg.norm(u))
        out = {}
        for a in self.tags.artist_vecs:
            v = self.tags.artist_vecs[a]
            nv = float(np.linalg.norm(v))
            if nu and nv:
                out[a] = float(np.dot(u, v) / (nu * nv))
        return out

    def artist_priority(self, user_id, s: dict):
        """CuratorAgent._artist_priority 와 같은 규칙 (SparseArtistVecs 일 때만)."""
        from hamo.recommend.data import SparseArtistVecs
        from hamo.recommend.ranker import personal_weight
        key = (user_id, s["personal"].get("mode"), s["personal"].get("fixed_w"), s["personal"].get("k"))
        if key not in self._priority:
            prof = self.profile(user_id)
            try:
                extra = {"confidence": _confidence(s)} if _sig_has(personal_weight, "confidence") else {}
                _, _, st = personal_weight(prof, self.tags, float(s["personal"]["k"]), _fixed_w(s), **extra)
            except ValueError:
                st = "config_error"
            if st != "ok" or not isinstance(self.tags.artist_vecs, SparseArtistVecs):
                self._priority[key] = None
            else:
                self._priority[key] = self.tags.artist_vecs.cosine_all(prof.profile_vec)
        return self._priority[key]


def _fixed_w(s: dict) -> float | None:
    p = s["personal"]
    return float(p["fixed_w"]) if p.get("mode") == "fixed" else None


def _confidence(s: dict) -> dict | None:
    p = s["personal"]
    return dict(p.get("confidence") or {}) if p.get("mode") == "confidence" else None


def _call(fn, args: tuple, base_kw: dict, optional_kw: dict) -> tuple[object, list[str], list[str]]:
    """optional_kw 중 fn 시그니처에 있는 것만 넘긴다. 반환: (결과, 넘긴 선택 인자, 지원 안 돼 뺀 인자)."""
    used = {k: v for k, v in optional_kw.items() if _sig_has(fn, k)}
    dropped = [k for k in optional_kw if k not in used]
    return fn(*args, **base_kw, **used), sorted(used), dropped


# ---------------------------------------------------------------- 정답 평가
def _dedup(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def evaluate_truth(user, lists: dict, truth, ctx: ServiceContext | None = None) -> dict:
    """lists: {"playlist_tracks", "playlist_artists", "top_tracks", "top_artists"} (순서 유지).
    TrackTruth → 곡 목록만, ArtistTruth → 아티스트 목록(중복 제거)만. 단위가 안 맞는 키는 TruthLevelError."""
    if truth is None:
        return {"truth_level": None, "truth_eval": "none (정답 없음, 구조 지표만)"}
    check_not_mixed(truth)
    rel = set(truth.get(user))
    if ctx is not None and rel:
        if truth.level == "track" and rel <= ctx.artist_keys and not rel & ctx.track_keys:
            raise TruthLevelError("TrackTruth 의 키가 모두 아티스트 키입니다 (단위 혼동)")
        if truth.level == "artist" and rel <= ctx.track_keys and not rel & ctx.artist_keys:
            raise TruthLevelError("ArtistTruth 의 키가 모두 곡 키입니다 (단위 혼동)")
    out = {"truth_level": truth.level, "truth_name": truth.name, "truth_n": len(rel)}
    if not rel:
        out["truth_eval"] = "user_has_no_truth (평균에서 제외)"
        return out
    if truth.level == "track":
        pl, top = lists["playlist_tracks"], lists["top_tracks"]
    else:
        pl, top = _dedup(lists["playlist_artists"]), _dedup(lists["top_artists"])
    for name, lst, k in (("playlist", pl, None), (f"top{TOP_K}", top, TOP_K)):
        m = ranked_list_metrics(lst, rel, k)
        out.update({f"{truth.level}_{name}_{key}": v for key, v in m.items()})
    out["truth_eval"] = "ok"
    return out


# ---------------------------------------------------------------- 실행
def _share(flags) -> float | None:
    flags = list(flags)
    return float(np.mean(flags)) if flags else None


def _s_unobserved(x) -> bool:
    src = getattr(x, "S_source", None)
    if src is not None:
        return src != "observed"
    return x.prior_support.get("status") == "unobserved"


def run_case(ctx: ServiceContext, user_id, user_label: str, request: RequestCase, policy: PolicyCase,
             truth=None, trace_memory: bool = True, trace_id: str = "phase3") -> dict:
    """실제 서비스 함수로 (사용자, 요청, 정책) 1회 실행 → 기록 1행 (dict)."""
    from hamo.recommend.validator import validate_playlist
    from hamo.schemas import Mood, RequestSpec, SessionVersions
    if isinstance(truth, (tuple, list)):
        check_not_mixed(*truth)
        truth = truth[0] if truth else None
    s = deep_merge(ctx.base, policy.overrides)
    rec = {"user": user_label, "request": request.name, "policy": policy.name, "purpose": request.purpose,
           "policy_overrides": json.dumps(policy.overrides, ensure_ascii=False, sort_keys=True)}
    missing = feature_report(ctx.base, policy, request, ctx.checks)
    if missing:
        rec.update(run_status="feature_unavailable", unavailable=" ; ".join(missing))
        return rec
    sc, sr, bp = _funcs()
    prof = ctx.profile(user_id)
    pcfg = (s.get("purposes") or {}).get(request.purpose, {}) or {}
    novelty = request.novelty if request.novelty is not None else (
        pcfg.get("novelty") if pcfg.get("novelty") is not None else s["novelty_default"])
    max_pa = pcfg.get("max_per_artist") or s["playlist"].get("max_per_artist")
    spec = RequestSpec(intent="recommend", mood=Mood(**request.mood), context=request.name,
                       duration_sec=int(request.duration_sec), novelty=float(novelty),
                       exclude_artist_keys=list(request.exclude_artist_keys), defaulted_fields=[],
                       versions=SessionVersions(user_id=user_label, as_of="unspecified",
                                                profile_version=None if prof is None else prof.profile_version,
                                                request_version=1, data_version=str(ctx.ds.data_version),
                                                model_version=None, config_version=s["config_version"]),
                       purpose=request.purpose, seed_artist_keys=list(request.seed_artist_keys))
    p0 = peak_memory_mb()
    try:
        with Timer(trace_memory=trace_memory) as t:
            opt_c = {"known_artist_keys": None if prof is None else prof.known_artist_keys,
                     "known_track_keys": None if prof is None else prof.known_track_keys,
                     "purpose_cfg": pcfg, "prior_status": ctx.prior_status}
            if request.purpose == "artist_focus":
                opt_c["artist_similarity"] = ctx.artist_similarity(request.seed_artist_keys)
            cands, used_c, drop_c = _call(sc, (spec, ctx.catalog, s["candidates"], s["tolerance_sec"]),
                                          {"artist_priority": ctx.artist_priority(user_id, s)}, opt_c)
            t.lap("candidates")
            ranked, rsum = None, {}
            opt_r = {"policy": s["ranking"], "track_popularity": ctx.track_popularity}
            if _confidence(s) is not None:
                opt_r["confidence"] = _confidence(s)
            (ranked, rsum), used_r, drop_r = _call(
                sr, (cands, ctx.catalog, ctx.prior, ctx.mu, prof, ctx.tags, float(s["personal"]["k"]),
                     s["ranking"]["normalization"], s["config_version"]), {"fixed_w": _fixed_w(s)}, opt_r)
            t.lap("rank")
            durations = {c.track_key: c.duration_sec for c in cands.candidates}
            pl, used_p, drop_p = _call(bp, (ranked, spec, durations, s["tolerance_sec"],
                                            s["playlist"]["novelty_tolerance"], trace_id),
                                       {"max_per_artist": max_pa}, {"missing_cap": s["playlist"].get("missing_cap")})
            t.lap("playlist")
            rep = validate_playlist(pl, spec, ctx.catalog, s["tolerance_sec"])
            t.lap("validate")
    except Exception as e:  # 실행 실패는 기록하고 다음 실행 계속
        rec.update(run_status="error", error=f"{e.__class__.__name__}: {e}")
        return rec

    items = ranked.items
    by_id = {x.track_key: x for x in items}
    sel = [by_id[t_] for t_ in pl.selected_ids if t_ in by_id]
    top = items[:TOP_K]
    pool_miss = [x.P_norm is None for x in items]
    top_miss = [x.P_norm is None for x in top]
    pl_miss = [x.P_norm is None for x in sel]
    pl_artists = [x.artist_key for x in sel]
    known_a = None if prof is None else prof.known_artist_keys
    known_t = None if prof is None else prof.known_track_keys
    div = artist_diversity(pl_artists)
    e_top = missing_exposure(top_miss, pool_miss)
    e_pl = missing_exposure(pl_miss, pool_miss)
    e_plk = missing_exposure([x.P_norm is None for x in items[:len(sel)]], pool_miss)
    seeds = set(request.seed_artist_keys)
    rec.update({
        "run_status": "ok", "candidates_status": cands.status.value, "rank_status": ranked.status.value,
        "playlist_status": pl.status.value, "validation_ok": bool(rep.ok),
        "kwargs_used": ",".join(used_c + used_r + used_p), "kwargs_unsupported": ",".join(drop_c + drop_r + drop_p),
        "personal_status": rsum.get("personal_status"), "w_user": rsum.get("w_user"),
        "novelty_target": spec.novelty, "max_per_artist": max_pa,
        "pool_size": len(cands.candidates), "pool_artists": len({c.artist_key for c in cands.candidates}),
        "pool_duration_sec": int(sum(c.duration_sec for c in cands.candidates)),
        "pool_sources": json.dumps(dict(Counter(str(c.source) for c in cands.candidates)), ensure_ascii=False),
        "rejected_counts": json.dumps(cands.rejected_counts, ensure_ascii=False, sort_keys=True),
        "relaxations": " | ".join(cands.relaxations),
        "diagnostics": json.dumps(getattr(cands, "diagnostics", {}) or {}, ensure_ascii=False, default=str),
        "pool_P_missing_share": e_top["pool_share"], "top50_P_missing_share": e_top["top_share"],
        "top50_missing_exposure_ratio": e_top["ratio"],
        "topK_playlist_len_P_missing_share": e_plk["top_share"],
        "playlist_P_missing_share": e_pl["top_share"], "playlist_missing_exposure_ratio": e_pl["ratio"],
        "pool_S_unobserved_share": _share(_s_unobserved(x) for x in items),
        "top50_S_unobserved_share": _share(_s_unobserved(x) for x in top),
        "playlist_S_unobserved_share": _share(_s_unobserved(x) for x in sel),
        "playlist_S_substitute_share": _share(getattr(x, "S_source", None) == "substitute" for x in sel),
        "playlist_tracks": len(sel), "playlist_duration_sec": pl.duration_actual_sec,
        "playlist_distinct_artists": div["distinct_artists"], "playlist_max_artist_share": div["max_artist_share"],
        "playlist_artist_gini": div["gini_exposure"],
        "top50_distinct_artists": artist_diversity([x.artist_key for x in top])["distinct_artists"],
        "pool_known_artist_share": known_share([c.artist_key for c in cands.candidates], known_a),
        "pool_known_track_share": known_share([c.track_key for c in cands.candidates], known_t),
        "playlist_known_artist_share": known_share(pl_artists, known_a),
        "playlist_known_track_share": known_share(pl.selected_ids, known_t),
        "playlist_new_artist_ratio": new_artist_ratio(pl_artists, known_a),
        "playlist_seed_artist_share": known_share(pl_artists, seeds) if seeds else None,
        "novelty_actual": pl.novelty_actual, "novelty_unknown": pl.novelty_unknown,
        "constraints_failed": ",".join(c.name for c in pl.constraints if not c.passed),
        "sec_candidates": t.laps.get("candidates"), "sec_rank": t.laps.get("rank"),
        "sec_playlist": t.laps.get("playlist"), "sec_total": t.sec,
        "tracemalloc_peak_mb": t.peak_mb, "process_peak_mb": peak_memory_mb(), "process_peak_mb_before": p0,
    })
    lists = {"playlist_tracks": list(pl.selected_ids), "playlist_artists": pl_artists,
             "top_tracks": [x.track_key for x in top], "top_artists": [x.artist_key for x in top]}
    rec.update(evaluate_truth(user_id, lists, truth, ctx))
    rec["_playlist_artists"] = pl_artists           # 집계용(전체 노출 Gini·동일 목록 비교). records_frame 에서 빠짐
    rec["_playlist_tracks"] = list(pl.selected_ids)
    for k, v in list(rec.items()):
        if isinstance(v, float) and not math.isfinite(v):
            rec[k] = None
    return rec


def records_frame(records: list[dict]) -> pd.DataFrame:
    """'_' 로 시작하는 내부 열을 뺀 DataFrame."""
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in records])
