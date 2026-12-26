"""점수·랭킹 (로드맵 §4.3~§4.5, 랭킹 식 B).

R = w·P* + (1-w)·S*,  w = n/(n+k)
- S_raw: 아티스트 S_a (수축 추정). prior 에 없으면 μ 를 쓰고 status='unobserved' 로 근거 상태를 보존.
- P_raw: cosine(v_u, v_a). 프로필/벡터 없음·영벡터·태그 단어사전 불일치 → None (0 대체 금지), 그 후보는 w=0.
  실제 cosine 0.0(태그 겹침 없음)은 유효한 값이다 — 결측과 구분한다.
- 정규화: raw | percentile_rank (같은 후보 집합 내 midrank, 전부 같으면 0.5). 후보 집합이 바뀌면 값이 달라진다.
  구현은 공통 함수 hamo.recommend.normalize (오프라인 실험과 공용). 정규화 단위는 곡 후보(기존 동작 유지).
- 점수는 '좋아할 확률'이 아니다. 표시는 상대 표현만.

3차 옵션 (policy dict, 모두 기본값 = 기존 동작. configs/agent.yaml ranking 섹션과 같은 키):
- missing_p_policy    : s_only | neutral | rescale | interleave | impute | cap_share  (hamo.recommend.missing)
- tie_break           : track_key | popularity — 같은 R 안에서만 곡 청취자 수가 많은 곡을 먼저.
- missing_cap_scale   : 0~1 (cap_share 결측 상한 = 배율 × 후보 결측 비율). 기본 1.0 = 기존 F.
                        인기는 동점 정리용일 뿐 개인 취향이 아니다. 인기 모르는 곡은 아는 곡 뒤, 그다음 track_key.
- normalization_unit  : track | artist — artist 면 S*, P* 를 고유 아티스트 단위 백분위로 (곡 수가 많은 아티스트가 분포를 끌지 않게)
- unobserved_S_policy : mu | pop_substitute — S 근거 없는(또는 손상된) 후보의 S* 를 요청 안 곡 인기 백분위로 대체.
                        대체값은 측정된 지속률이 아니다 (S_source="substitute", 설명문에서도 그렇게 말한다).
결측 상태는 RankedCandidate.missing 에 키별로 보존한다: profile / tag / S / mood / corrupt.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hamo.recommend import missing as mp
from hamo.recommend.confidence import confidence_weight
from hamo.recommend.data import TagSpace, UserProfile
from hamo.recommend.normalize import normalize_list
from hamo.schemas import CandidateSet, RankedCandidate, RankedCandidates, Status

DEFAULT_POLICY = {"missing_p_policy": "s_only", "tie_break": "track_key", "normalization_unit": "track",
                  "unobserved_S_policy": "mu", "missing_cap_scale": 1.0}
_NUMERIC = {"missing_cap_scale": mp.check_cap_scale}
_ALLOWED = {"missing_p_policy": mp.POLICIES, "tie_break": ("track_key", "popularity"),
            "normalization_unit": ("track", "artist"), "unobserved_S_policy": ("mu", "pop_substitute")}


def percentile_rank(values: list[float | None]) -> list[float | None]:
    """(midrank-1)/(N-1). None·NaN·inf 는 None. 유효 값이 1개이거나 모두 같으면 0.5."""
    return normalize_list(values, "percentile_rank")


def cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return None
    v = float(np.dot(a, b) / (na * nb))
    return v if math.isfinite(v) else None      # 벡터에 NaN/inf 가 있으면 결측으로 (NaN 이 정렬에 섞이지 않게)


def resolve_policy(policy: dict | None) -> dict:
    """policy dict → 검증된 키. 모르는 키(예: ranking.normalization)는 무시하므로 설정 섹션을 그대로 넘겨도 된다."""
    out = dict(DEFAULT_POLICY)
    for key in DEFAULT_POLICY:
        if policy and policy.get(key) is not None:
            out[key] = policy[key]
        if key in _NUMERIC:
            out[key] = _NUMERIC[key](out[key])
            continue
        if out[key] not in _ALLOWED[key]:
            raise ValueError(f"ranking.{key} 는 {'|'.join(_ALLOWED[key])} 중 하나여야 합니다: {out[key]}")
    return out


def personal_weight_detail(profile: UserProfile | None, tags: TagSpace | None, k: float,
                           fixed_w: float | None = None,
                           confidence: dict | None = None) -> tuple[float, int, str, dict | None]:
    """(w, n, status, confidence_detail). confidence 를 주면 신뢰도 모드 (hamo.recommend.confidence).
    status 는 프로필 사용 가능 여부만 뜻한다 (ok 면 P 를 계산). 신뢰도 모드의 세부 상태는 detail["status"]."""
    if fixed_w is not None and confidence is not None:
        raise ValueError("fixed_w 와 confidence 는 함께 쓸 수 없습니다 (personal.mode 하나만)")
    if fixed_w is not None and not (0.0 <= fixed_w <= 1.0):
        raise ValueError(f"fixed_w 는 0~1 이어야 합니다: {fixed_w}")
    if fixed_w is None and confidence is None and not (math.isfinite(k) and k > 0):
        raise ValueError(f"가변 가중치 k 는 0 보다 큰 유한값이어야 합니다: {k}")
    if profile is None:
        return 0.0, 0, "no_profile", None
    if profile.profile_vec is None or not np.any(profile.profile_vec):
        return 0.0, profile.n_valid_artist_days, "no_profile_vector", None
    if tags is None:
        return 0.0, profile.n_valid_artist_days, "no_tag_space", None
    if profile.tag_vocab_version != tags.version:
        return 0.0, profile.n_valid_artist_days, "tag_vocab_mismatch", None
    n = profile.n_valid_artist_days
    if n <= 0:
        return 0.0, n, "n_zero", None
    if confidence is not None:
        w, st, detail = confidence_weight(n, profile.n_artist_days_total, profile.coverage, confidence)
        return w, n, "ok", {**detail, "status": st}
    return (fixed_w if fixed_w is not None else n / (n + k)), n, "ok", None


def personal_weight(profile: UserProfile | None, tags: TagSpace | None, k: float,
                    fixed_w: float | None = None, confidence: dict | None = None) -> tuple[float, int, str]:
    """(w, n, status). 프로필을 쓸 수 없으면 w=0 과 그 이유.
    설정 오류는 ValueError: fixed_w 가 NaN/inf 이거나 [0,1] 밖, 가변 모드에서 k 가 NaN/inf 이거나 0 이하. 고정 모드에서 k 는 쓰지 않는다.
    confidence(dict) 를 주면 신뢰도 모드 — 그때도 k 인자는 쓰지 않고 confidence["k"] 를 쓴다."""
    w, n, st, _ = personal_weight_detail(profile, tags, k, fixed_w, confidence)
    return w, n, st


def _top_tags(vec: np.ndarray, vocab: list[str], top: int = 5) -> set[str]:
    order = np.argsort(-vec)
    return {vocab[i] for i in order[:top] if vec[i] > 0}


def _popularity(cands: CandidateSet, cat: pd.DataFrame, track_popularity: dict | None) -> list[float | None]:
    """곡 인기(청취자 수). track_popularity 가 우선, 없으면 카탈로그 n_users. 모르거나 유한하지 않으면 None."""
    out: list[float | None] = []
    has_col = "n_users" in cat.columns
    for c in cands.candidates:
        if track_popularity is not None:
            v = track_popularity.get(c.track_key)
        else:
            v = cat.at[c.track_key, "n_users"] if has_col and c.track_key in cat.index else None
        try:
            v = None if v is None else float(v)
        except (TypeError, ValueError):
            v = None
        out.append(v if v is not None and math.isfinite(v) else None)
    return out


def tie_keys(track_keys: list[str], popularity: list[float | None] | None, mode: str) -> list[tuple]:
    """정렬 키의 둘째 항목. track_key 모드 = (track_key,), popularity 모드 = (인기 모름, -인기, track_key)."""
    if mode == "track_key" or popularity is None:
        return [(t,) for t in track_keys]
    return [(0, -p, t) if p is not None else (1, 0.0, t) for t, p in zip(track_keys, popularity)]


def first_track_popularity_share(items: list[RankedCandidate], popularity: dict) -> dict:
    """곡 2개 이상 아티스트 중 '순위상 첫 곡이 그 아티스트의 최다 청취자 곡'인 비율과 무작위 기준.
    두 tie_break 순서를 비교하는 진단용 (정확도 지표 아님 — 곡 단위 정답 없음). 인기 모르는 곡은 계산에서 뺀다."""
    first: dict[str, float | None] = {}
    best: dict[str, float] = {}
    cnt: dict[str, int] = {}
    for x in items:
        p = popularity.get(x.track_key)
        p = None if p is None or not math.isfinite(float(p)) else float(p)
        cnt[x.artist_key] = cnt.get(x.artist_key, 0) + 1
        if x.artist_key not in first:
            first[x.artist_key] = p
        if p is not None:
            best[x.artist_key] = max(best.get(x.artist_key, -math.inf), p)
    arts = [a for a, n in cnt.items() if n >= 2 and first[a] is not None and a in best]
    if not arts:
        return {"artists_ge2": 0, "share_first_is_most_popular": None, "chance_level": None}
    return {"artists_ge2": len(arts), "share_first_is_most_popular": sum(first[a] == best[a] for a in arts) / len(arts),
            "chance_level": float(np.mean([1 / cnt[a] for a in arts]))}


def score_and_rank(cands: CandidateSet, catalog: pd.DataFrame, prior: pd.DataFrame, global_mu: float,
                   profile: UserProfile | None, tags: TagSpace | None, k: float,
                   normalization: str, config_version: str, fixed_w: float | None = None,
                   policy: dict | None = None, track_popularity: dict | None = None,
                   confidence: dict | None = None) -> tuple[RankedCandidates, dict]:
    """반환: (RankedCandidates, 요약 dict — trace/설명용 w 상태 등).
    policy=None 또는 기본값만 있으면 기존 결과와 완전히 같다. track_popularity: track_key → 청취자 수
    (없으면 카탈로그 n_users; tie_break=popularity, impute, pop_substitute 에서만 쓴다).
    confidence: personal.confidence 설정 (personal.mode=confidence 일 때만 넘긴다)."""
    if normalization not in ("raw", "percentile_rank"):
        raise ValueError(f"normalization 은 raw|percentile_rank: {normalization}")
    if not math.isfinite(float(global_mu)):
        raise ValueError(f"global_mu 는 유한값이어야 합니다 (artist_prior 손상): {global_mu}")
    pol = resolve_policy(policy)
    if pol["unobserved_S_policy"] == "pop_substitute" and normalization == "raw":
        raise ValueError("unobserved_S_policy=pop_substitute 는 percentile_rank 정규화에서만 쓸 수 있습니다 (raw S 와 단위가 다름)")
    w_user, n_user, p_status, conf_detail = personal_weight_detail(profile, tags, k, fixed_w, confidence)
    prior_idx = prior.set_index("artist_key")
    cat = catalog.drop_duplicates("track_key", keep=False).set_index("track_key")
    user_top = _top_tags(profile.profile_vec, tags.vocab) if p_status == "ok" else set()

    rows = []
    for c in cands.candidates:
        # S_a 가 NaN/inf 인 손상 행은 근거 없음(μ, unobserved)으로 처리한다 (정렬에 NaN 이 섞이지 않게)
        pr = prior_idx.loc[c.artist_key] if c.artist_key in prior_idx.index else None
        miss: dict[str, str] = {}
        corrupt: list[str] = []
        if pr is not None and math.isfinite(float(pr["S_a"])):
            S = float(pr["S_a"])
            support = {"n": int(pr["n_valid"]), "k": int(pr["k_sustained"]), "status": str(pr["prior_status"]),
                       "alpha": int(pr["alpha"]), "version": str(pr["version"])}
        else:
            S = float(global_mu)
            support = {"n": 0, "k": 0, "status": "unobserved", "alpha": None, "version": None}
            miss["S"] = "unobserved" if pr is None else "corrupt"
            if pr is not None:
                corrupt.append("S_nonfinite")
        P = None
        if p_status != "ok":
            miss["profile"] = p_status
        elif c.artist_key not in tags.artist_vecs:
            miss["tag"] = "artist_tag_vector_missing"
        else:
            av = tags.artist_vecs[c.artist_key]
            P = cosine(profile.profile_vec, av)
            if P is None:
                if float(np.linalg.norm(av)) == 0:
                    miss["tag"] = "artist_tag_vector_zero"
                else:
                    corrupt.append("P_nonfinite")
        if c.M_raw is None:
            miss["mood"] = "not_computed"       # 무드 요청이 없거나(정상) 무드 정보 없음 — 랭커 단계에서는 구분 불가
        elif not math.isfinite(c.M_raw):
            corrupt.append("M_nonfinite")
        if corrupt:
            miss["corrupt"] = "+".join(corrupt)
        track_tags = cat.loc[c.track_key, "tags"]
        track_tags = list(track_tags) if track_tags is not None and not (isinstance(track_tags, float)) else []
        is_new_track = None if profile is None or profile.known_track_keys is None else c.track_key not in profile.known_track_keys
        is_new_artist = None if profile is None or profile.known_artist_keys is None else c.artist_key not in profile.known_artist_keys
        rows.append(dict(c=c, S=S, P=P, support=support, overlap=sorted(user_top & set(track_tags)),
                         is_new_track=is_new_track, is_new_artist=is_new_artist, miss=miss))

    n = len(rows)
    track_keys = [r["c"].track_key for r in rows]
    artist_keys = [r["c"].artist_key for r in rows]
    S_vals = [r["S"] for r in rows]
    P_vals = [r["P"] for r in rows]
    need_pop = pol["tie_break"] == "popularity" or pol["missing_p_policy"] == "impute" \
        or pol["unobserved_S_policy"] == "pop_substitute"
    pop = _popularity(cands, cat, track_popularity) if need_pop else None
    pop_pct = normalize_list(pop, "percentile_rank") if pop is not None else None
    groups = artist_keys if pol["normalization_unit"] == "artist" else None

    # S 출처: 관측 / 근거 없음(μ) / 대체(인기 백분위, 측정값 아님)
    substitute = [False] * n
    if pol["unobserved_S_policy"] == "pop_substitute":
        substitute = [("S" in r["miss"]) and pop_pct[i] is not None for i, r in enumerate(rows)]
    if normalization == "raw":
        S_norm, P_norm = S_vals, P_vals
    else:
        S_in = [None if sub else s for s, sub in zip(S_vals, substitute)]
        S_norm = normalize_list(S_in, "percentile_rank", groups)
        S_norm = [pop_pct[i] if substitute[i] else S_norm[i] for i in range(n)]
        P_norm = normalize_list(P_vals, "percentile_rank", groups)

    base_R = []
    for sn, pn in zip(S_norm, P_norm):
        w = w_user if pn is not None else 0.0
        base_R.append(w * pn + (1 - w) * sn if pn is not None else sn)

    # 결측 정책 (A 이면 기존과 같은 순서·값). 대상은 후보 단위 P 결측만 — 프로필이 없으면 모두 결측이라 정책·노출 대상 아님
    miss_mask = np.array([p is None and p_status == "ok" for p in P_norm], dtype=bool)
    ties = tie_keys(track_keys, pop, pol["tie_break"])
    P_arr = np.array([np.nan if p is None else p for p in P_norm], dtype=np.float64)
    pop_arr = None if pop_pct is None else np.array([np.nan if p is None else p for p in pop_pct], dtype=np.float64)
    order, scores, pinfo = mp.apply_missing_policy(pol["missing_p_policy"], base_R, S_norm, P_arr, miss_mask, w_user,
                                                   ties, pop_arr, cap_scale=pol["missing_cap_scale"])
    base_order = mp.sort_order(base_R, ties)

    items = []
    for i, (r, sn, pn) in enumerate(zip(rows, S_norm, P_norm)):
        w = w_user if pn is not None else 0.0
        reason = None
        if pn is None:
            reason = {"ok": "artist_tag_vector_missing"}.get(p_status, p_status)
        s_src = "substitute" if substitute[i] else ("prior_mu" if "S" in r["miss"] else "observed")
        items.append(RankedCandidate(
            track_key=r["c"].track_key, artist_key=r["c"].artist_key, S_raw=r["S"], P_raw=r["P"],
            M_raw=r["c"].M_raw, S_norm=float(sn), P_norm=pn, w=w, R=float(scores[i]), prior_support=r["support"],
            tag_overlap=r["overlap"], is_new_track=r["is_new_track"], is_new_artist=r["is_new_artist"], reason=reason,
            missing=r["miss"], S_source=s_src,
        ))
    items = [items[j] for j in order]       # 기본: (-R, track_key) 결정적 tie-break
    status = Status.OK if p_status == "ok" else Status.FALLBACK
    w_mode = "fixed" if fixed_w is not None else "confidence" if confidence is not None else "variable"
    summary = {"w_user": w_user, "n_user": n_user, "k": k, "w_mode": w_mode,
               "personal_status": p_status,
               "normalization": normalization, "n_P_null": sum(p is None for p in P_vals),
               "n_prior_unobserved": sum(r["support"]["status"] == "unobserved" for r in rows),
               # 3차 진단 (기본 정책이어도 기록)
               "ranking_policy": pol, "confidence": conf_detail, "n_candidates": n,
               "normalization_info": {"unit": pol["normalization_unit"], "method": normalization, "n_candidates": n,
                                      "n_artists": len(set(artist_keys)),
                                      "n_S_valid": sum(s is not None for s in S_norm),
                                      "n_P_valid": sum(p is not None for p in P_norm)},
               "n_S_substitute": sum(substitute),
               "n_S_corrupt": sum(r["miss"].get("S") == "corrupt" for r in rows),
               "n_P_corrupt": sum("P_nonfinite" in r["miss"].get("corrupt", "") for r in rows),
               "n_P_tag_missing": sum("tag" in r["miss"] for r in rows),
               "tie_break": {"mode": pol["tie_break"],
                             "n_popularity_known": None if pop is None else sum(p is not None for p in pop)},
               "missing_exposure": {"policy": pol["missing_p_policy"], "applied": pinfo["applied"],
                                    "before": mp.exposure(base_order, miss_mask),
                                    "after": mp.exposure(order, miss_mask),
                                    **{k_: v for k_, v in pinfo.items() if k_ not in ("applied", "policy")}}}
    return RankedCandidates(status=status, items=items, config_version=config_version), summary
