"""점수·랭킹 (로드맵 §4.3~§4.5, 랭킹 식 B).

R = w·P* + (1-w)·S*,  w = n/(n+k)
- S_raw: 아티스트 S_a (수축 추정). prior 에 없으면 μ 를 쓰고 status='unobserved' 로 근거 상태를 보존.
- P_raw: cosine(v_u, v_a). 프로필/벡터 없음·영벡터·태그 단어사전 불일치 → None (0 대체 금지), 그 후보는 w=0.
- 정규화: raw | percentile_rank (같은 후보 집합 내 midrank, 전부 같으면 0.5). 후보 집합이 바뀌면 값이 달라진다.
- 점수는 '좋아할 확률'이 아니다. 표시는 상대 표현만.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hamo.recommend.data import TagSpace, UserProfile
from hamo.schemas import CandidateSet, RankedCandidate, RankedCandidates, Status


def percentile_rank(values: list[float | None]) -> list[float | None]:
    idx = [i for i, v in enumerate(values) if v is not None]
    out: list[float | None] = [None] * len(values)
    if not idx:
        return out
    s = pd.Series([values[i] for i in idx], dtype=float)
    if len(idx) == 1 or s.nunique() == 1:
        for i in idx:
            out[i] = 0.5
        return out
    ranks = s.rank(method="average")      # midrank
    pct = (ranks - 1) / (len(idx) - 1)
    for i, p in zip(idx, pct):
        out[i] = float(p)
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return None
    return float(np.dot(a, b) / (na * nb))


def personal_weight(profile: UserProfile | None, tags: TagSpace | None, k: float,
                    fixed_w: float | None = None) -> tuple[float, int, str]:
    """(w, n, status). 프로필을 쓸 수 없으면 w=0 과 그 이유."""
    if profile is None:
        return 0.0, 0, "no_profile"
    if profile.profile_vec is None or not np.any(profile.profile_vec):
        return 0.0, profile.n_valid_artist_days, "no_profile_vector"
    if tags is None:
        return 0.0, profile.n_valid_artist_days, "no_tag_space"
    if profile.tag_vocab_version != tags.version:
        return 0.0, profile.n_valid_artist_days, "tag_vocab_mismatch"
    n = profile.n_valid_artist_days
    if n <= 0:
        return 0.0, n, "n_zero"
    return (fixed_w if fixed_w is not None else n / (n + k)), n, "ok"


def _top_tags(vec: np.ndarray, vocab: list[str], top: int = 5) -> set[str]:
    order = np.argsort(-vec)
    return {vocab[i] for i in order[:top] if vec[i] > 0}


def score_and_rank(cands: CandidateSet, catalog: pd.DataFrame, prior: pd.DataFrame, global_mu: float,
                   profile: UserProfile | None, tags: TagSpace | None, k: float,
                   normalization: str, config_version: str, fixed_w: float | None = None) -> tuple[RankedCandidates, dict]:
    """반환: (RankedCandidates, 요약 dict — trace/설명용 w 상태 등)."""
    if normalization not in ("raw", "percentile_rank"):
        raise ValueError(f"normalization 은 raw|percentile_rank: {normalization}")
    w_user, n_user, p_status = personal_weight(profile, tags, k, fixed_w)
    prior_idx = prior.set_index("artist_key")
    cat = catalog.drop_duplicates("track_key", keep=False).set_index("track_key")
    user_top = _top_tags(profile.profile_vec, tags.vocab) if p_status == "ok" else set()

    rows = []
    for c in cands.candidates:
        if c.artist_key in prior_idx.index:
            pr = prior_idx.loc[c.artist_key]
            S = float(pr["S_a"])
            support = {"n": int(pr["n_valid"]), "k": int(pr["k_sustained"]), "status": str(pr["prior_status"]),
                       "alpha": int(pr["alpha"]), "version": str(pr["version"])}
        else:
            S = float(global_mu)
            support = {"n": 0, "k": 0, "status": "unobserved", "alpha": None, "version": None}
        P = None
        if p_status == "ok" and c.artist_key in tags.artist_vecs:
            P = cosine(profile.profile_vec, tags.artist_vecs[c.artist_key])
        track_tags = cat.loc[c.track_key, "tags"]
        track_tags = list(track_tags) if track_tags is not None and not (isinstance(track_tags, float)) else []
        is_new_track = None if profile is None or profile.known_track_keys is None else c.track_key not in profile.known_track_keys
        is_new_artist = None if profile is None or profile.known_artist_keys is None else c.artist_key not in profile.known_artist_keys
        rows.append(dict(c=c, S=S, P=P, support=support, overlap=sorted(user_top & set(track_tags)),
                         is_new_track=is_new_track, is_new_artist=is_new_artist))

    S_vals = [r["S"] for r in rows]
    P_vals = [r["P"] for r in rows]
    if normalization == "raw":
        S_norm, P_norm = S_vals, P_vals
    else:
        S_norm, P_norm = percentile_rank(S_vals), percentile_rank(P_vals)

    items = []
    for r, sn, pn in zip(rows, S_norm, P_norm):
        w = w_user if pn is not None else 0.0
        R = w * pn + (1 - w) * sn if pn is not None else sn
        reason = None
        if pn is None:
            reason = {"ok": "artist_tag_vector_missing"}.get(p_status, p_status)
        items.append(RankedCandidate(
            track_key=r["c"].track_key, artist_key=r["c"].artist_key, S_raw=r["S"], P_raw=r["P"],
            M_raw=r["c"].M_raw, S_norm=float(sn), P_norm=pn, w=w, R=float(R), prior_support=r["support"],
            tag_overlap=r["overlap"], is_new_track=r["is_new_track"], is_new_artist=r["is_new_artist"], reason=reason,
        ))
    items.sort(key=lambda x: (-x.R, x.track_key))      # 결정적 tie-break
    status = Status.OK if p_status == "ok" else Status.FALLBACK
    summary = {"w_user": w_user, "n_user": n_user, "k": k, "w_mode": "fixed" if fixed_w is not None else "variable",
               "personal_status": p_status,
               "normalization": normalization, "n_P_null": sum(p is None for p in P_vals),
               "n_prior_unobserved": sum(r["support"]["status"] == "unobserved" for r in rows)}
    return RankedCandidates(status=status, items=items, config_version=config_version), summary
