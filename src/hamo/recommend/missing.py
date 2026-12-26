"""P 결측(태그 없는) 후보 처리 정책 A~F (pipeline audit 2차 E13, 결정 대기).

서비스 랭커(ranker.score_and_rank)와 오프라인 재현이 같은 정의를 쓰도록 순수·결정적 함수로 분리했다.
2차 실험 러너(artifacts/pipeline_audit/phase2/run_phase2.py::demo_missing_service)의 정의와 같다.

입력은 한 요청의 후보 배열이다 (길이 N, 모두 같은 순서).
- R    : 기존 규칙(A)의 결합 점수. 정상 후보 = w·P* + (1-w)·S*, 결측 후보 = S*.
- S    : S* (정규화된 지속 점수).
- P    : P* (결측은 NaN).
- miss : P 결측 후보 표시 (bool). 프로필 자체가 없으면 전부 결측이라 정책은 아무것도 바꾸지 않는다.
- base : 기존 정렬 순서 (점수 내림차순 + tie-break). D·F 의 '같은 점수 안 순서'는 이 순서를 따른다.
- tie  : 후보별 tie-break 키 (정렬 키의 두 번째 항목). 기존 = track_key.

정책:
- A s_only     : 기존 그대로 (결측 후보는 S* 만).
- B neutral    : 결측 후보 P* = 0.5 로 보고 w·0.5 + (1-w)·S*.
- C rescale    : 결측 후보의 S* 를 정상 후보 R 의 평균·표준편차에 맞춰 옮김.
- D interleave : 정상·결측을 각자 순위 매긴 뒤 위치 키 (순위-0.5)/개수 로 교차 (후보 비율대로 섞임).
- E impute     : 요청 안 정상 후보로 P* ~ 1 + S* + 인기 백분위 최소제곱 → 결측 후보 P* 추정, [0,1] 로 자름.
- F cap_share  : A 순서를 유지하되 앞 p 개 중 결측 ≤ round(cap_scale × 후보 결측 비율 × p). 결측 후보는 뒤로 미룰 뿐 제거하지 않는다.
                 cap_scale 기본 1.0 = 기존 F. 최종 평가(키트 v2 valid, 아티스트 단위)에서 0.25 를 채택(configs/agent.yaml).
B·C·E 는 점수를 바꾸고 D·F 는 순서만 바꾼다(R 값은 A 그대로).
정상 후보나 결측 후보가 하나도 없거나 w ≤ 0 이면 모든 정책이 A 와 같다(2차 실험과 같은 조건).
어떤 정책도 후보를 지우지 않는다 — 결과 순서는 항상 입력 후보 전체의 순열이다.
이 정책들의 실데이터 정확도는 검증되지 않았다 (2차 보고서 §5). 구조(노출 비율)만 확인됐다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

POLICIES = ("s_only", "neutral", "rescale", "interleave", "impute", "cap_share")
SCORE_POLICIES = ("neutral", "rescale", "impute")     # 점수를 바꾸는 정책
ORDER_POLICIES = ("interleave", "cap_share")          # 순서만 바꾸는 정책


def _check(policy: str) -> None:
    if policy not in POLICIES:
        raise ValueError(f"missing_p_policy 는 {'|'.join(POLICIES)} 중 하나여야 합니다: {policy}")


def sort_order(score: Sequence[float], tie: Sequence) -> list[int]:
    """점수 내림차순, 같으면 tie 키 오름차순. 결정적."""
    return sorted(range(len(score)), key=lambda i: (-score[i], tie[i]))


def policy_scores(policy: str, R, S, P, miss, w: float, pop=None) -> tuple[np.ndarray, dict]:
    """B·C·E 의 바뀐 점수 (그 밖의 정책은 R 그대로). 반환: (점수 배열, 정보 dict)."""
    _check(policy)
    R = np.asarray(R, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    miss = np.asarray(miss, dtype=bool)
    out = R.copy()
    info: dict = {"applied": False}
    if policy not in SCORE_POLICIES or not _active(miss, w):
        return out, info
    comp = ~miss
    info["applied"] = True
    if policy == "neutral":
        out[miss] = w * 0.5 + (1 - w) * S[miss]
    elif policy == "rescale":
        # 2차 정의와 같다. 단 결측 S* 가 (부동소수 오차 수준으로) 모두 같으면 평균으로 둔다 (잡음 증폭 방지)
        sd = S[miss].std()
        dev = S[miss] - S[miss].mean()
        out[miss] = (dev / sd if sd > 1e-12 else np.zeros_like(dev)) * R[comp].std() + R[comp].mean()
    else:  # impute
        P = np.asarray(P, dtype=np.float64)
        pop_arr = None if pop is None else np.asarray(pop, dtype=np.float64)
        use_pop = pop_arr is not None and bool(np.all(np.isfinite(pop_arr)))
        cols_c = [np.ones(int(comp.sum())), S[comp]]
        cols_m = [np.ones(int(miss.sum())), S[miss]]
        if use_pop:
            cols_c.append(pop_arr[comp])
            cols_m.append(pop_arr[miss])
        beta, *_ = np.linalg.lstsq(np.column_stack(cols_c), P[comp], rcond=None)
        ph = np.clip(np.column_stack(cols_m) @ beta, 0, 1)
        out[miss] = w * ph + (1 - w) * S[miss]
        # 인기 정보가 없는 후보가 있으면 값을 지어내지 않고 S* 만으로 회귀한다
        info["impute_features"] = ["S", "popularity"] if use_pop else ["S"]
        info["impute_coef"] = [float(b) for b in beta]
    return out, info


def _active(miss: np.ndarray, w: float) -> bool:
    return bool(miss.any() and (~miss).any() and w > 0)


def interleave_order(R, S, miss, base: Sequence[int], tie: Sequence) -> list[int]:
    """D: 정상 후보는 R, 결측 후보는 S* 순위로 각자 줄 세운 뒤 위치 키 (순위-0.5)/개수 로 합친다.
    같은 점수 안 순서는 base 순서, 두 목록의 위치 키가 같으면 tie 키 순."""
    miss = np.asarray(miss, dtype=bool)
    R = np.asarray(R, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    pos = {j: p for p, j in enumerate(base)}
    comp_ids = sorted((j for j in base if not miss[j]), key=lambda j: (-R[j], pos[j]))
    miss_ids = sorted((j for j in base if miss[j]), key=lambda j: (-S[j], pos[j]))
    key = np.empty(len(R))
    for ids in (comp_ids, miss_ids):
        for r, j in enumerate(ids):
            key[j] = -(r + 0.5) / len(ids)
    return sort_order(key, tie)


def cap_share_order(R, miss, base: Sequence[int], share: float | None = None) -> list[int]:
    """F: base(=A) 순서에서 앞 p 개 중 결측 수 ≤ floor(share·p + 0.5) 가 되게 결측 후보를 뒤로 미룬다.
    결측 후보는 점수가 정상 후보보다 '엄격히' 높고 상한에 여유가 있을 때만 먼저 나온다.
    한쪽 목록이 바닥나면 남은 쪽을 그대로 채운다 → 모든 후보가 결과에 남는다."""
    miss = np.asarray(miss, dtype=bool)
    R = np.asarray(R, dtype=np.float64)
    if share is None:
        share = float(miss.mean()) if len(miss) else 0.0
    cl = [j for j in base if not miss[j]]
    ml = [j for j in base if miss[j]]
    res: list[int] = []
    a = b = taken = 0
    for p in range(1, len(base) + 1):
        allow = math.floor(share * p + 0.5)
        nm = ml[b] if b < len(ml) else None
        nc = cl[a] if a < len(cl) else None
        if nm is not None and (nc is None or (R[nm] > R[nc] and taken < allow)):
            res.append(nm)
            b += 1
            taken += 1
        else:
            res.append(nc)
            a += 1
    return res


def check_cap_scale(cap_scale) -> float:
    """cap_share 의 결측 상한 배율. 0~1 유한값 (0 이면 정상 후보가 남아 있는 동안 결측 후보를 앞에 두지 않음)."""
    try:
        v = float(cap_scale)
    except (TypeError, ValueError):
        raise ValueError(f"missing_cap_scale 은 0~1 숫자여야 합니다: {cap_scale!r}") from None
    if not (math.isfinite(v) and 0.0 <= v <= 1.0):
        raise ValueError(f"missing_cap_scale 은 0~1 이어야 합니다: {cap_scale!r}")
    return v


def apply_missing_policy(policy: str, R, S, P, miss, w: float, tie: Sequence,
                         pop=None, cap_scale: float = 1.0) -> tuple[list[int], np.ndarray, dict]:
    """정책을 적용한 최종 순서(입력 인덱스 순열)와 후보별 점수(R 필드에 넣을 값), 정보 dict.
    cap_scale: cap_share 전용 결측 상한 배율 (상한 = cap_scale × 후보 결측 비율). 1.0 = 기존 동작. 다른 정책에는 영향 없음."""
    _check(policy)
    cap_scale = check_cap_scale(cap_scale)
    R = np.asarray(R, dtype=np.float64)
    miss = np.asarray(miss, dtype=bool)
    base = sort_order(R, tie)
    scores, info = policy_scores(policy, R, S, P, miss, w, pop)
    if policy in SCORE_POLICIES:
        order = sort_order(scores, tie) if info["applied"] else base
    elif policy in ORDER_POLICIES and _active(miss, w):
        info["applied"] = True
        if policy == "interleave":
            order = interleave_order(R, S, miss, base, tie)
        else:
            share = cap_scale * float(miss.mean())
            order = cap_share_order(R, miss, base, share=share)
            info.update(cap_scale=cap_scale, cap_share=share)
    else:
        order = base
    if sorted(order) != list(range(len(R))):     # 방어: 어떤 정책도 후보를 지우거나 중복시키면 안 된다
        raise AssertionError("결측 정책이 후보 집합을 바꿨습니다")
    info["policy"] = policy
    return order, scores, info


def exposure(order: Sequence[int], miss, ks: Sequence[int] = (10, 50)) -> dict:
    """결측 후보 노출: 후보군 비율, 상위 k 비율, 노출비(상위 k / 후보군). 후보군 결측이 0 이면 노출비 None."""
    miss = np.asarray(miss, dtype=bool)
    n = len(order)
    pool = float(miss.mean()) if n else 0.0
    out: dict = {"n": n, "n_missing": int(miss.sum()), "pool_share": pool}
    for k in ks:
        top = list(order[:k])
        s = float(miss[top].mean()) if top else None
        out[f"top{k}_share"] = s
        out[f"top{k}_ratio"] = (s / pool) if (s is not None and pool > 0) else None
    return out
