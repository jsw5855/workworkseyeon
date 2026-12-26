"""후보 생성 단계 평가 (3차 D2) — '후보에 정답이 들어왔는가'와 '들어온 정답을 위로 올렸는가'를 분리한다.

정답 단위는 타입으로 고정한다.
- ArtistTruth: 아티스트 키 집합 (키트 rel_sustained/rel_discovered 처럼 '새로 발견해 계속 들은 아티스트').
- TrackTruth: 곡 키 집합 (R9 곡 단위 미래 정답).
두 단위는 섞지 않는다. 아티스트 정답을 곡 정답으로 바꾸지 않는다(그 아티스트의 어떤 곡을 좋아했는지 모름).
후보·순위 목록도 같은 단위여야 한다 (level 인자로 명시, 다르면 TruthLevelError).

지표 (사용자별 배열 + 평균)
- in_rate = |truth ∩ pool| / |truth|  (= oracle recall@pool: 어떤 랭커도 이 값을 넘을 수 없음)
- oracle recall@all = |truth ∩ universe| / |truth|  (풀 상한 등으로 자르기 전 후보 전체, 주어진 경우)
- oracle recall@K = min(|truth ∩ pool|, K) / |truth|
- 탈락 사유: 후보 밖 정답을 no_tag / no_S / both / other / unknown 으로 센다 (사유를 주지 않으면 unknown)
- 랭킹: recall@K = hits/|truth|, recall_given_in_pool@K = hits / |truth ∩ pool| (후보 안 정답만, 랭킹 단계 성능),
  efficiency@K = hits / min(|truth ∩ pool|, K)  →  recall@K = in_rate × recall_given_in_pool@K (사용자별 항등식)

R4 형식(개수만): row, n_sus_outside, n_disc_outside, n_outside_no_tag, n_outside_no_S, n_outside_both.
키 없이 개수만 있으므로 사용자별 in/out 비율과 사유별 탈락만 계산한다 (랭킹 분리는 후보 안 정답으로만).
사유 개수는 n_disc_outside(새 발견 전체, 지속 ⊂ 발견)에 대한 것으로 본다 — 합이 n_disc_outside 를 넘으면 계약 위반.

키트 v1 주의: 키트 정답(rel_*)은 키트 후보(열 번호) 안에서만 정의돼 있어 후보 안 oracle recall 은 정의상 1 이다.
후보 밖 누락은 R4 파일(또는 v2 후보 확장) 없이는 측정할 수 없다.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REASONS = ("no_tag", "no_S", "both", "other", "unknown")
R4_COLUMNS = ("row", "n_sus_outside", "n_disc_outside", "n_outside_no_tag", "n_outside_no_S", "n_outside_both")
KIT_V1_NOTE = ("키트 v1: 정답(rel_sustained/rel_discovered)은 키트 후보 열 안에서만 정의돼 있어 "
               "후보 안 oracle recall 은 정의상 1.0 이다 (후보 생성 누락은 측정 불가, R4/R1 필요).")


class TruthLevelError(TypeError):
    """정답 단위(artist/track)가 평가 대상 단위와 다르거나 섞였음."""


@dataclass(frozen=True)
class _Truth:
    """사용자 → 정답 키 집합. 정답이 없는 사용자는 빈 집합(평균에서 제외)."""
    by_user: Mapping[Hashable, frozenset] = field(default_factory=dict)
    name: str = "truth"
    level = "abstract"

    def __post_init__(self):
        object.__setattr__(self, "by_user", {u: frozenset(v) for u, v in dict(self.by_user).items()})

    def users(self) -> list:
        return list(self.by_user)

    def get(self, user) -> frozenset:
        return self.by_user.get(user, frozenset())


@dataclass(frozen=True)
class ArtistTruth(_Truth):
    level = "artist"


@dataclass(frozen=True)
class TrackTruth(_Truth):
    level = "track"


def require_level(truth, level: str) -> None:
    """truth 가 ArtistTruth/TrackTruth 이고 단위가 level 과 같은지 확인. 날 dict·다른 단위면 TruthLevelError."""
    if not isinstance(truth, (ArtistTruth, TrackTruth)):
        raise TruthLevelError(f"정답은 ArtistTruth 또는 TrackTruth 여야 합니다 (단위 명시): {type(truth).__name__}")
    if level not in ("artist", "track"):
        raise ValueError(f"level 은 artist|track: {level}")
    if truth.level != level:
        raise TruthLevelError(f"{truth.level} 단위 정답을 {level} 단위로 평가할 수 없습니다 (단위 변환 금지)")


def check_not_mixed(*truths) -> str:
    """여러 정답 객체가 모두 같은 단위인지. 다르면 TruthLevelError. 반환: 공통 단위."""
    levels = {t.level for t in truths if t is not None}
    for t in truths:
        if t is not None and not isinstance(t, (ArtistTruth, TrackTruth)):
            raise TruthLevelError(f"단위 없는 정답: {type(t).__name__}")
    if len(levels) > 1:
        raise TruthLevelError(f"정답 단위가 섞였습니다: {sorted(levels)}")
    return levels.pop() if levels else "none"


def artist_truth_to_tracks(*_a, **_k):
    """의도적으로 막아 둔 변환. 아티스트 정답은 곡 정답이 아니다."""
    raise TruthLevelError("아티스트 단위 정답을 곡 단위 정답으로 바꾸지 않습니다 (어떤 곡인지 모름)")


def _rate(num, den):
    return float(num / den) if den else None


def _mean(a):
    a = [x for x in a if x is not None]
    return float(np.mean(a)) if a else None


def evaluate_candidates(truth, pool: Mapping[Hashable, Iterable], level: str,
                        universe: Mapping[Hashable, Iterable] | None = None,
                        reasons: Mapping[Hashable, Mapping[Hashable, str]] | None = None,
                        ranked: Mapping[Hashable, Sequence] | None = None, ks: Sequence[int] = (10, 20, 50)) -> dict:
    """truth: ArtistTruth|TrackTruth. pool: 사용자 → 랭커에 들어간 후보 키 (같은 단위). universe: 자르기 전 후보(선택).
    reasons: 사용자 → {후보 밖 정답 키: no_tag|no_S|both|other}. ranked: 사용자 → 정렬된 후보 키 목록(선택).
    반환: {"per_user": DataFrame, "summary": {...}}. 정답 없는 사용자는 제외(excluded_no_truth)."""
    require_level(truth, level)
    ks = tuple(sorted(int(k) for k in ks))
    rows = []
    excluded = 0
    for u, tset in truth.by_user.items():
        if not tset:
            excluded += 1
            continue
        P = set(pool.get(u, ()))
        U = set(universe.get(u, ())) if universe is not None else None
        if U is not None and not P <= U:
            raise ValueError(f"사용자 {u}: pool 이 universe 의 부분집합이 아님")
        inp = tset & P
        out = tset - P
        r = {"user": u, "n_truth": len(tset), "n_in_pool": len(inp), "n_out_pool": len(out),
             "in_rate": len(inp) / len(tset), "out_rate": len(out) / len(tset),
             "oracle_recall_all": (len(tset & U) / len(tset)) if U is not None else None,
             "oracle_recall_pool": len(inp) / len(tset)}
        rs = (reasons or {}).get(u, {})
        cnt = dict.fromkeys(REASONS, 0)
        for key in out:
            why = rs.get(key, "unknown")
            cnt[why if why in cnt else "other"] += 1
        r.update({f"out_{k}": v for k, v in cnt.items()})
        for k in ks:
            r[f"oracle_recall@{k}"] = min(len(inp), k) / len(tset)
        if ranked is not None:
            lst = list(ranked.get(u, ()))
            if not set(lst) <= P:
                raise ValueError(f"사용자 {u}: ranked 에 pool 밖 후보가 있음")
            for k in ks:
                hits = len(set(lst[:k]) & tset)
                r[f"recall@{k}"] = hits / len(tset)
                r[f"recall_given_in_pool@{k}"] = (hits / len(inp)) if inp else None
                r[f"efficiency@{k}"] = (hits / min(len(inp), k)) if inp else None
        rows.append(r)
    df = pd.DataFrame(rows)
    summ = {"level": level, "truth": truth.name, "users": len(df), "excluded_no_truth": excluded}
    if len(df):
        tot, tin = int(df.n_truth.sum()), int(df.n_in_pool.sum())
        summ.update({"truth_total": tot, "in_pool_total": tin, "out_pool_total": tot - tin,
                     "in_rate_micro": _rate(tin, tot), "out_rate_micro": _rate(tot - tin, tot),
                     "in_rate_macro": float(df.in_rate.mean()), "out_rate_macro": float(df.out_rate.mean()),
                     "oracle_recall_pool": float(df.oracle_recall_pool.mean()),
                     "oracle_recall_all": _mean(df.oracle_recall_all.tolist()),
                     "users_all_truth_in_pool": int((df.n_out_pool == 0).sum()),
                     "drops_by_reason": {k: int(df[f"out_{k}"].sum()) for k in REASONS},
                     "drops_by_reason_share_of_truth": {k: _rate(int(df[f"out_{k}"].sum()), tot) for k in REASONS}})
        for k in ks:
            summ[f"oracle_recall@{k}"] = float(df[f"oracle_recall@{k}"].mean())
            if ranked is not None:
                summ[f"recall@{k}"] = float(df[f"recall@{k}"].mean())
                summ[f"recall_given_in_pool@{k}"] = _mean(df[f"recall_given_in_pool@{k}"].tolist())
                summ[f"efficiency@{k}"] = _mean(df[f"efficiency@{k}"].tolist())
                summ[f"users_with_in_pool_truth@{k}"] = int(df[f"recall_given_in_pool@{k}"].notna().sum())
    return {"per_user": df, "summary": summ}


def evaluate_kit_matrix(scores: np.ndarray, relevant: list[set[int]], ks: Sequence[int] = (10, 20, 50),
                        tie: str = "legacy") -> dict:
    """키트 형식(사용자 × 후보 열, NaN = 후보 아님, 정답 = 열 번호 집합, 아티스트 단위)을 evaluate_candidates 로 평가.
    pool = 유한 점수 열. 정답이 후보 아님(이미 들은 아티스트로 마스크된 열)에 있으면 out_other 로 센다."""
    from hamo.audit.metrics import topk_legacy, topk_stable
    truth = ArtistTruth({i: r for i, r in enumerate(relevant)}, name="kit_columns")
    pool, ranked = {}, {}
    kmax = max(ks)
    for i, rel in enumerate(relevant):
        if not rel:
            continue
        ok = np.isfinite(scores[i])
        pool[i] = set(np.flatnonzero(ok).tolist())
        s = np.where(ok, scores[i], -np.inf).astype(np.float64)
        top = topk_legacy(s, kmax) if tie == "legacy" else topk_stable(s, kmax)
        ranked[i] = [int(j) for j in top if ok[j]]
    reasons = {i: {j: "other" for j in rel - pool.get(i, set())} for i, rel in enumerate(relevant) if rel}
    res = evaluate_candidates(truth, pool, "artist", reasons=reasons, ranked=ranked, ks=ks)
    res["summary"]["note"] = KIT_V1_NOTE
    res["summary"]["oracle_recall_within_kit_candidates_is_1_by_construction"] = bool(
        res["summary"].get("out_pool_total", 0) == 0)
    return res


# ---------------------------------------------------------------- R4 (개수만)
def validate_r4(df: pd.DataFrame, n_rows: int | None = None) -> list[str]:
    """R4 omitted_truth 계약 검사. 반환: 오류 문자열 목록 (비면 통과)."""
    errs = []
    miss = [c for c in R4_COLUMNS if c not in df.columns]
    if miss:
        return [f"필수 열 누락: {miss}"]
    for c in R4_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[c]):
            errs.append(f"{c}: 정수형이어야 함 ({df[c].dtype})")
    if errs:
        return errs
    if df["row"].duplicated().any():
        errs.append("row 중복")
    if (df[list(R4_COLUMNS[1:])] < 0).any().any():
        errs.append("음수 개수")
    if n_rows is not None and ((df["row"] < 0) | (df["row"] >= n_rows)).any():
        errs.append(f"row 가 0..{n_rows - 1} 범위 밖")
    if (df.n_sus_outside > df.n_disc_outside).any():
        errs.append("n_sus_outside > n_disc_outside 인 행 (지속 ⊂ 발견 위반)")
    reason_sum = df.n_outside_no_tag + df.n_outside_no_S + df.n_outside_both
    if (reason_sum > df.n_disc_outside).any():
        errs.append("사유 개수 합 > n_disc_outside 인 행")
    return errs


def evaluate_r4_counts(r4: pd.DataFrame, in_sustained: Sequence[int], in_discovered: Sequence[int],
                       ranked_hits: Mapping[str, Mapping[int, Sequence[int]]] | None = None,
                       ks: Sequence[int] = (10, 20, 50)) -> dict:
    """R4 개수 + 키트 후보 안 정답 수(행 순서 = users row)로 후보 생성 누락률을 계산 (아티스트 단위).
    ranked_hits: {"sustained"|"discovered": {K: 사용자별 상위 K 적중 수 배열(행 순서)}} — 주면 전체 recall@K 를
    '후보 안 정답 기준 recall'과 '후보 밖까지 포함한 진짜 recall'로 나눠 보고한다."""
    errs = validate_r4(r4, len(in_sustained))
    if errs:
        raise ValueError(f"R4 계약 위반: {errs}")
    n = len(in_sustained)
    r4 = r4.set_index("row").reindex(range(n))
    missing_rows = int(r4["n_disc_outside"].isna().sum())
    r4 = r4.fillna(0).astype(int)
    out = {"level": "artist", "rows": n, "rows_missing_in_r4_treated_as_zero_outside": missing_rows,
           "reason_counts_refer_to": "n_disc_outside (새 발견 전체; 지속 ⊂ 발견)", "targets": {}}
    for target, inside, col in (("sustained", np.asarray(in_sustained), "n_sus_outside"),
                                ("discovered", np.asarray(in_discovered), "n_disc_outside")):
        outside = r4[col].to_numpy()
        tot = inside + outside
        sel = tot > 0
        rate = np.where(sel, inside / np.maximum(tot, 1), np.nan)
        t = {"users_with_truth": int(sel.sum()), "truth_total": int(tot.sum()), "in_candidates_total": int(inside.sum()),
             "out_candidates_total": int(outside.sum()), "in_rate_micro": _rate(inside.sum(), tot.sum()),
             "out_rate_micro": _rate(outside.sum(), tot.sum()),
             "oracle_recall_all_macro": float(np.nanmean(rate)) if sel.any() else None,
             # 키트 정의에서는 정답 없음으로 평균에서 빠지지만 실제로는 후보 밖 정답만 있는 사용자
             "users_with_truth_only_outside": int(((inside == 0) & (outside > 0)).sum())}
        if target == "discovered":
            nt, ns, nb = (r4[c].to_numpy() for c in ("n_outside_no_tag", "n_outside_no_S", "n_outside_both"))
            other = outside - nt - ns - nb
            t["drops_by_reason"] = {"no_tag": int(nt.sum()), "no_S": int(ns.sum()), "both": int(nb.sum()),
                                    "other": int(other.sum())}
            t["drops_by_reason_share_of_truth"] = {k: _rate(v, tot.sum()) for k, v in t["drops_by_reason"].items()}
        if ranked_hits and target in ranked_hits:
            for k in ks:
                h = np.asarray(ranked_hits[target][k], dtype=float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    kit_rec = np.where(inside > 0, h / np.maximum(inside, 1), np.nan)
                    true_rec = np.where(sel, h / np.maximum(tot, 1), np.nan)
                t[f"recall@{k}_kit_definition"] = float(np.nanmean(kit_rec[inside > 0])) if (inside > 0).any() else None
                t[f"recall@{k}_including_outside_truth"] = float(np.nanmean(true_rec[sel])) if sel.any() else None
                t[f"oracle_recall@{k}_including_outside"] = float(np.nanmean(
                    np.where(sel, np.minimum(inside, k) / np.maximum(tot, 1), np.nan)[sel])) if sel.any() else None
        out["targets"][target] = t
    return out
