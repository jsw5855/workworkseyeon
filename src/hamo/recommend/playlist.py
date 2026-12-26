"""플레이리스트 구성 (로드맵 §4.6). Greedy + 제약 검사 + 제한된 교체 탐색.

하드 제약: 길이 목표 ±tolerance, 곡 중복 0, 동일 아티스트 연속 0 (제외 조건은 후보 단계에서 이미 적용).
novelty 는 soft 목표 (새 곡 비율). is_new_track 이 None 인 곡은 unknown 으로 따로 센다 — 새 곡으로 단정 금지.
novelty 와 w 는 서로 연결하지 않는다.
missing_cap (3차 옵션, None = 기존): 플레이리스트 안 P 결측(후보 태그 없음) 곡의 최대 비율. 앞에서부터 고른
곡 수 p 마다 결측 곡 ≤ cap·p 를 지킨다. 그 때문에 길이 목표에 못 미치면 상한을 풀고 relaxations 에 남긴다
(조용히 실패하지 않음). 프로필 자체가 없어 모든 곡이 P 결측인 경우는 상한 대상이 아니다.
"""

from __future__ import annotations

from hamo.schemas import ConstraintCheck, PlaylistResult, RankedCandidate, RankedCandidates, RequestSpec, Status


def is_p_missing(x: RankedCandidate) -> bool:
    """후보 단위 P 결측 (태그 벡터 없음·손상). 사용자 프로필이 없어서 생긴 결측은 제외."""
    return x.P_norm is None and "profile" not in x.missing


def _novelty(sel: list[RankedCandidate]) -> tuple[float | None, int]:
    known = [x for x in sel if x.is_new_track is not None]
    unknown = len(sel) - len(known)
    if not known:
        return None, unknown
    return sum(bool(x.is_new_track) for x in known) / len(known), unknown


def _cap_blocks(c: RankedCandidate, sel: list[RankedCandidate], missing_cap: float | None) -> bool:
    if missing_cap is None or not is_p_missing(c):
        return False
    n_miss = sum(is_p_missing(x) for x in sel)
    return n_miss + 1 > missing_cap * (len(sel) + 1) + 1e-12


def _pick(pool: list[RankedCandidate], sel: list[RankedCandidate], total: int, upper: int,
          want_new: bool | None, dur: dict[str, int], max_per_artist: int | None = None,
          missing_cap: float | None = None, exempt: frozenset = frozenset()) -> RankedCandidate | None:
    used = {x.track_key for x in sel}
    last_artist = sel[-1].artist_key if sel else None
    full: set[str] = set()
    if max_per_artist:
        cnt: dict[str, int] = {}
        for x in sel:
            cnt[x.artist_key] = cnt.get(x.artist_key, 0) + 1
        full = {a for a, n in cnt.items() if n >= max_per_artist} - exempt
    ok = [c for c in pool if c.track_key not in used and (c.artist_key != last_artist or c.artist_key in exempt)
          and c.artist_key not in full
          and total + dur[c.track_key] <= upper and not _cap_blocks(c, sel, missing_cap)]
    if not ok:
        return None
    if want_new is not None:
        pref = [c for c in ok if c.is_new_track is want_new]
        if pref:
            return pref[0]
    return ok[0]


def _greedy(pool, sel, total, lower, upper, spec, dur, max_per_artist, missing_cap, exempt=frozenset(), novelty_on=True):
    while total < lower:
        want_new = None
        known = [x for x in sel if x.is_new_track is not None]
        if novelty_on and any(c.is_new_track is not None for c in pool):
            # 다음 곡을 새 곡/아는 곡 중 무엇으로 넣어야 비율이 목표에 더 가까워지는지
            n_new, n = sum(bool(x.is_new_track) for x in known), len(known) + 1
            want_new = abs((n_new + 1) / n - spec.novelty) < abs(n_new / n - spec.novelty)
        nxt = _pick(pool, sel, total, upper, want_new, dur, max_per_artist, missing_cap, exempt)
        if nxt is None:
            break
        sel.append(nxt)
        total += dur[nxt.track_key]
    return sel, total


def build_playlist(ranked: RankedCandidates, spec: RequestSpec, durations: dict[str, int],
                   tolerance_sec: int, novelty_tolerance: float, trace_id: str,
                   max_per_artist: int | None = None, missing_cap: float | None = None,
                   exempt_artists: set[str] | None = None, novelty_mode: str = "target") -> PlaylistResult:
    """max_per_artist: 아티스트당 최대 곡 수 (다양성 정책, None 이면 제한 없음).
    missing_cap: P 결측 곡 최대 비율 0~1 (None 이면 제한 없음 = 기존 동작).
    exempt_artists: 사용자가 명시한 중심 아티스트 — 일반 다양성 기본값(아티스트당 곡 수, 같은 아티스트 연속 금지)을 적용하지 않는다.
    novelty_mode: target(기존) | off — off 면 신규 비율 목표를 좇지 않는다(사용자가 비율을 말하지 않은 목적별 요청)."""
    if novelty_mode not in ("target", "off"):
        raise ValueError(f"novelty_mode 는 target|off: {novelty_mode}")
    exempt = frozenset(exempt_artists or ())
    nov_on = novelty_mode == "target"
    if missing_cap is not None and not (0.0 <= float(missing_cap) <= 1.0):
        raise ValueError(f"missing_cap 은 0~1 이어야 합니다: {missing_cap}")
    # RankedCandidate 에는 길이가 없으므로 durations(track_key→sec, 후보 단계 값)를 함께 쓴다
    pool, dur = ranked.items, durations
    target, upper, lower = spec.duration_sec, spec.duration_sec + tolerance_sec, spec.duration_sec - tolerance_sec
    relaxations: list[str] = []

    sel, total = _greedy(pool, [], 0, lower, upper, spec, dur, max_per_artist, missing_cap, exempt, nov_on)
    cap = missing_cap
    if cap is not None and total < lower:
        # 상한 때문에 길이 목표에 못 미치면 상한을 풀고 이어서 채운다 (조용히 실패하지 않음)
        n_before = len(sel)
        sel, total = _greedy(pool, sel, total, lower, upper, spec, dur, max_per_artist, None, exempt, nov_on)
        if len(sel) > n_before:
            relaxations.append(f"missing_cap_relaxed(cap={cap}, 길이 목표 위해 결측 곡 추가 {len(sel) - n_before}곡)")
            cap = None

    if sel and total < lower:
        # 제한된 넓은 탐색: 마지막 곡을 다른 후보로 바꿔 목표에 더 가까워지는지 본다
        base = total - dur[sel[-1].track_key]
        best = None
        for c in pool:
            if c.track_key in {x.track_key for x in sel[:-1]}:
                continue
            if len(sel) > 1 and c.artist_key == sel[-2].artist_key and c.artist_key not in exempt:
                continue
            if _cap_blocks(c, sel[:-1], cap):
                continue
            t = base + dur[c.track_key]
            if t <= upper and (best is None or abs(target - t) < abs(target - best[1])):
                best = (c, t)
        if best and abs(target - best[1]) < abs(target - total):
            sel[-1], total = best
            relaxations.append("last_track_swapped_for_duration")

    ids = [x.track_key for x in sel]
    nov, unknown = _novelty(sel)
    consec = sum(a.artist_key == b.artist_key and a.artist_key not in exempt for a, b in zip(sel, sel[1:]))
    checks = [
        ConstraintCheck(name="duration_sec", target=target, actual=total, passed=abs(total - target) <= tolerance_sec),
        ConstraintCheck(name="no_duplicate_track", target=0, actual=len(ids) - len(set(ids)), passed=len(ids) == len(set(ids))),
        ConstraintCheck(name="no_consecutive_artist", target=0, actual=consec, passed=consec == 0),
        ConstraintCheck(name="novelty_ratio(soft)", target=spec.novelty if nov_on else "적용 안 함(목적 우선)",
                        actual=None if nov is None else round(nov, 4),
                        passed=(not nov_on) or (nov is not None and abs(nov - spec.novelty) <= novelty_tolerance)),
    ]
    hard_ok = all(c.passed for c in checks[:3]) and bool(sel)
    return PlaylistResult(
        status=Status.OK if hard_ok else Status.UNMET, selected_ids=ids, duration_target_sec=target,
        duration_actual_sec=total, novelty_target=spec.novelty, novelty_actual=None if nov is None else round(nov, 4),
        novelty_unknown=unknown, constraints=checks, relaxations=relaxations, trace_id=trace_id,
    )


def playlist_missing_share(result: PlaylistResult, ranked: RankedCandidates) -> dict:
    """플레이리스트의 P 결측(후보 태그 없음) 곡 수·비율과 후보군 비율. 노출 진단용 (정확도 지표 아님)."""
    by_id = {x.track_key: x for x in ranked.items}
    sel = [by_id[t] for t in result.selected_ids if t in by_id]
    n_miss = sum(is_p_missing(x) for x in sel)
    pool_miss = sum(is_p_missing(x) for x in ranked.items)
    return {"n_tracks": len(sel), "n_missing": n_miss, "share": n_miss / len(sel) if sel else None,
            "pool_share": pool_miss / len(ranked.items) if ranked.items else None}
