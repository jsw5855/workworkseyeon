"""플레이리스트 구성 (로드맵 §4.6). Greedy + 제약 검사 + 제한된 교체 탐색.

하드 제약: 길이 목표 ±tolerance, 곡 중복 0, 동일 아티스트 연속 0 (제외 조건은 후보 단계에서 이미 적용).
novelty 는 soft 목표 (새 곡 비율). is_new_track 이 None 인 곡은 unknown 으로 따로 센다 — 새 곡으로 단정 금지.
novelty 와 w 는 서로 연결하지 않는다.
"""

from __future__ import annotations

from hamo.schemas import ConstraintCheck, PlaylistResult, RankedCandidate, RankedCandidates, RequestSpec, Status


def _novelty(sel: list[RankedCandidate]) -> tuple[float | None, int]:
    known = [x for x in sel if x.is_new_track is not None]
    unknown = len(sel) - len(known)
    if not known:
        return None, unknown
    return sum(bool(x.is_new_track) for x in known) / len(known), unknown


def _pick(pool: list[RankedCandidate], sel: list[RankedCandidate], total: int, upper: int,
          want_new: bool | None, dur: dict[str, int], max_per_artist: int | None = None) -> RankedCandidate | None:
    used = {x.track_key for x in sel}
    last_artist = sel[-1].artist_key if sel else None
    full: set[str] = set()
    if max_per_artist:
        cnt: dict[str, int] = {}
        for x in sel:
            cnt[x.artist_key] = cnt.get(x.artist_key, 0) + 1
        full = {a for a, n in cnt.items() if n >= max_per_artist}
    ok = [c for c in pool if c.track_key not in used and c.artist_key != last_artist and c.artist_key not in full
          and total + dur[c.track_key] <= upper]
    if not ok:
        return None
    if want_new is not None:
        pref = [c for c in ok if c.is_new_track is want_new]
        if pref:
            return pref[0]
    return ok[0]


def build_playlist(ranked: RankedCandidates, spec: RequestSpec, durations: dict[str, int],
                   tolerance_sec: int, novelty_tolerance: float, trace_id: str,
                   max_per_artist: int | None = None) -> PlaylistResult:
    """max_per_artist: 아티스트당 최대 곡 수 (다양성 정책, None 이면 제한 없음)."""
    # RankedCandidate 에는 길이가 없으므로 durations(track_key→sec, 후보 단계 값)를 함께 쓴다
    pool, dur = ranked.items, durations
    target, upper, lower = spec.duration_sec, spec.duration_sec + tolerance_sec, spec.duration_sec - tolerance_sec

    sel: list[RankedCandidate] = []
    total = 0
    while total < lower:
        want_new = None
        known = [x for x in sel if x.is_new_track is not None]
        if any(c.is_new_track is not None for c in pool):
            # 다음 곡을 새 곡/아는 곡 중 무엇으로 넣어야 비율이 목표에 더 가까워지는지
            n_new, n = sum(bool(x.is_new_track) for x in known), len(known) + 1
            want_new = abs((n_new + 1) / n - spec.novelty) < abs(n_new / n - spec.novelty)
        nxt = _pick(pool, sel, total, upper, want_new, dur, max_per_artist)
        if nxt is None:
            break
        sel.append(nxt)
        total += dur[nxt.track_key]

    relaxations: list[str] = []
    if sel and total < lower:
        # 제한된 넓은 탐색: 마지막 곡을 다른 후보로 바꿔 목표에 더 가까워지는지 본다
        base = total - dur[sel[-1].track_key]
        best = None
        for c in pool:
            if c.track_key in {x.track_key for x in sel[:-1]}:
                continue
            if len(sel) > 1 and c.artist_key == sel[-2].artist_key:
                continue
            t = base + dur[c.track_key]
            if t <= upper and (best is None or abs(target - t) < abs(target - best[1])):
                best = (c, t)
        if best and abs(target - best[1]) < abs(target - total):
            sel[-1], total = best
            relaxations.append("last_track_swapped_for_duration")

    ids = [x.track_key for x in sel]
    nov, unknown = _novelty(sel)
    consec = sum(a.artist_key == b.artist_key for a, b in zip(sel, sel[1:]))
    checks = [
        ConstraintCheck(name="duration_sec", target=target, actual=total, passed=abs(total - target) <= tolerance_sec),
        ConstraintCheck(name="no_duplicate_track", target=0, actual=len(ids) - len(set(ids)), passed=len(ids) == len(set(ids))),
        ConstraintCheck(name="no_consecutive_artist", target=0, actual=consec, passed=consec == 0),
        ConstraintCheck(name="novelty_ratio(soft)", target=spec.novelty, actual=None if nov is None else round(nov, 4),
                        passed=nov is not None and abs(nov - spec.novelty) <= novelty_tolerance),
    ]
    hard_ok = all(c.passed for c in checks[:3]) and bool(sel)
    return PlaylistResult(
        status=Status.OK if hard_ok else Status.UNMET, selected_ids=ids, duration_target_sec=target,
        duration_actual_sec=total, novelty_target=spec.novelty, novelty_actual=None if nov is None else round(nov, 4),
        novelty_unknown=unknown, constraints=checks, relaxations=relaxations, trace_id=trace_id,
    )
