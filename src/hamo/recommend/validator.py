"""최종 검증 (로드맵 §4.6, §5.2). 구성 단계의 자체 보고를 믿지 않고 카탈로그 기준으로 다시 센다.

errors (무결성 위반, 하나라도 있으면 결과를 내보내지 않음):
- 카탈로그에 없는 ID / 카탈로그에서 중복이라 특정 불가한 ID
- 중복 곡, 동일 아티스트 연속, 사용자 제외 아티스트 포함
- 길이 결측 곡 포함, 보고 길이와 재계산 길이 불일치
- status=OK 인데 하드 제약(길이 ±tol) 미충족 (성공 위장)
길이 미충족 자체는 결과가 UNMET 으로 정직하게 표시돼 있으면 error 가 아니라 실패한 check 로 남긴다.
"""

from __future__ import annotations

import pandas as pd

from hamo.schemas import ConstraintCheck, PlaylistResult, RequestSpec, Status, ValidationReport


def validate_playlist(result: PlaylistResult, spec: RequestSpec, catalog: pd.DataFrame,
                      tolerance_sec: int, allow_consecutive: set[str] | None = None) -> ValidationReport:
    """allow_consecutive: 사용자가 명시한 중심 아티스트(artist_focus) — 같은 아티스트 연속을 위반으로 세지 않는다."""
    errors: list[str] = []
    counts = catalog["track_key"].value_counts()
    ids = result.selected_ids

    missing = [i for i in ids if i not in counts.index]
    ambiguous = [i for i in ids if i in counts.index and counts[i] > 1]
    if missing:
        errors.append(f"카탈로그에 없는 ID: {missing}")
    if ambiguous:
        errors.append(f"카탈로그에서 중복이라 특정 불가한 ID: {ambiguous}")

    cat = catalog.drop_duplicates("track_key", keep=False).set_index("track_key")
    rows = cat.loc[[i for i in ids if i in cat.index]]
    artists = list(rows["artist_key"])

    dup = len(ids) - len(set(ids))
    if dup:
        errors.append(f"중복 곡 {dup}개")
    ok_rep = set(allow_consecutive or ())
    consec = sum(a == b and a not in ok_rep for a, b in zip(artists, artists[1:]))
    if consec:
        errors.append(f"동일 아티스트 연속 {consec}회")
    excluded = sorted(set(artists) & set(spec.exclude_artist_keys))
    if excluded:
        errors.append(f"사용자 제외 아티스트 포함: {excluded}")
    if rows["duration_sec"].isna().any():
        errors.append("길이 결측 곡 포함")
    actual = int(rows["duration_sec"].fillna(0).round().sum())   # 곡별 반올림 초 (후보 단계와 같은 규칙). 결측은 위에서 error
    if not missing and not ambiguous and actual != result.duration_actual_sec:
        errors.append(f"보고 길이 {result.duration_actual_sec}s ≠ 재계산 {actual}s")
    dur_ok = abs(actual - spec.duration_sec) <= tolerance_sec
    if result.status == Status.OK and not dur_ok:
        errors.append("status=ok 이지만 길이 제약 미충족")
    if not ids:
        errors.append("선택된 곡 없음")

    checks = [
        ConstraintCheck(name="ids_in_catalog", target=0, actual=len(missing) + len(ambiguous),
                        passed=not missing and not ambiguous),
        ConstraintCheck(name="no_duplicate_track", target=0, actual=dup, passed=dup == 0),
        ConstraintCheck(name="no_consecutive_artist", target=0, actual=consec, passed=consec == 0),
        ConstraintCheck(name="no_excluded_artist", target=0, actual=len(excluded), passed=not excluded),
        ConstraintCheck(name="duration_sec", target=spec.duration_sec, actual=actual, passed=dur_ok),
    ]
    return ValidationReport(ok=not errors, errors=errors, checks=checks)
