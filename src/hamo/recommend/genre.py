"""장르 중심 추천 (3차 보완). 사용자 장르 표현 → 카탈로그에 실제로 있는 MusicBrainz 태그.

- 장르 사전(configs/genre_aliases.yaml)은 표현→태그 대응만 정한다. 실제로 쓰는 태그는 **카탈로그 tags 열에 있는 것만**
  (없는 장르 태그를 만들지 않는다). family=true 면 그 태그를 단어로 포함하는 하위 태그도 포함한다(jazz → vocal jazz).
  family 가 목록이면 그 기본 태그에만 확장한다. exclude 는 확장으로 잘못 묶이는 태그를 뺀다(예: indie game soundtrack).
- 태그는 아티스트 태그라 곡 단위 장르가 아니다. 설명에도 그렇게 표시한다.
- 사전에 없는 영어 태그라도 카탈로그 태그와 정확히 같으면 그대로 쓴다(예: 취향 카드의 "alternative rock 위주로" 제안).
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Iterable

import pandas as pd

_TAGSET_CACHE: list = [None, frozenset()]      # [카탈로그 약한 참조, 태그 집합] — 같은 객체일 때만 재사용


def catalog_tags(catalog: pd.DataFrame) -> frozenset[str]:
    """카탈로그 tags 열의 고유 태그 집합. 같은 카탈로그 객체면 캐시를 쓴다(id 재사용으로 다른 카탈로그와 섞이지 않게 약한 참조로 확인)."""
    ref = _TAGSET_CACHE[0]
    if ref is not None and ref() is catalog:
        return _TAGSET_CACHE[1]
    s = set()
    for t in catalog["tags"]:
        if t is not None and not isinstance(t, float):
            s.update(str(x).lower() for x in t)
    tags = frozenset(s)
    try:
        _TAGSET_CACHE[0], _TAGSET_CACHE[1] = weakref.ref(catalog), tags
    except TypeError:                    # 약한 참조를 지원하지 않는 객체면 캐시하지 않는다
        _TAGSET_CACHE[0] = None
    return tags


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def _alias_index(genres: list[dict]) -> list[tuple[str, dict]]:
    """(정규화한 표현, 항목) — 긴 표현 먼저 (예: '케이팝' 이 '팝' 보다 먼저)."""
    out = [(_norm(a), g) for g in genres for a in [g["key"], *g.get("aliases", [])]]
    return sorted({(a, id(g)): (a, g) for a, g in out}.values(), key=lambda x: -len(x[0]))


def _boundary_ok(text: str, start: int, end: int, alias: str) -> bool:
    """영문 표현은 앞뒤 단어 경계('pop' 이 'popular' 안에서 잡히지 않게). 한글 표현은 앞 글자가 한글이 아니어야 한다
    ('록' 이 '기록' 안에서, '팝' 이 '팝콘'... 은 뒤 글자라 허용되므로 뒤쪽은 조사 결합을 위해 검사하지 않는다)."""
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    if re.search(r"[a-z]", alias):
        return not (before.isascii() and before.isalnum()) and not (after.isascii() and after.isalnum())
    if "가" <= before <= "힣":
        return False
    rest = text[end:]
    return not rest or not ("가" <= rest[0] <= "힣") or rest.startswith(_KO_SUFFIXES)


# 한글 장르 표현 뒤에 올 수 있는 말 (조사·'음악'·'위주' 등). 그 밖의 한글이 붙으면 다른 낱말로 본다 ('팝콘', '랩탑')
_KO_SUFFIXES = ("으로", "로", "을", "를", "이랑", "이", "가", "은", "는", "만", "도", "랑", "과", "와", "위주", "중심",
                "음악", "노래", "곡", "풍", "스타일", "계열", "장르", "의", "에", "좀", "같은", "처럼", "틀어", "들려",
                "추천", "플레이리스트", "리스트", "밴드", "송", "만으로", "로만")


def detect_genres(text: str, genres: list[dict]) -> list[str]:
    """문장에서 장르 표현을 찾아 사전 key 목록(등장 순)을 돌려준다. 겹치는 짧은 표현은 무시."""
    t = _norm(text)
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    for alias, g in _alias_index(genres):
        for m in re.finditer(re.escape(alias), t):
            s, e = m.span()
            if any(s < b and a < e for a, b in taken) or not _boundary_ok(t, s, e, alias):
                continue
            taken.append((s, e))
            found.append((s, g["key"]))
    keys: list[str] = []
    for _, k in sorted(found):
        if k not in keys:
            keys.append(k)
    return keys


def resolve(names: Iterable[str], genres: list[dict], available: frozenset[str]) -> tuple[list[str], list[str], list[str], dict]:
    """장르 이름(사전 key·표현·카탈로그 태그) → (태그, 표시 이름, 해석 못 한 이름, 상세).
    태그는 available(카탈로그 태그)에 있는 것만. 사전에 있지만 카탈로그에 태그가 없으면 '해석 못 함'으로 돌려준다."""
    by_alias = {a: g for a, g in _alias_index(genres)}
    tags: list[str] = []
    labels: list[str] = []
    unresolved: list[str] = []
    detail: dict = {}
    for raw in names:
        n = _norm(raw)
        g = by_alias.get(n)
        if g is None and n in available:                       # 사전에 없지만 실제 태그 이름 그대로
            g = {"key": n, "label": n, "tags": [n], "family": False}
        if g is None:
            unresolved.append(raw)
            continue
        want = [_norm(x) for x in g.get("tags", [])]
        got = [x for x in want if x in available]
        fam = g.get("family")
        bases = want if fam is True else [_norm(x) for x in fam] if isinstance(fam, list) else []
        for base in bases:                     # 하위 태그 확장은 지정한 기본 태그에만 (예: classical 만, opera 는 안 함)
            pat = re.compile(rf"(^|[\s-]){re.escape(base)}($|[\s-])")
            got += sorted(x for x in available if x != base and pat.search(x))
        excl = {_norm(x) for x in g.get("exclude", [])}
        got = [x for x in dict.fromkeys(got) if x not in excl]
        detail[g["key"]] = {"label": g.get("label", g["key"]), "requested_tags": want, "matched_tags": got}
        if not got:
            unresolved.append(raw)
            continue
        labels.append(g.get("label", g["key"]))
        tags += [x for x in got if x not in tags]
    return tags, labels, unresolved, detail


def genre_mask(catalog: pd.DataFrame, tags: Iterable[str]) -> pd.Series:
    """곡의 아티스트 태그 목록에 요청 태그가 하나라도 있으면 True (태그 없는 곡은 False — 장르를 알 수 없음)."""
    want = {_norm(t) for t in tags}

    def hit(t) -> bool:
        return t is not None and not isinstance(t, float) and any(_norm(x) in want for x in t)
    return catalog["tags"].map(hit).astype(bool)
