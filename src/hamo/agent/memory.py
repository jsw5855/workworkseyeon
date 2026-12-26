"""MemoryAgent — 사용자가 '앞으로 계속' 적용하길 원하는 선호를 기억한다 (장기 기억).

저장 항목 (runs/memory/<user 해시>.json):
  exclude_tags, exclude_genres(표시 이름), exclude_genre_tags({표시 이름: 태그})  — 장르 제외. 후보 단계에서 실제로 뺀다
  exclude_artist_names                     — 아티스트 제외 (카탈로그에서 찾은 이름만 저장)
  duration_min, novelty                    — 새 추천의 기본값
  like_genres, like_artist_names           — "나는 재즈를 좋아해" 처럼 직접 말한 좋아하는 것
위 중 exclude_tags / exclude_artist_names / duration_min / novelty 만 SessionState.saved_settings 로 들어간다.

결정 (4차 감사, 작업 B):
- 좋아함(like_*)은 **랭킹에 자동 반영하지 않는다** — 모든 추천을 조용히 바꾸지 않기 위해서다. 기억 보기·취향 카드·제안 칩
  ('재즈 위주로 30분')으로만 보여 주고, 사용자가 그렇게 요청하면 그때 장르 조건으로 반영된다. 제외로 쓰는 일도 없다.
- 범위: '앞으로/항상/다음부터/매번/기억해' 처럼 계속 적용을 말한 것만 저장한다. '오늘만/이번만/이 플레이리스트에서만' 은
  저장하지 않는다(라우터가 music 으로 보냄). 곡 하나에 대한 피드백('이 곡 별로야', '이 재즈 곡 빼줘')에서 장르·아티스트
  싫음을 추론하지 않는다. 지시어('이 아티스트')는 그 글자 그대로 저장하지 않고, Concierge 가 지금 플레이리스트에서 실제
  아티스트를 찾은 경우에만 그 이름으로 저장한다.
- 장르 사전은 장르 요청과 같은 configs/genre_aliases.yaml(hamo.recommend.genre)을 쓴다. 뜻이 둘인 표현('펑크' = punk/funk)은
  저장하지 않고 되묻는다. '랩탑', '오락' 처럼 장르 글자가 다른 낱말 안에 있는 경우는 장르로 보지 않는다.
- 충돌: 새로 말한 쪽이 이긴다 (재즈 제외 중 '재즈 좋아해' → 제외를 풀고 좋아함으로, 반대도 같다). 바뀐 내용은 알린다.
- 같은 내용을 다시 말하면 중복 저장하지 않는다(파일도 다시 쓰지 않음).
- 우선순위: 지금 요청에 명시한 조건 > 이번 대화의 명시 제외 > 장기 기억 > 청취 프로필 > 시스템 기본값.
  예) 기억 '메탈 제외' + 지금 '메탈 위주로 30분' → 이번 요청만 메탈을 넣고(기억은 그대로) 그렇게 했다고 알린다 (Concierge).
- 저장은 임시 파일에 쓴 뒤 os.replace(원자적). 손상된 파일은 덮어쓰지 않는다(MemoryStoreError) — 기존 내용을 잃지 않게.
파일 이름은 user_id 해시라 원래 ID 가 경로에 드러나지 않는다.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from hamo.recommend.data import normalize_name
from hamo.recommend.genre import detect_genres, resolve

# (구) 한국어 장르 표현 → 기준 태그. settings["genres"](configs/genre_aliases.yaml)가 없을 때만 쓰는 대체 사전.
# '펑크'(punk/funk 둘 다 가능)는 넣지 않는다.
GENRE_ALIASES = {
    "메탈": "metal", "헤비메탈": "heavy metal", "힙합": "hip hop", "랩": "rap", "재즈": "jazz", "케이팝": "k-pop",
    "k팝": "k-pop", "아이돌": "k-pop", "락": "rock", "록": "rock", "발라드": "ballad", "클래식": "classical",
    "컨트리": "country", "edm": "edm", "하우스": "house", "테크노": "techno", "포크": "folk",
    "알앤비": "r&b", "r&b": "r&b", "인디": "indie", "트랩": "trap", "제이팝": "j-pop", "j팝": "j-pop", "앰비언트": "ambient",
    "일렉": "electronic", "일렉트로닉": "electronic", "댄스": "dance", "디스코": "disco", "소울": "soul", "블루스": "blues",
    "레게": "reggae", "가스펠": "gospel", "크리스마스": "christmas music", "로파이": "lo-fi",
}
# 뜻이 둘인 표현 → 되물을 문장
AMBIGUOUS = {"펑크": "'펑크'가 펑크 록(punk)인지 펑키(funk)인지 알려 주세요. 예: '앞으로 펑크 록은 빼줘'"}
_AMBIGUOUS_RE = {"펑크": re.compile(r"(?<![가-힣])펑크(?!\s*(?:록|락))")}

NEG = r"(빼줘|빼 줘|빼고|빼|제외|싫어|싫다|별로|틀지\s*마|넣지\s*마|말아\s*줘|말아줘|안\s*듣고\s*싶|듣기\s*싫|말고)"
LIKE = r"(좋아(해|해요|한다|합니다|함|하는\s*편|하거든)|최애|즐겨\s*들)"
PERSIST = r"(앞으로|항상|다음부터|다음\s*번부터|매번|언제나|기본(으로|값)|기억해)"
UNDO = r"(다시\s*(넣|포함|추가|들|틀)|빼지\s*말|제외\s*(를|는)?\s*(풀|취소|해제|없애)|도로\s*(넣|포함))"
# 곡 하나를 가리키는 말 ('이 곡', '이 재즈 곡', '두 번째 곡', '마지막 노래', '이거')
TRACK_REF = (r"(?<!\w)(이|그|저|방금|지금|아까)\s*(\S+\s*)?(곡|노래|트랙)|(첫|두|세|네|다섯|여섯|일곱|여덟|아홉|열|\d+)"
             r"\s*(번째|번)\s*(곡|노래|트랙)?|(첫|마지막)\s*(곡|노래|트랙)|(?<!\w)이거")
ARTIST_REF = r"(아티스트|가수|뮤지션|밴드|그룹)"
# '이 아티스트', '두 번째 곡 아티스트', '얘' — 이름이 아니라 지금 플레이리스트를 가리킴
DEICTIC_ARTIST = (r"(?<!\w)(이|그|저|방금|지금|아까)\s*(아티스트|가수|뮤지션|밴드|그룹|사람)|(번째|번|마지막)\s*(곡|노래)?\s*(의\s*)?"
                  r"(아티스트|가수|뮤지션|밴드)|(?<!\w)(얘|쟤)(?!\w)")
_NAME_STOP = re.compile(r"장르|음악|노래|곡|분위기|거$|것$|아까|다시|이거|그거|플레이리스트|추천|신나는|잔잔한|\d")
_ALL_CUE = re.compile(r"전부|모두|다\s*(잊|지워|지우|삭제)|전체|싹|취향|선호|설정|초기화|기억(해\s*둔|한|된|하고\s*있는)?\s*(거|것|내용)")
_FILLER = {"기억", "기억해", "기억한", "기억해둔", "둔", "한", "이전에", "예전에", "아까", "그", "좀", "다", "다시", "제발", "그냥",
           "앞으로", "내", "제", "나", "저", "거", "것", "장르", "아티스트", "가수", "기본", "값", "전에", "했던", "말한", "말했던"}
_VERB = re.compile(r"^(잊|지워|지우|삭제|없애|초기화|빼|뺀|넣|풀|취소|해제|제외|포함|좋아|싫어)")
_PARTICLE = re.compile(r"(은|는|이|가|을|를|도|만|요|으로|로|에서|의|하고)$")
# 4.5차: 좋아하는 장르·아티스트도 저장 설정으로 넘겨 실제 추천(후보 우선순위·제한적 재랭킹)에 쓴다
SAVED_KEYS = ("exclude_tags", "exclude_artist_names", "duration_min", "novelty", "like_genres", "like_artist_names")
LIST_KEYS = ("exclude_tags", "exclude_genres", "exclude_artist_names", "like_genres", "like_artist_names")


class MemoryStoreError(Exception):
    """기억 파일을 읽거나 쓸 수 없음. kind: corrupt(손상 — 덮어쓰지 않음) | unreadable | write_failed."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


@dataclass
class MemoryUpdate:
    added: dict = field(default_factory=dict)       # 새로 기억할 항목
    unresolved: list[str] = field(default_factory=list)
    message: str = ""
    genre_tags: dict = field(default_factory=dict)  # 표시 이름 → 태그 (충돌·삭제 계산용)
    ambiguous: list[str] = field(default_factory=list)   # 되물어야 하는 표현 (저장 안 함)
    deictic: str | None = None                      # "exclude_artist" | "like_artist": '이 아티스트' 같은 지시어
    scope_note: str | None = None                   # "track": 곡 하나에 대한 말이라 저장하지 않음


def expand_tag(base: str, vocab: list[str]) -> list[str]:
    """'metal' → 어휘 중 단어 단위로 metal 을 포함하는 태그 전부 (death metal, metalcore 는 제외하지 않음: 단어 경계)."""
    pat = re.compile(rf"(^|[\s/-]){re.escape(base)}($|[\s/-])")
    out = sorted({t for t in vocab if pat.search(t)} | ({base} if base in vocab else set()))
    return out or [base]


def _fallback_genres() -> list[dict]:
    by: dict[str, dict] = {}
    for ko, base in GENRE_ALIASES.items():
        g = by.setdefault(base, {"key": base, "label": ko, "aliases": [base], "tags": [base], "family": True})
        g["aliases"].append(ko)
    return list(by.values())


def _uniq(xs, key=lambda x: x) -> list:
    seen, out = set(), []
    for x in xs:
        k = key(x)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def _clean(raw) -> dict:
    """파일 내용 검사: 알려진 키·올바른 형식만 남긴다 (손으로 고친 파일이 추천을 깨지 않게)."""
    if not isinstance(raw, dict):
        raise ValueError("not an object")
    out: dict = {}
    for k in LIST_KEYS:
        v = raw.get(k)
        if isinstance(v, list):
            vals = [str(x) for x in v if isinstance(x, (str, int, float)) and str(x).strip()]
            key = normalize_name if k.endswith("artist_names") else (lambda x: x)
            vals = _uniq(vals, key)
            if vals:
                out[k] = sorted(vals) if k == "exclude_tags" else vals
    gt = raw.get("exclude_genre_tags")
    if isinstance(gt, dict):
        out["exclude_genre_tags"] = {str(a): sorted({str(t) for t in b}) for a, b in gt.items() if isinstance(b, list)}
    d = raw.get("duration_min")
    if isinstance(d, (int, float)) and not isinstance(d, bool) and 1 <= d <= 600:
        out["duration_min"] = d
    n = raw.get("novelty")
    if isinstance(n, (int, float)) and not isinstance(n, bool) and 0 <= n <= 1:
        out["novelty"] = n
    if isinstance(raw.get("updated_at"), str):
        out["updated_at"] = raw["updated_at"]
    return out


def same_memory(a: dict, b: dict) -> bool:
    strip = lambda m: {k: v for k, v in m.items() if k != "updated_at"}  # noqa: E731
    return strip(a) == strip(b)


class MemoryAgent:
    name = "memory"

    def __init__(self, settings: dict, root: Path):
        self.dir = root / settings.get("assistant", {}).get("memory_dir", "runs/memory")
        self.genres: list[dict] = list(settings.get("genres") or []) or _fallback_genres()
        self._by_key = {g["key"]: g for g in self.genres}

    # ------------------------------------------------------------------ 파일
    # 4.5차: 같은 프로세스(Streamlit 탭·스레드)에서 같은 사용자 기억의 읽기-수정-쓰기를 직렬화한다.
    # 원자적 교체(os.replace)는 '반쯤 쓴 파일'만 막고 갱신 손실은 막지 못한다. 프로세스가 여럿이면 이 잠금은 효과 없음(문서화).
    _locks: dict[str, threading.RLock] = {}
    _locks_guard = threading.Lock()

    @contextmanager
    def lock(self, user_id: str):
        key = os.path.normcase(os.path.abspath(self._path(user_id)))   # resolve() 는 경합 중 다른 형태의 경로를 돌려줘 잠금이 갈라진 적 있음(재현)
        with MemoryAgent._locks_guard:
            lk = MemoryAgent._locks.setdefault(key, threading.RLock())
        with lk:
            yield

    def _path(self, user_id: str) -> Path:
        h = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
        return self.dir / f"{h}.json"

    def read(self, user_id: str) -> tuple[dict, str | None]:
        """(기억, 오류). 오류: None | corrupt | unreadable. 예외를 던지지 않는다 (세션 시작·화면 표시가 멈추지 않게)."""
        p = self._path(user_id)
        try:
            if not p.exists():
                return {}, None
            return _clean(json.loads(p.read_text(encoding="utf-8"))), None
        except (ValueError, UnicodeDecodeError):        # JSONDecodeError 는 ValueError
            return {}, "corrupt"
        except OSError:
            return {}, "unreadable"

    def load(self, user_id: str) -> dict:
        return self.read(user_id)[0]

    def save(self, user_id: str, mem: dict) -> dict:
        """원자적 저장 (임시 파일 → os.replace). 실패하면 MemoryStoreError, 기존 파일은 그대로."""
        mem = {**_clean(mem), "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        p = self._path(user_id)
        tmp = p.with_name(f"{p.stem}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(mem, ensure_ascii=False, indent=1), encoding="utf-8")
            for k in range(5):                     # Windows: 다른 쪽이 잠깐 파일을 열고 있으면 PermissionError → 짧게 재시도
                try:
                    os.replace(tmp, p)
                    break
                except PermissionError:
                    if k == 4:
                        raise
                    time.sleep(0.02 * (k + 1))
        except OSError as e:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise MemoryStoreError("write_failed", type(e).__name__) from e
        return mem

    def forget(self, user_id: str) -> None:
        p = self._path(user_id)
        try:
            if p.exists():
                p.unlink()
        except OSError as e:
            raise MemoryStoreError("write_failed", type(e).__name__) from e

    @staticmethod
    def as_saved_settings(mem: dict) -> dict:
        return {k: copy.deepcopy(mem[k]) for k in SAVED_KEYS if k in mem}

    # ------------------------------------------------------------------ 장르
    def genres_in(self, text: str, available) -> list[tuple[str, str, list[str]]]:
        """문장 속 장르 표현 → [(사전 key, 표시 이름, 태그)]. 태그 = 사전 태그 ∪ 카탈로그/어휘에서 확장한 태그."""
        avail = frozenset(str(x).lower() for x in available)
        out = []
        for k in detect_genres(text, self.genres):
            g = self._by_key.get(k)
            if g is None:
                continue
            tags, labels, _, _ = resolve([k], self.genres, avail)
            want = [" ".join(str(x).lower().split()) for x in g.get("tags", [])]
            out.append((k, labels[0] if labels else g.get("label", k), sorted(set(tags) | set(want))))
        return out

    def positive_genres(self, text: str, available) -> list[tuple[str, str, list[str]]]:
        """부정('메탈 빼고')이 붙지 않은 장르 언급만 (B5: 지금 그 장르를 원한다고 말했는지)."""
        t = re.sub(r"(\S+)\s*(?:은|는|이|가|을|를|도)?\s*" + NEG, " ", text)
        return self.genres_in(t, available)

    def genre_key(self, label: str) -> str:
        hit = detect_genres(label, self.genres)
        return hit[0] if hit else label.strip().lower()

    @staticmethod
    def ambiguous_in(text: str) -> list[str]:
        return [w for w, p in _AMBIGUOUS_RE.items() if p.search(text)]

    # ------------------------------------------------------------------ 추출
    def extract(self, text: str, vocab: list[str], known_artists: set[str] | None = None) -> MemoryUpdate:
        """문장에서 기억할 선호를 뽑는다. 장르 사전에 없는 '빼줘' 대상은 아티스트 이름 후보로 둔다(카탈로그 대조는 Concierge).
        되돌리기('다시 넣어줘')·곡 하나에 대한 말은 저장 대상이 아니다."""
        t = text.strip()
        low = t.lower()
        up = MemoryUpdate()
        if re.search(UNDO, t):
            return up
        m = re.search(r"(\d{1,3})\s*분", t)
        if m and re.search(r"기본|항상|앞으로|매번|다음부터", t):
            up.added["duration_min"] = int(m.group(1))
        if re.search(r"새로운|새\s*(곡|노래)|안\s*들어본|처음\s*듣", t) and re.search(r"많이|위주|자주|더", t):
            up.added["novelty"] = 0.6
        elif re.search(r"익숙한|아는\s*(곡|노래)|들었던", t) and re.search(r"위주|많이|더", t):
            up.added["novelty"] = 0.15
        if re.search(TRACK_REF, t) and not re.search(ARTIST_REF, t):
            up.scope_note = "track"           # 곡 하나 → 장르·아티스트 싫음/좋음을 추론하지 않는다
            return up
        up.ambiguous = self.ambiguous_in(t)
        found = self.genres_in(t, vocab)
        negated = re.search(NEG, t) is not None
        liked = re.search(LIKE, t) is not None or (re.search(PERSIST, t) is not None and re.search(r"위주|많이|자주", t)
                                                   is not None and bool(found))
        if negated:
            tags: list[str] = []
            labels: list[str] = []
            for _, label, gt in found:
                tags += gt
                labels.append(label)
                up.genre_tags[label] = gt
            have = set(tags)
            for tag in sorted(vocab, key=len, reverse=True):          # 영어 태그를 그대로 쓴 경우
                tl = str(tag).lower()
                if len(tl) >= 3 and tl not in have and re.search(rf"(^|\s){re.escape(tl)}(\s|$|은|는|이|가|도)", low):
                    tags.append(tl)
                    labels.append(tl)
                    up.genre_tags[tl] = [tl]
                    have.add(tl)
            if tags:
                up.added["exclude_tags"] = sorted(set(tags))
                up.added["exclude_genres"] = _uniq(labels)
            elif not up.ambiguous:
                if re.search(DEICTIC_ARTIST, t):
                    up.deictic = "exclude_artist"
                elif name := self._name_before(t, NEG):
                    up.added["exclude_artist_names"] = [name]
        elif liked:
            if found:
                up.added["like_genres"] = _uniq(label for _, label, _ in found)
                for _, label, gt in found:
                    up.genre_tags[label] = gt
            elif re.search(LIKE, t) and not up.ambiguous:
                if re.search(DEICTIC_ARTIST, t):
                    up.deictic = "like_artist"
                elif name := self._name_before(t, LIKE):
                    up.added["like_artist_names"] = [name]
        if up.ambiguous:
            up.unresolved += up.ambiguous
            up.message = " ".join(AMBIGUOUS[w] for w in up.ambiguous)
        return up

    @staticmethod
    def _name_before(t: str, verb: str) -> str | None:
        """'앞으로 X 노래는 빼줘' / '나는 X를 좋아해' → X. 일반 낱말·지시어·숫자가 섞이면 이름으로 보지 않는다."""
        mm = re.search(r"(.+?)\s*(?:노래|곡)?\s*(?:은|는|이|가|도|을|를)?\s*(?:정말|진짜|너무|많이|엄청|꼭)?\s*" + verb, t)
        if not mm:
            return None
        name = re.sub(r"^((앞으로(는)?|항상|다음부터|매번|언제나|나는|난|저는|전|내가|제가)\s*)+", "", mm.group(1)).strip(" '\"")
        name = re.sub(r"\s*(노래|곡)$", "", name).strip(" '\"")
        if not name or _NAME_STOP.search(name) or re.search(TRACK_REF, name) or re.search(DEICTIC_ARTIST, name):
            return None
        return name

    # ------------------------------------------------------------------ 병합·삭제 (순수 함수: 파일은 save 가 쓴다)
    def merged(self, mem: dict, up: MemoryUpdate) -> tuple[dict, list[str]]:
        """기억 + 새 항목 → (새 기억, 바뀐 점 안내). 충돌은 새로 말한 쪽이 이긴다. 중복은 합친다."""
        new = copy.deepcopy(_clean(mem)) if mem else {}
        notes: list[str] = []
        a = up.added
        if a.get("exclude_tags"):
            labels = a.get("exclude_genres") or a["exclude_tags"][:3]
            for label in labels:
                if self._drop_label(new, "like_genres", label):
                    notes.append(f"'{label}'은(는) 좋아하는 장르에서 빼고 제외로 바꿨어요")
            new["exclude_tags"] = sorted(set(new.get("exclude_tags", [])) | set(a["exclude_tags"]))
            new["exclude_genres"] = _uniq(new.get("exclude_genres", []) + list(labels), self.genre_key)
            gt = new.setdefault("exclude_genre_tags", {})
            for label in labels:
                gt[label] = sorted(set(gt.get(label, [])) | set(up.genre_tags.get(label, a["exclude_tags"])))
        if a.get("like_genres"):
            for label in a["like_genres"]:
                if self._drop_exclusion(new, label, up.genre_tags.get(label, [])):
                    notes.append(f"'{label}' 제외를 풀고 좋아하는 장르로 바꿨어요")
            new["like_genres"] = _uniq(new.get("like_genres", []) + a["like_genres"], self.genre_key)
        for k, other, msg in (("exclude_artist_names", "like_artist_names", "좋아하는 아티스트에서 빼고 제외로 바꿨어요"),
                              ("like_artist_names", "exclude_artist_names", "제외를 풀고 좋아하는 아티스트로 바꿨어요")):
            for name in a.get(k, []):
                if self._drop_name(new, other, name):
                    notes.append(f"'{name}'은(는) {msg}")
                new[k] = _uniq(new.get(k, []) + [name], normalize_name)
        for k, fmt in (("duration_min", "기본 길이 {}분 → {}분"), ("novelty", "새 곡 비율 기본값 {}% → {}%")):
            if k in a:
                old = new.get(k)
                if old is not None and old != a[k]:
                    conv = (lambda x: x) if k == "duration_min" else (lambda x: round(x * 100))
                    notes.append(fmt.format(conv(old), conv(a[k])) + "으로 바꿨어요")
                new[k] = a[k]
        return _clean(new), notes

    def removal_targets(self, text: str, mem: dict, available) -> tuple[str, dict]:
        """'잊어줘'·'다시 넣어줘' → ("all" | "items" | "missing", 지울 항목). 무엇을 지울지 말했는데 기억에 없으면 missing
        (전부 지우지 않는다). 항목: exclude_genres / like_genres(표시 이름), *_artist_names, duration_min, novelty."""
        t = text.strip()
        undo = re.search(UNDO, t) is not None
        like_only = re.search(r"좋아", t) is not None and not undo
        excl_only = undo or (re.search(r"제외|빼|싫|넣어|포함", t) is not None and not like_only)
        items: dict = {}
        named = self.genres_in(t, available)
        named_keys = {k for k, _, _ in named}
        for key, scope in (("exclude_genres", not like_only), ("like_genres", not excl_only)):
            if scope:
                hit = [lab for lab in mem.get(key, []) if self.genre_key(lab) in named_keys]
                if hit:
                    items[key] = hit
        nt = normalize_name(t)
        for key, scope in (("exclude_artist_names", not like_only), ("like_artist_names", not excl_only)):
            if scope:
                hit = [n for n in mem.get(key, []) if normalize_name(n) and normalize_name(n) in nt]
                if hit:
                    items[key] = hit
        if re.search(r"길이|\d+\s*분", t) and "duration_min" in mem:
            items["duration_min"] = True
        if re.search(r"새\s*곡|새로운|신곡|비율|익숙", t) and "novelty" in mem:
            items["novelty"] = True
        if items:
            return "items", items
        if named:
            return "missing", {"genres": [lab for _, lab, _ in named]}
        if undo:                                      # '아까 뺀 장르 다시 넣어줘' (이름 없음) → 기억된 제외 전체
            if re.search(ARTIST_REF, t) and mem.get("exclude_artist_names"):
                return "items", {"exclude_artist_names": list(mem["exclude_artist_names"])}
            if mem.get("exclude_genres") or mem.get("exclude_tags"):
                return "items", {"exclude_genres": list(mem.get("exclude_genres", [])) or list(mem["exclude_tags"])}
            return "missing", {}
        if _ALL_CUE.search(t):
            return "all", {}
        rest = []
        for tok in re.split(r"[\s,.!?~]+", t):
            tok = _PARTICLE.sub("", tok)
            if tok and tok not in _FILLER and not _VERB.match(tok):
                rest.append(tok)
        return ("missing", {"words": rest}) if rest else ("all", {})

    def without(self, mem: dict, items: dict) -> tuple[dict, list[str]]:
        """기억에서 항목 삭제 → (새 기억, 지운 것 설명)."""
        new = copy.deepcopy(_clean(mem)) if mem else {}
        said: list[str] = []
        for label in items.get("exclude_genres", []):
            if self._drop_exclusion(new, label, []):
                said.append(f"'{label}' 제외")
        for label in items.get("like_genres", []):
            if self._drop_label(new, "like_genres", label):
                said.append(f"좋아하는 장르 '{label}'")
        for key, word in (("exclude_artist_names", "제외"), ("like_artist_names", "좋아함")):
            for name in items.get(key, []):
                if self._drop_name(new, key, name):
                    said.append(f"아티스트 '{name}' {word}")
        if items.get("duration_min") and new.pop("duration_min", None) is not None:
            said.append("기본 길이")
        if items.get("novelty") and new.pop("novelty", None) is not None:
            said.append("새 곡 비율 기본값")
        return _clean(new), said

    def _drop_label(self, mem: dict, key: str, label: str) -> bool:
        k = self.genre_key(label)
        before = mem.get(key, [])
        after = [x for x in before if self.genre_key(x) != k]
        if len(after) != len(before):
            mem[key] = after
            return True
        return False

    def _drop_exclusion(self, mem: dict, label: str, tags: list[str]) -> bool:
        """장르 제외 하나를 푼다: 표시 이름과 그 장르의 태그(다른 남은 제외 장르와 겹치는 태그는 유지)."""
        k = self.genre_key(label)
        gt: dict = mem.get("exclude_genre_tags", {})
        mine = [lab for lab in gt if self.genre_key(lab) == k]
        drop = set(tags) | {t for lab in mine for t in gt[lab]}
        if not drop:                       # 예전 형식(태그 대응 없음): 사전으로 다시 계산
            g = self._by_key.get(k)
            want = [" ".join(str(x).lower().split()) for x in (g or {}).get("tags", [])] or [label.lower()]
            pats = [re.compile(rf"(^|[\s/-]){re.escape(w)}($|[\s/-])") for w in want]
            drop = {t for t in mem.get("exclude_tags", []) if any(p.search(t) for p in pats)}
        keep_other = {t for lab, ts in gt.items() if self.genre_key(lab) != k for t in ts}
        drop -= keep_other
        changed = self._drop_label(mem, "exclude_genres", label)
        for lab in mine:
            gt.pop(lab, None)
        before = mem.get("exclude_tags", [])
        after = [t for t in before if t not in drop]
        if len(after) != len(before):
            mem["exclude_tags"] = after
            changed = True
        return changed

    @staticmethod
    def _drop_name(mem: dict, key: str, name: str) -> bool:
        n = normalize_name(name)
        before = mem.get(key, [])
        after = [x for x in before if normalize_name(x) != n]
        if len(after) != len(before):
            mem[key] = after
            return True
        return False

    def apply(self, user_id: str, up: MemoryUpdate) -> dict:
        """파일 기억에 새 항목을 합쳐 저장한다. 손상된 파일은 덮어쓰지 않는다(MemoryStoreError). 바뀐 게 없으면 쓰지 않는다."""
        with self.lock(user_id):
            mem, err = self.read(user_id)
            if err:
                raise MemoryStoreError(err)
            new, _ = self.merged(mem, up)
            if up.added and not same_memory(new, mem):
                return self.save(user_id, new)
            return mem

    @staticmethod
    def describe(mem: dict) -> list[str]:
        out = []
        if mem.get("exclude_tags"):
            tags = mem["exclude_tags"]
            shown = mem.get("exclude_genres") or tags[:4]
            out.append("빼는 장르: " + ", ".join(shown) + " (비슷한 하위 장르 포함)")
        if mem.get("exclude_artist_names"):
            out.append("빼는 아티스트: " + ", ".join(mem["exclude_artist_names"]))
        if mem.get("like_genres"):
            out.append("좋아하는 장르: " + ", ".join(mem["like_genres"]) + " (평소 추천에서 일부 곡을 앞쪽에 섞어요)")
        if mem.get("like_artist_names"):
            out.append("좋아하는 아티스트: " + ", ".join(mem["like_artist_names"]) + " (평소 추천에서 일부 곡을 앞쪽에 섞어요)")
        if mem.get("duration_min"):
            out.append(f"기본 길이: {mem['duration_min']}분")
        if mem.get("novelty") is not None:
            out.append(f"새 곡 비율 기본값: {round(mem['novelty'] * 100)}%")
        return out
