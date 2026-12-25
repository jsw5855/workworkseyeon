"""MemoryAgent — 사용자가 '앞으로 계속' 적용하길 원하는 선호를 기억한다.

저장 항목 (SessionState.saved_settings 로 들어가 병합 우선순위 '저장 설정' 자리에 쓰인다):
  exclude_tags (장르·태그 금지), exclude_artist_names, duration_min, novelty
규칙 기반 추출이 기본이다. 추출한 내용은 사용자에게 그대로 보여 주고(무엇을 기억했는지), 언제든 '잊어줘'로 지운다.
파일 이름은 user_id 해시라 원래 ID 가 경로에 드러나지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# 한국어 장르 표현 → 태그 어휘의 기준 단어. 실제 제외 태그는 어휘에서 이 단어를 포함하는 태그로 펼친다.
GENRE_ALIASES = {
    "메탈": "metal", "헤비메탈": "heavy metal", "힙합": "hip hop", "랩": "rap", "재즈": "jazz", "케이팝": "k-pop",
    "k팝": "k-pop", "아이돌": "k-pop", "락": "rock", "록": "rock", "발라드": "ballad", "클래식": "classical",
    "컨트리": "country", "edm": "edm", "하우스": "house", "테크노": "techno", "펑크": "punk", "포크": "folk",
    "알앤비": "r&b", "r&b": "r&b", "인디": "indie", "트랩": "trap", "제이팝": "j-pop", "j팝": "j-pop", "앰비언트": "ambient",
    "일렉": "electronic", "일렉트로닉": "electronic", "댄스": "dance", "디스코": "disco", "소울": "soul", "블루스": "blues",
    "레게": "reggae", "가스펠": "gospel", "크리스마스": "christmas music", "로파이": "lo-fi",
}
NEG = r"(빼줘|빼 줘|빼고|제외|싫어|틀지\s*마|넣지\s*마|말아\s*줘|말아줘)"


@dataclass
class MemoryUpdate:
    added: dict = field(default_factory=dict)       # 새로 기억한 항목
    unresolved: list[str] = field(default_factory=list)
    message: str = ""


def expand_tag(base: str, vocab: list[str]) -> list[str]:
    """'metal' → 어휘 중 단어 단위로 metal 을 포함하는 태그 전부 (death metal, metalcore 는 제외하지 않음: 단어 경계)."""
    pat = re.compile(rf"(^|[\s/-]){re.escape(base)}($|[\s/-])")
    out = sorted({t for t in vocab if pat.search(t)} | ({base} if base in vocab else set()))
    return out or [base]


class MemoryAgent:
    name = "memory"

    def __init__(self, settings: dict, root: Path):
        self.dir = root / settings.get("assistant", {}).get("memory_dir", "runs/memory")

    def _path(self, user_id: str) -> Path:
        h = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
        return self.dir / f"{h}.json"

    def load(self, user_id: str) -> dict:
        p = self._path(user_id)
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    def save(self, user_id: str, mem: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        mem = {**mem, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self._path(user_id).write_text(json.dumps(mem, ensure_ascii=False, indent=1), encoding="utf-8")

    def forget(self, user_id: str) -> None:
        p = self._path(user_id)
        if p.exists():
            p.unlink()

    @staticmethod
    def as_saved_settings(mem: dict) -> dict:
        return {k: mem[k] for k in ("exclude_tags", "exclude_artist_names", "duration_min", "novelty") if k in mem}

    def extract(self, text: str, vocab: list[str], known_artists: set[str] | None = None) -> MemoryUpdate:
        """문장에서 기억할 선호를 뽑는다. 장르 사전에 없는 '빼줘' 대상은 아티스트 이름 후보로 둔다(카탈로그 대조는 병합 단계)."""
        t = text.strip()
        low = t.lower()
        up = MemoryUpdate()
        m = re.search(r"(\d{1,3})\s*분", t)
        if m and re.search(r"기본|항상|앞으로|매번|다음부터", t):
            up.added["duration_min"] = int(m.group(1))
        if re.search(r"새로운|새\s*(곡|노래)|안\s*들어본|처음\s*듣", t) and re.search(r"많이|위주|자주|더", t):
            up.added["novelty"] = 0.6
        elif re.search(r"익숙한|아는\s*(곡|노래)|들었던", t) and re.search(r"위주|많이|더", t):
            up.added["novelty"] = 0.15
        if re.search(NEG, t):
            tags: list[str] = []
            words: list[str] = []
            for ko, base in GENRE_ALIASES.items():
                if ko in low:
                    tags.extend(expand_tag(base, vocab))
                    words.append(ko)
            for tag in sorted(vocab, key=len, reverse=True):          # 영어 태그를 그대로 쓴 경우
                if len(tag) >= 3 and re.search(rf"(^|\s){re.escape(tag)}(\s|$|은|는|이|가|도)", low):
                    tags.append(tag)
            if tags:
                up.added["exclude_tags"] = sorted(set(tags))
                up.added["exclude_genres"] = sorted(set(words)) or sorted(set(tags))[:3]
            else:
                # "앞으로 X 는 빼줘" → X 를 아티스트 이름으로
                mm = re.search(r"(?:앞으로(?:는)?|항상|다음부터|매번)?\s*(.+?)\s*(?:노래|곡)?\s*(?:은|는|이|가|도)?\s*" + NEG, t)
                if mm:
                    name = re.sub(r"^(앞으로(는)?|항상|다음부터|매번)\s*", "", mm.group(1)).strip(" '\"")
                    if name:
                        up.added["exclude_artist_names"] = [name]
        return up

    def apply(self, user_id: str, up: MemoryUpdate) -> dict:
        mem = self.load(user_id)
        for k, v in up.added.items():
            if isinstance(v, list):
                mem[k] = sorted(set(mem.get(k, [])) | set(v))
            else:
                mem[k] = v
        if up.added:
            self.save(user_id, mem)
        return mem

    @staticmethod
    def describe(mem: dict) -> list[str]:
        out = []
        if mem.get("exclude_tags"):
            tags = mem["exclude_tags"]
            shown = mem.get("exclude_genres") or tags[:4]
            out.append("빼는 장르: " + ", ".join(shown) + f" (관련 태그 {len(tags)}개)")
        if mem.get("exclude_artist_names"):
            out.append("빼는 아티스트: " + ", ".join(mem["exclude_artist_names"]))
        if mem.get("duration_min"):
            out.append(f"기본 길이: {mem['duration_min']}분")
        if mem.get("novelty") is not None:
            out.append(f"새 곡 비율 기본값: {round(mem['novelty'] * 100)}%")
        return out
