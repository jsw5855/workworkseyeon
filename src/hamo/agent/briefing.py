"""BriefingAgent — 비서가 먼저 말을 거는 부분: 시간대 인사, 상황별 제안 칩, 결과 뒤 후속 제안. LLM 없음."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from hamo.agent.taste import TasteCard


@dataclass
class Briefing:
    daypart: str
    greeting: str
    chips: list[str] = field(default_factory=list)


class BriefingAgent:
    name = "briefing"

    def __init__(self, settings: dict):
        a = settings.get("assistant", {})
        self.name_ = a.get("name", "하모")
        self.dayparts = a.get("dayparts", [])
        self.max_chips = int(a.get("suggestions_max", 4))

    def _daypart(self, now: datetime) -> dict:
        h = now.hour
        for d in self.dayparts:
            if d["start"] <= h < d["end"] or d["start"] <= h + 24 < d["end"]:
                return d
        return {"name": "", "greeting": "안녕하세요", "chips": ["30분 플레이리스트 만들어줘"]}

    def greet(self, now: datetime | None = None, taste: TasteCard | None = None) -> Briefing:
        d = self._daypart(now or datetime.now())
        chips = list(d["chips"])
        if taste is not None and taste.top_tags:
            chips.insert(1, f"내가 좋아하는 {taste.top_tags[0][0]} 느낌으로 30분")
        msg = f"{d['greeting']}. 저는 음악 비서 {self.name_}예요. 지금 상황이나 기분을 말해 주시면 오래 두고 들을 만한 곡으로 플레이리스트를 만들어 드릴게요."
        return Briefing(d["name"], msg, chips[: self.max_chips])

    def follow_ups(self, status: str, novelty_actual: float | None, novelty_target: float | None) -> list[str]:
        if status == "clarification":
            return self.greet().chips
        chips = ["좀 더 신나게", "더 잔잔하게", "10분 더 길게", "왜 이 곡들이야?"]
        if novelty_actual is not None and novelty_target is not None and novelty_actual < novelty_target:
            chips.insert(2, "새로운 곡 위주로")
        return chips[: self.max_chips]
