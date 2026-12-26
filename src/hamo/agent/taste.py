"""TasteAgent — '내 취향 알려줘'. 프로필 벡터(태그)와 실제 청취 기록으로 취향 카드를 만든다. LLM 없음.

모든 문장은 계산된 값으로만 채운다. 무드는 태그 기반 추정임을 밝힌다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hamo.recommend.data import DataSource
from hamo.recommend.ranker import personal_weight

DIMS = ("valence", "energy", "acousticness")


@dataclass
class TasteCard:
    available: bool
    top_tags: list[tuple[str, float]] = field(default_factory=list)
    top_artists: list[dict] = field(default_factory=list)
    mood: dict[str, float | None] = field(default_factory=dict)
    catalog_mood_median: dict[str, float | None] = field(default_factory=dict)
    n_valid_artist_days: int = 0
    coverage: float | None = None
    w: float = 0.0
    personal_status: str = "no_profile"
    as_of: str | None = None
    text: str = ""


def _mood_word(d: str, x: float | None, ref: float | None) -> str | None:
    if x is None or ref is None:
        return None
    hi, lo = {"valence": ("밝은", "어두운"), "energy": ("에너지 있는", "잔잔한"),
              "acousticness": ("어쿠스틱한", "전자음 위주의")}[d]
    if x > ref + 0.05:
        return hi
    if x < ref - 0.05:
        return lo
    return None


class TasteAgent:
    name = "taste"

    def __init__(self, data: DataSource, settings: dict):
        self.data = data
        self.s = settings
        self._artist_mood: pd.DataFrame | None = None

    def _artists(self) -> pd.DataFrame:
        if self._artist_mood is None:
            cat = self.data.catalog()
            g = cat.groupby("artist_key").agg(artist_name=("artist_name", "first"),
                                              **{d: (d, "mean") for d in DIMS})
            self._artist_mood = g
        return self._artist_mood

    def card(self, user_id: str, as_of: str | None = None) -> TasteCard:
        prof = self.data.profile(user_id, as_of)
        tags = self.data.tag_space()
        fixed = self.s["personal"].get("fixed_w") if self.s["personal"].get("mode") == "fixed" else None
        conf = self.s["personal"].get("confidence") if self.s["personal"].get("mode") == "confidence" else None
        w, n, st = personal_weight(prof, tags, float(self.s["personal"]["k"]), fixed, confidence=conf)
        c = TasteCard(available=prof is not None, n_valid_artist_days=n, w=w, personal_status=st,
                      as_of=prof.as_of if prof else None, coverage=prof.coverage if prof else None)
        if st == "ok":
            v = prof.profile_vec
            idx = np.argsort(-v)[:8]
            c.top_tags = [(tags.vocab[i], round(float(v[i]), 3)) for i in idx if v[i] > 0]
        arts = self._artists()
        summ = getattr(self.data, "listening_summary", None)
        top = summ(user_id, 30) if summ else None
        if top is not None and len(top):
            top = top.merge(arts, left_on="artist_key", right_index=True, how="left")
            for r in top.head(6).itertuples():
                c.top_artists.append({"artist_key": r.artist_key, "name": r.artist_name if isinstance(r.artist_name, str) else r.artist_key,
                                      "n_listens": int(r.n_listens)})
            for d in DIMS:
                x = top[[d, "n_listens"]].dropna()
                c.mood[d] = None if x.empty else round(float(np.average(x[d], weights=np.log1p(x["n_listens"]))), 3)
        c.catalog_mood_median = {d: round(float(arts[d].median()), 3) if arts[d].notna().any() else None for d in DIMS}
        c.text = self._text(c)
        return c

    @staticmethod
    def _text(c: TasteCard) -> str:
        if not c.available or (not c.top_artists and not c.top_tags):
            return ("아직 청취 기록이 거의 없어서 취향을 말하기 어려워요. 처음에는 많은 사람이 오래 듣는 곡 위주로 추천하고, "
                    "기록이 쌓이면 취향을 반영할게요.")
        lines = []
        if c.top_artists:
            lines.append("가장 많이 들은 아티스트는 " + ", ".join(a["name"] for a in c.top_artists[:3]) + "예요.")
        if c.top_tags:
            lines.append("태그로 보면 " + ", ".join(t for t, _ in c.top_tags[:4]) + " 쪽 취향이 강해요.")
        words = [w for d in DIMS if (w := _mood_word(d, c.mood.get(d), c.catalog_mood_median.get(d)))]
        if words:
            lines.append("분위기는 전체 곡 평균보다 " + ", ".join(words) + " 편이에요 (장르 태그 기반 추정).")
        if c.personal_status == "ok":
            lines.append(f"추천할 때 내 취향 비중은 {round(c.w * 100)}%, 많은 사람이 오래 듣는 정도가 나머지를 차지해요.")
        else:
            lines.append("지금은 취향 정보를 쓸 수 없어 많은 사람이 오래 듣는 곡 위주로 추천해요.")
        return " ".join(lines)
