"""RadioAgent — 곡·아티스트·분위기에서 시작하는 '비슷한 곡' 추천 (곡 라디오, 재생목록 추천곡, 처음 고를 아티스트).

LLM 을 쓰지 않는다. 아티스트 태그 벡터 cosine(비슷함)과 지속률 S_a 순위를 섞어 아티스트를 고르고,
아티스트마다 청취가 많은 곡을 꺼낸다. 기억해 둔 제외 장르·아티스트는 여기서도 지킨다.
태그가 없는 곡에서 시작하면 그 곡의 무드(장르 기반 추정)와 가까운 곡으로, 무드도 없으면 지속률 순으로 대신한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hamo.agent.orchestrator import TrackView
from hamo.recommend.data import DataSource, SparseArtistVecs, normalize_name

MOOD_DIMS = ("valence", "energy", "acousticness")


class RadioAgent:
    name = "radio"

    def __init__(self, data: DataSource, settings: dict, sim_weight: float = 0.7, tracks_per_artist: int = 5):
        self.data = data
        self.s = settings
        self.sim_weight = sim_weight          # 비슷함 : 지속률 = 0.7 : 0.3 (순위 기준)
        self.tpa = tracks_per_artist
        self._pool: pd.DataFrame | None = None
        self._mstats: dict | None = None
        self._starters: list[dict] | None = None

    # ------------------------------------------------------------------ 준비
    def pool(self) -> pd.DataFrame:
        """아티스트마다 청취가 많은 곡 상위 N개 (길이가 있는 곡만). 처음 한 번만 만든다."""
        if self._pool is None:
            c = self.data.catalog().drop_duplicates("track_key", keep=False)
            c = c[c["duration_sec"].notna() & (c["duration_sec"] > 0)]
            c = c.assign(_nl=c["n_listens"].fillna(0) if "n_listens" in c else 0.0)
            c = c.sort_values(["artist_key", "_nl"], ascending=[True, False], kind="mergesort")
            c = c.groupby("artist_key", sort=False).head(self.tpa).reset_index(drop=True)
            c["_norm"] = c["artist_name"].astype(str).map(normalize_name)
            pr = self.data.artist_prior().drop_duplicates("artist_key").set_index("artist_key")
            for col in ("S_a", "prior_status", "n_eff"):                 # 합성 데이터처럼 카탈로그에 없으면 prior 에서
                if col not in c and col in pr:
                    c[col] = c["artist_key"].map(pr[col])
            self._pool = c
        return self._pool

    def mood_stats(self) -> dict[str, tuple[float, float]]:
        if self._mstats is None:
            c = self.data.catalog()
            self._mstats = {d: (float(c[d].mean()), float(c[d].std() or 1.0)) for d in MOOD_DIMS if d in c}
        return self._mstats

    def mood_z(self, row: pd.Series) -> dict[str, float]:
        st = self.mood_stats()
        return {d: (float(row[d]) - st[d][0]) / st[d][1] for d in st if pd.notna(row.get(d))}

    def _mood_distance(self, df: pd.DataFrame, center: dict[str, float]) -> pd.Series:
        st = self.mood_stats()
        tot = pd.Series(0.0, index=df.index)
        for d, v in center.items():
            if d in st:
                tot = tot + ((df[d] - st[d][0]) / st[d][1] - v) ** 2
        return np.sqrt(tot)

    def artist_vec(self, artist_key: str) -> np.ndarray | None:
        tags = self.data.tag_space()
        if tags is None or artist_key not in tags.artist_vecs:
            return None
        v = np.asarray(tags.artist_vecs[artist_key], dtype=float)
        return v if np.any(v) else None

    def seed_vec(self, artist_keys) -> np.ndarray | None:
        """여러 아티스트 벡터의 평균 (L2 정규화 후). 하나도 없으면 None."""
        vs = []
        for a in artist_keys:
            v = self.artist_vec(a)
            if v is not None:
                vs.append(v / np.linalg.norm(v))
        return np.mean(vs, axis=0) if vs else None

    def _sims(self, vec: np.ndarray | None) -> dict[str, float]:
        tags = self.data.tag_space()
        if tags is None or vec is None or not np.any(vec):
            return {}
        av = tags.artist_vecs
        if isinstance(av, SparseArtistVecs):
            return av.cosine_all(vec)
        nv = float(np.linalg.norm(vec))
        out = {}
        for k in av:
            a = np.asarray(av[k], dtype=float)
            na = float(np.linalg.norm(a))
            if na and nv:
                out[k] = float(a @ vec / (na * nv))
        return out

    # ------------------------------------------------------------------ 추천
    def recommend(self, seed_vec: np.ndarray | None = None, *, n: int = 10, per_artist: int = 1,
                  mood_center: dict[str, float] | None = None, mood_keep: float = 0.3,
                  exclude_track_keys=(), exclude_artist_keys=(), exclude_tags=(),
                  exclude_artist_names=()) -> list[TrackView]:
        """seed_vec 과 비슷한 아티스트의 곡. mood_center(z 공간)를 주면 그 분위기에 가까운 곡(상위 mood_keep)만 쓴다."""
        df = self.pool()
        if exclude_track_keys:
            df = df[~df["track_key"].isin(set(exclude_track_keys))]
        if exclude_artist_keys:
            df = df[~df["artist_key"].isin(set(exclude_artist_keys))]
        if exclude_artist_names:
            df = df[~df["_norm"].isin({normalize_name(x) for x in exclude_artist_names})]
        if exclude_tags:
            ex = set(exclude_tags)
            df = df[~df["tags"].map(lambda t: t is not None and not isinstance(t, float) and bool(ex & set(t)))]
        if mood_center:
            dist = self._mood_distance(df, mood_center)
            df = df[dist.notna()]
            dist = dist[dist.notna()]
            if len(df):
                df = df[dist <= dist.quantile(mood_keep)]
        if df.empty:
            return []
        sims = self._sims(seed_vec)
        mu = float(self.data.global_mu())
        s_r = df["S_a"].fillna(mu).rank(pct=True)
        if sims:
            sim = df["artist_key"].map(sims)
            df, s_r, sim = df[sim.notna()], s_r[sim.notna()], sim[sim.notna()]
            if df.empty:
                return []
            score = self.sim_weight * sim.rank(pct=True) + (1 - self.sim_weight) * s_r
        else:
            sim = pd.Series(np.nan, index=df.index)
            score = s_r
        df = df.assign(_score=score, _sim=sim, _s=s_r)
        df = df.sort_values(["_score", "_nl"], ascending=False, kind="mergesort")
        df = df.groupby("artist_key", sort=False).head(per_artist).head(n)
        w = self.sim_weight if sims else 0.0
        return [self._view(r, w) for _, r in df.iterrows()]

    @staticmethod
    def _view(r: pd.Series, w: float) -> TrackView:
        return TrackView(track_key=str(r["track_key"]), title=str(r["title"]), artist_name=str(r["artist_name"]),
                         duration_sec=int(r["duration_sec"]), R=round(float(r.get("_score", 0.0)), 4),
                         S_norm=round(float(r.get("_s", 0.0)), 4),
                         P_norm=None if pd.isna(r.get("_sim")) else round(float(r["_sim"]), 4), w=w,
                         prior_status=str(r.get("prior_status") or "unobserved"), is_new_track=None,
                         artist_key=str(r["artist_key"]),
                         prior_n=None if pd.isna(r.get("n_eff")) else int(r["n_eff"]))

    def from_track(self, track_key: str, n: int = 10, **exclude) -> tuple[list[TrackView], str]:
        """곡 라디오: 시작 곡 + 비슷한 아티스트의 곡. 반환 (곡 목록, 근거: tag | mood | sustain)."""
        c = self.data.catalog()
        rows = c[c["track_key"] == track_key]
        if rows.empty:
            return [], "none"
        r = rows.iloc[0]
        vec = self.artist_vec(str(r["artist_key"]))
        basis, center = "tag", None
        if vec is None:
            center = self.mood_z(r) or None
            basis = "mood" if center else "sustain"
        rest = self.recommend(vec, n=n - 1, mood_center=center, exclude_track_keys={track_key},
                              exclude_artist_keys={str(r["artist_key"])}, **exclude)
        seed = self._view(pd.Series({**r.to_dict(), "_score": 1.0, "_s": 0.0, "_sim": 1.0 if vec is not None else np.nan}),
                          self.sim_weight if vec is not None else 0.0)
        return [seed, *rest], basis

    def starter_artists(self, n_genres: int = 12, per_genre: int = 2, top: int = 800) -> list[dict]:
        """처음 온 사용자가 고를 아티스트: 많이 듣는 아티스트를 대표 태그(장르)별로 고르게 뽑는다."""
        if self._starters is None:
            tags = self.data.tag_space()
            out: list[dict] = []
            if tags is not None:
                p = self.pool()
                p = p[p["artist_key"].isin(set(tags.artist_vecs.keys()) if not isinstance(tags.artist_vecs, SparseArtistVecs)
                                           else set(tags.artist_vecs.index))]
                users = p["n_users"] if "n_users" in p else p["_nl"]
                a = (p.assign(_u=users.fillna(0)).groupby("artist_key")
                     .agg(name=("artist_name", "first"), u=("_u", "max")).sort_values("u", ascending=False).head(top))
                a["genre"] = [tags.vocab[int(np.argmax(np.asarray(tags.artist_vecs[k], dtype=float)))] for k in a.index]
                for g in a["genre"].value_counts().index[:n_genres]:
                    for k, row in a[a["genre"] == g].head(per_genre).iterrows():
                        out.append({"artist_key": str(k), "name": str(row["name"]), "genre": str(g)})
            self._starters = out
        return self._starters
