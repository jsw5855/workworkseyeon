"""서비스 시나리오 러너 (4차 E2E 감사, 작업 D): 사용자 유형 × 요청 시나리오 × 예외 상황을 실제 비서 경로(ConciergeAgent)로 돌린다.

    .venv\\Scripts\\python.exe -B scripts\\run_agent_scenarios.py            # 전부 (기본 출력 artifacts/agent_e2e/service/)
    .venv\\Scripts\\python.exe -B scripts\\run_agent_scenarios.py --quick    # 기준선 재현(42회) 생략
    .venv\\Scripts\\python.exe -B scripts\\run_agent_scenarios.py --out <dir>

검증 수준 태그 (모든 행에 표기)
  REAL_DEMO  공개 데모 묶음(demo/data, 실제 ListenBrainz 부분집합) — 정답 없음, 서비스 동작만
  SYNTH      합성 fixture (FixtureDataSource 확장). 합성 사용자는 실제 사용자가 아니다
  MOCK_LLM   가짜 LLM 클라이언트 (실제 API 호출 없음)

목적 준수 검사(check_compliance)는 **기계적 검사**다: 장르 일치·아티스트 포함·제외 위반·새 곡 비율·길이 편차·중복·
아티스트 다양성·태그 결측 노출·카탈로그 존재·설명↔플레이리스트 일치. 취향 정확도(맞혔는지) 지표가 아니다.

결과 분류: ok / fallback(대체 경로, 결과는 검증 통과) / unmet(조건 일부·전부 미충족, 이유 안내) / failed(만들지 못함) /
clarification(되묻기) / info(취향·기억·도움말 등 플레이리스트가 아닌 응답) / crash(처리되지 않은 예외 — 실패를 숨기지 않고 기록).
기억·trace 는 모두 임시 폴더에 쓴다 (runs/ 에 쓰지 않음). 백엔드가 바뀌어도 그대로 다시 돌릴 수 있게 결과만 기록한다.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import re
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hamo.agent.concierge import AssistantTurn, ConciergeAgent  # noqa: E402
from hamo.agent.llm import LLMError, LLMReply  # noqa: E402
from hamo.agent.settings import load_agent_settings  # noqa: E402
from hamo.agent.taste import TasteAgent  # noqa: E402
from hamo.recommend.data import FixtureDataSource, ParquetDataSource, UserProfile, _tag_vec  # noqa: E402

OUT_DEFAULT = ROOT / "artifacts" / "agent_e2e" / "service"
BASELINE = ROOT / "artifacts" / "agent_e2e" / "baseline" / "service_smoke_default_base.json"
LLM_OFF_FALLBACKS = ("parser:rule_fallback(llm_unavailable:disabled)", "explain:template")


# ---------------------------------------------------------------- 메모리 측정 (Windows 피크 작업 집합)
def peak_mb() -> float | None:
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t)] + [(f"x{i}", ctypes.c_size_t) for i in range(6)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p
        f = k.K32GetProcessMemoryInfo; f.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        f(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2**20, 1)
    except Exception:  # noqa: BLE001 — Windows 가 아니면 측정하지 않음
        return None


# ---------------------------------------------------------------- 합성 데이터 (SYNTH, 실제 사용자 아님)
class SynthDataSource(FixtureDataSource):
    """FixtureDataSource 에 합성 사용자 유형을 더한다. 모든 사용자는 synthetic 이다.

    catalog_fn: 카탈로그를 바꾸는 함수 (0곡·1곡·동명이인 등 예외 상황용).
    """

    EXTRA = {
        # 장르 집중: 재즈만
        "syn_genre_conc": dict(n=300, weights={"jazz": 1.0}, known_artists={"fx:a06", "fx:a10"},
                               known_tracks={"tr:fx061", "tr:fx101"}),
        # 여러 장르 고르게
        "syn_multi": dict(n=300, weights={t: 0.3 for t in ("indie", "rock", "electronic", "jazz", "hip-hop", "pop", "folk")},
                          known_artists={"fx:a01", "fx:a05", "fx:a07", "fx:a10"},
                          known_tracks={"tr:fx011", "tr:fx051", "tr:fx071", "tr:fx101"}),
        # 태그 커버리지 낮음 (기록 중 태그 있는 비율 10%)
        "syn_low_cov": dict(n=60, weights={"indie": 0.2}, coverage=0.1, known_artists={"fx:a12", "fx:a02"},
                            known_tracks={"tr:fx121", "tr:fx122", "tr:fx021"}),
        # 비주류 아티스트 애호 (근거 적은 아티스트·지속률 미관측 아티스트)
        "syn_niche": dict(n=150, weights={"ambient": 0.6, "folk": 0.4}, known_artists={"fx:a09", "fx:a11"},
                          known_tracks={"tr:fx091", "tr:fx092", "tr:fx111"}),
        # 기록 매우 적음
        "syn_very_sparse": dict(n=3, weights={"pop": 0.1}, known_artists={"fx:a08"}, known_tracks={"tr:fx081"}),
    }

    def __init__(self, catalog_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None, tag: str = ""):
        super().__init__()
        self.PERSONAS = {**FixtureDataSource.PERSONAS, **self.EXTRA}
        if catalog_fn is not None:
            self._catalog = catalog_fn(self._catalog.copy())
        self.data_version = "fixture-v0+synth" + (f"+{tag}" if tag else "")

    def listening_summary(self, user_id: str, top: int = 10):
        p = self.PERSONAS.get(user_id)
        if p is None or not p["known_tracks"]:
            return None
        cat = self._catalog.drop_duplicates("track_key")
        k = cat[cat["track_key"].isin(p["known_tracks"])]
        if k.empty:
            return None
        g = k.groupby("artist_key").agg(n_tracks=("track_key", "nunique")).reset_index()
        g["n_listens"] = g["n_tracks"] * 10
        g["last_day"] = "2024-12-31"
        return g.sort_values("n_listens", ascending=False).head(top)

    def profile(self, user_id: str, as_of: str | None = None):
        p = self.PERSONAS.get(user_id)
        if p is None:
            return None
        return UserProfile(
            user_id=user_id, as_of=as_of or "2025-01-01", n_valid_artist_days=p["n"],
            profile_vec=_tag_vec([], p["weights"]) if p["weights"] else None,
            tag_vocab_version="fixture-vocab-v0", profile_version="fixture-profile-v0",
            coverage=p.get("coverage", 1.0 if p["weights"] else 0.0),
            known_artist_keys=p["known_artists"], known_track_keys=p["known_tracks"])


def cat_no_duration(df):          # 0곡: 모든 곡의 길이 결측
    df["duration_sec"] = None
    return df


def cat_one_track(df):            # 1곡: 길이 있는 곡이 하나뿐
    keep = df["track_key"] == "tr:fx011"
    df.loc[~keep, "duration_sec"] = None
    return df


def cat_homonym(df):              # 동명이인: 서로 다른 두 아티스트가 같은 이름
    df.loc[df["artist_key"] == "fx:a07", "artist_name"] = "Rain Static"
    return df


def cat_no_tags(df):              # 태그 전부 없음
    df["tags"] = None
    df[["valence", "energy", "acousticness"]] = None
    df["mood_source"] = "none"
    return df


def cat_no_prior(df):             # 지속률(S) 근거 없는 아티스트만 남김 (fx:a11 은 prior 없음)
    return df[df["artist_key"].isin(["fx:a11", "fx:a12"])].reset_index(drop=True)


# ---------------------------------------------------------------- 가짜 LLM (MOCK_LLM)
class MockLLM:
    """purpose 별 응답 큐. Exception 이면 raise, dict 면 JSON. 비면 connection 오류. 실제 API 호출 없음."""

    model = "mock-llm"

    def __init__(self, parse=(), explain=(), always_fail: str | None = None):
        self.q = {"parse": list(parse), "explain": list(explain)}
        self.always_fail = always_fail
        self.n_calls = 0

    def complete(self, *, system, user, max_tokens, json_schema=None):
        self.n_calls += 1
        if self.always_fail:
            raise LLMError(self.always_fail, "mock failure")
        q = self.q["parse" if json_schema is not None else "explain"]
        if not q:
            raise LLMError("connection", "mock: no queued response")
        item = q.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMReply(text=json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else item,
                        model=self.model, usage={"input_tokens": 1, "output_tokens": 1})


RAINY_PARSE = {"intent": "recommend", "mood": {"valence": 0.3, "energy": 0.4, "acousticness": 0.6},
               "context": "비 오는 퇴근길", "duration_min": 30, "novelty": None, "exclude_artist_names": [],
               "explicitly_set_fields": ["context", "duration_min"], "requires_clarification": False,
               "clarification_question": None}


# ---------------------------------------------------------------- 목적 준수 검사 (기계적, 정확도 아님)
class CatalogIndex:
    def __init__(self, cat: pd.DataFrame):
        c = cat.drop_duplicates("track_key")
        self.keys = set(c["track_key"].astype(str))
        self.tags = {k: ({str(x).lower() for x in t} if isinstance(t, (list, tuple, np.ndarray)) else set())
                     for k, t in zip(c["track_key"], c["tags"])}
        self.artist = dict(zip(c["track_key"], c["artist_key"]))


def check_compliance(r, idx: CatalogIndex, saved: dict) -> dict:
    """응답 r(AgentResponse)의 플레이리스트가 요청 조건을 기계적으로 지켰는지. 플레이리스트가 없으면 빈 dict."""
    if r is None or not r.tracks or r.spec is None or r.playlist is None:
        return {}
    spec, p, tracks = r.spec, r.playlist, r.tracks
    n = len(tracks)
    keys = [t.track_key for t in tracks]
    arts = [t.artist_key for t in tracks]
    out: dict = {"n_tracks": n}
    gt = {g.lower() for g in spec.genre_tags}
    out["genre_match_share"] = round(sum(bool(idx.tags.get(k, set()) & gt) for k in keys) / n, 3) if gt else None
    seeds = set(spec.seed_artist_keys)
    out["seed_share"] = round(sum(a in seeds for a in arts) / n, 3) if seeds else None
    # 이번 요청 조건(spec)의 제외 위반 = 명백한 위반. 장기 기억의 제외 태그와 겹친 곡은 따로 센다
    # (지금 요청이 기억보다 우선하는 정책이면 정상일 수 있음 → 응답 문장이 그 사실을 알렸는지는 _row 에서 본다)
    spec_tags = {t.lower() for t in getattr(spec, "exclude_tags", [])}
    saved_tags = {t.lower() for t in (saved.get("exclude_tags", []) or [])}
    viol = sum(a in set(spec.exclude_artist_keys) for a in arts)
    viol += sum(k in set(getattr(spec, "exclude_track_keys", [])) for k in keys)
    viol += sum(bool(idx.tags.get(k, set()) & spec_tags) for k in keys)
    out["exclusion_violations"] = viol
    out["saved_exclusion_hits"] = sum(bool(idx.tags.get(k, set()) & saved_tags) for k in keys)
    known = [t.is_new_track for t in tracks if t.is_new_track is not None]
    out["new_track_share"] = round(sum(known) / len(known), 3) if known else None
    out["novelty_target"] = round(spec.novelty, 3)
    out["duration_dev_share"] = round((p.duration_actual_sec - p.duration_target_sec) / p.duration_target_sec, 3)
    out["duplicate_tracks"] = n - len(set(keys))
    titles = [(t.title.strip().lower(), t.artist_name.strip().lower()) for t in tracks]
    out["duplicate_title_artist"] = n - len(set(titles))
    out["distinct_artist_share"] = round(len(set(arts)) / n, 3)
    out["max_tracks_per_artist"] = int(pd.Series(arts).value_counts().max())
    out["tag_missing_share"] = round(sum(not idx.tags.get(k) for k in keys) / n, 3)
    out["not_in_catalog"] = sum(k not in idx.keys for k in keys)
    out["track_list_matches_playlist"] = keys == list(p.selected_ids)
    expl = r.explanation.text if r.explanation else ""
    listed = [ln for ln in expl.splitlines() if re.match(r"^\s*\d+\.\s", ln)]
    out["explanation_lists_only_playlist"] = all(any(t.title in ln for t in tracks) for ln in listed)
    m = re.search(r"(\d+)곡", expl)
    out["explanation_count_matches"] = (int(m.group(1)) == n) if m else None
    return out


def compliance_flags(c: dict, spec) -> list[str]:
    """명백한 위반만 문자열로 (요약용)."""
    if not c:
        return []
    f = []
    if c["exclusion_violations"]:
        f.append("exclusion_violation")
    if c["duplicate_tracks"]:
        f.append("duplicate_track")
    if c["not_in_catalog"]:
        f.append("not_in_catalog")
    if not c["explanation_lists_only_playlist"] or c["explanation_count_matches"] is False:
        f.append("explanation_mismatch")
    if not c["track_list_matches_playlist"]:
        f.append("tracklist_mismatch")
    if c["genre_match_share"] is not None and c["genre_match_share"] < 1.0:
        f.append(f"genre_partial({c['genre_match_share']})")
    return f


# ---------------------------------------------------------------- 시나리오 정의
@dataclass
class Scenario:
    sid: str
    level: str                     # REAL_DEMO | SYNTH | SYNTH+MOCK_LLM
    user_type: str
    data: str                      # demo | synth | synth:<variant> | parquet:<variant>
    user: str
    turns: list[str]
    expect: list[str | set]        # 턴별 기대 결과 (집합이면 그중 하나). "*" = 아무거나 (crash 제외)
    memory: dict = field(default_factory=dict)       # 시작 전 기억 (합성)
    llm: str | None = None         # None | mock_ok | mock_fail | mock_schema_bad
    note: str = ""


PLAY = {"ok", "fallback"}                      # 정상 플레이리스트 (LLM 꺼짐이면 parser 폴백 때문에 fallback)
PLAY_OR_UNMET = {"ok", "fallback", "unmet"}


def demo_scenarios(users: list[str], seed_names: dict[str, str], top_tags: dict[str, str]) -> list[Scenario]:
    sparse, rich, normal = users         # 데모 프로필 순서와 무관하게 아래에서 n 으로 정렬해 넘긴다
    out = []
    for ut, u in (("new(기록 없음)", "__new_user__"), ("sparse(데모)", sparse), ("normal(데모)", normal), ("rich(데모)", rich)):
        out.append(Scenario(f"D2-first-repeat:{ut}", "REAL_DEMO", ut, "demo", u,
                            ["비 오는 퇴근길 30분", "비 오는 퇴근길 30분"], [PLAY, PLAY], note="첫 요청·같은 요청 반복"))
        out.append(Scenario(f"D2-discovery-familiar:{ut}", "REAL_DEMO", ut, "demo", u,
                            ["새로운 음악 30분", "자주 듣던 노래 30분"],
                            [PLAY_OR_UNMET, {"unmet"} if u == "__new_user__" else PLAY_OR_UNMET]))
        out.append(Scenario(f"D2-genre:{ut}", "REAL_DEMO", ut, "demo", u,
                            ["재즈 30분", "jazz 위주로 30분", "케이팝이랑 재즈 섞어서 30분"], [PLAY_OR_UNMET] * 3))
        out.append(Scenario(f"D2-modify-chain:{ut}", "REAL_DEMO", ut, "demo", u,
                            ["집중 작업 50분, 잔잔하게", "좀 더 신나게", "10분 더 길게", "새로운 곡 위주로", "왜 이 곡들이야?"],
                            [PLAY] * 5, note="수정·재추천·설명 (후속 제안 칩과 같은 문장)"))
        out.append(Scenario(f"D2-memory:{ut}", "REAL_DEMO", ut, "demo", u,
                            ["비 오는 퇴근길 30분", "앞으로 메탈은 빼줘", "기본 길이는 40분으로 해줘", "30분 추천해줘",
                             "기억해 둔 거 다 잊어줘", "아까 플레이리스트 보여줘"],
                            [PLAY, PLAY, PLAY | {"info"}, PLAY, PLAY | {"info"}, {"info"}],
                            note="기억 저장·수정·삭제, 지난 결과 보기 (기본값 변경·삭제 뒤 다시 구성 여부는 B 정책)"))
        out.append(Scenario(f"D3-unavailable:{ut}", "REAL_DEMO", ut, "demo", u,
                            ["트로트 30분", "없는가수XYZ 위주로 30분", "3분 플레이리스트", "600분 플레이리스트"],
                            [{"unmet"}, PLAY_OR_UNMET, PLAY_OR_UNMET, PLAY_OR_UNMET],
                            note="없는 장르·없는 아티스트·아주 짧은/긴 길이"))
        out.append(Scenario(f"D3-conflict:{ut}", "REAL_DEMO", ut, "demo", u,
                            ["새로운 곡만 자주 듣던 노래로 30분", "잔잔하고 신나게 30분", "메탈 빼고 메탈 30분"], ["*"] * 3,
                            note="서로 충돌하는 조건 — 결과보다 '정직하게 알리는지'를 본다"))
        if u in seed_names:
            out.append(Scenario(f"D2-artist:{ut}", "REAL_DEMO", ut, "demo", u,
                                [f"{seed_names[u]} 위주로 30분", f"{seed_names[u]} 빼줘"], [PLAY_OR_UNMET, PLAY_OR_UNMET],
                                note="중심 아티스트 → 같은 아티스트 제외(충돌 전환)"))
        if u in top_tags:
            out.append(Scenario(f"D4-taste-chip:{ut}", "REAL_DEMO", ut, "demo", u,
                                ["내 취향 알려줘", f"{top_tags[u]} 위주로 30분", f"내가 좋아하는 {top_tags[u]} 느낌으로 30분"],
                                [{"info"}, PLAY_OR_UNMET, PLAY_OR_UNMET], note="취향 카드와 인사 칩 문장"))
    return out


def chip_scenarios(settings: dict) -> list[Scenario]:
    """BriefingAgent·Concierge 가 화면에 내보내는 모든 칩 문장 (configs/agent.yaml dayparts + 후속 제안 + 기타)."""
    chips = [c for d in settings["assistant"]["dayparts"] for c in d["chips"]]
    out = [Scenario(f"D7-chip:{c}", "REAL_DEMO", "normal(데모)", "demo", "@normal", [c], [PLAY]) for c in chips]
    out.append(Scenario("D7-chip:history", "REAL_DEMO", "normal(데모)", "demo", "@normal",
                        ["재즈 30분", "아까 플레이리스트 보여줘", "마지막 걸로 다시 보여줘"], [PLAY_OR_UNMET, {"info"}, {"info"}],
                        note="'마지막 걸로 다시 보여줘' 칩이 재구성하지 않고 지난 결과를 보여 주는지 (통합 단계에서 history 로 수정)"))
    out.append(Scenario("D7-chip:error-turn", "REAL_DEMO", "normal(데모)", "demo", "@normal",
                        ["트로트 30분", "30분 추천해줘", "새로운 음악 30분"], [{"unmet"}, PLAY, PLAY_OR_UNMET]))
    out.append(Scenario("D7-chip:memory-help", "REAL_DEMO", "normal(데모)", "demo", "@normal",
                        ["기억해줘", "앞으로 메탈은 빼줘", "기본 길이는 40분으로 해줘", "새로운 곡 위주로 기억해줘"],
                        [{"info"}, {"info"}, {"info"}, {"info"}], note="기억 안내 칩 (플레이리스트 없을 때)"))
    out.append(Scenario("D7-chip:taste-default", "REAL_DEMO", "normal(데모)", "demo", "@normal",
                        ["새로운 곡 위주로 30분", "익숙한 곡 위주로 20분"], [PLAY_OR_UNMET, PLAY_OR_UNMET]))
    out.append(Scenario("D7-help", "REAL_DEMO", "normal(데모)", "demo", "@normal", ["안녕", "뭘 할 수 있어?"], [{"info"}, {"info"}]))
    return out


def synth_scenarios() -> list[Scenario]:
    S = "SYNTH"
    base = ["비 오는 퇴근길 30분", "재즈 30분", "새로운 음악 30분", "자주 듣던 노래 30분", "내 취향 알려줘"]
    out = []
    for ut, u in (("syn:normal(u_rich)", "u_rich"), ("syn:no_profile(u_sparse)", "u_sparse"),
                  ("syn:tagless_history(u_notag)", "u_notag"), ("syn:very_sparse", "syn_very_sparse"),
                  ("syn:genre_concentrated", "syn_genre_conc"), ("syn:multi_genre", "syn_multi"),
                  ("syn:low_tag_coverage", "syn_low_cov"), ("syn:niche_artist", "syn_niche")):
        out.append(Scenario(f"D1-basic:{ut}", S, ut, "synth", u, base, [PLAY_OR_UNMET] * 4 + [{"info"}]))
    many = {"exclude_tags": ["rock", "hip-hop"], "exclude_genres": ["락", "힙합"], "exclude_artist_names": ["Neon Sprint"],
            "duration_min": 20, "novelty": 0.6}
    out.append(Scenario("D1-many-memories", S, "syn:many_memories", "synth", "u_rich", ["추천해줘", "앞으로 재즈도 빼줘", "30분 추천해줘"],
                        [PLAY_OR_UNMET, PLAY_OR_UNMET, PLAY_OR_UNMET], memory=many, note="기억 5종 적용 + 추가"))
    out.append(Scenario("D1-memory-conflict", S, "syn:memory_conflict", "synth", "syn_genre_conc",
                        ["재즈 30분", "Brass Window 위주로 30분"], ["*", "*"],
                        memory={"exclude_tags": ["jazz"], "exclude_genres": ["재즈"]},
                        note="기억(재즈 빼기)과 요청(재즈) 충돌 — 무엇이 이겼는지 알려 주는지"))
    out.append(Scenario("D3-zero-candidates", S, "syn:normal(u_rich)", "synth:no_duration", "u_rich",
                        ["비 오는 퇴근길 30분"], [{"unmet"}], note="길이 있는 곡 0곡 → 이유 있는 미충족 (실패 아님, 통합 단계 수정)"))
    out.append(Scenario("D3-one-candidate", S, "syn:normal(u_rich)", "synth:one_track", "u_rich",
                        ["비 오는 퇴근길 30분", "3분 플레이리스트"], [{"unmet", "failed"}, PLAY_OR_UNMET | {"failed"}],
                        note="길이 있는 곡 1곡"))
    out.append(Scenario("D3-unsatisfiable-duration", S, "syn:normal(u_rich)", "synth", "u_rich",
                        ["600분 플레이리스트"], [{"unmet"}], note="카탈로그 전체보다 긴 요청 → 미충족 + 부족한 이유"))
    out.append(Scenario("D3-homonym-artist", S, "syn:normal(u_rich)", "synth:homonym", "u_rich",
                        ["Rain Static 위주로 30분"], [{"clarification"}],
                        note="같은 이름 아티스트 2명 → 조용히 둘 다 쓰지 않고 되묻기 (통합 단계 수정)"))
    out.append(Scenario("D3-no-tags", S, "syn:normal(u_rich)", "synth:no_tags", "u_rich",
                        ["비 오는 퇴근길 30분", "재즈 30분", "내 취향 알려줘"], [PLAY_OR_UNMET, {"unmet"}, {"info"}]))
    out.append(Scenario("D3-no-S", S, "syn:normal(u_rich)", "synth:no_prior", "u_rich",
                        ["30분 추천해줘", "Unknown Pier 위주로 10분"], [PLAY_OR_UNMET, PLAY_OR_UNMET], note="지속률 근거 없음"))
    out.append(Scenario("D3-nonexistent", S, "syn:normal(u_rich)", "synth", "u_rich",
                        ["트로트 30분", "Nobody Here 위주로 30분", "Nobody Here 빼줘"], [{"unmet"}, PLAY_OR_UNMET, PLAY_OR_UNMET]))
    out.append(Scenario("D3-llm-mock-ok", "SYNTH+MOCK_LLM", "syn:normal(u_rich)", "synth", "u_rich",
                        ["비 오는 퇴근길 30분"], [{"ok", "fallback"}], llm="mock_ok"))
    out.append(Scenario("D3-llm-mock-fail", "SYNTH+MOCK_LLM", "syn:normal(u_rich)", "synth", "u_rich",
                        ["비 오는 퇴근길 30분", "좀 더 신나게"], [{"fallback"}, {"fallback"}], llm="mock_fail",
                        note="LLM 연결 실패 → 규칙 해석, fallback 으로 표시돼야 함"))
    out.append(Scenario("D3-llm-mock-schema-bad", "SYNTH+MOCK_LLM", "syn:normal(u_rich)", "synth", "u_rich",
                        ["비 오는 퇴근길 30분"], [{"fallback"}], llm="mock_schema_bad", note="스키마 위반 2회 → 규칙 해석"))
    out.append(Scenario("D3-data-missing-file", "REAL_DEMO", "normal(데모)", "parquet:missing_prior", "@normal",
                        ["비 오는 퇴근길 30분", "내 취향 알려줘"], [{"failed"}, "*"], note="artist_prior.parquet 없음"))
    out.append(Scenario("D3-data-missing-tags", "REAL_DEMO", "normal(데모)", "parquet:missing_tags", "@normal",
                        ["비 오는 퇴근길 30분", "재즈 30분", "내 취향 알려줘"], ["*", "*", "*"], note="w3 태그 파일 없음"))
    out.append(Scenario("D3-data-corrupt-profiles", "REAL_DEMO", "normal(데모)", "parquet:corrupt_profiles", "@normal",
                        ["비 오는 퇴근길 30분"], [{"failed"}], note="profiles.parquet 앞부분만 남김(부분 손상)"))
    out.append(Scenario("D3-data-corrupt-catalog", "REAL_DEMO", "normal(데모)", "parquet:corrupt_catalog", "@normal",
                        ["비 오는 퇴근길 30분"], [{"failed"}], note="catalog.parquet 손상"))
    return out


# ---------------------------------------------------------------- 실행
def _mk_llm(kind: str | None):
    if kind is None:
        return None
    if kind == "mock_ok":
        return MockLLM(parse=[RAINY_PARSE], explain=["비 오는 퇴근길에 어울리는 곡들이에요."])
    if kind == "mock_fail":
        return MockLLM(always_fail="connection")
    if kind == "mock_schema_bad":
        return MockLLM(parse=["{not json", '{"intent": "dance"}'], explain=[])
    raise ValueError(kind)


def classify(turn: AssistantTurn | None, crashed: bool) -> str:
    if crashed or turn is None:
        return "crash"
    r = turn.response
    if r is None:
        return "failed" if turn.kind == "error" else "info"
    return r.status


def _parquet_variant(variant: str, tmp: Path, s: dict):
    root = tmp / f"data_{variant}"
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(ROOT / "demo" / "data", root / "demo" / "data")
    lb = root / "demo" / "data" / "listenbrainz"
    if variant == "missing_prior":
        (lb / "artist_prior.parquet").unlink()
    elif variant == "missing_tags":
        shutil.rmtree(root / "demo" / "data" / "w3")
    elif variant in ("corrupt_profiles", "corrupt_catalog"):
        f = lb / ("profiles.parquet" if variant == "corrupt_profiles" else "catalog.parquet")
        b = f.read_bytes()
        f.write_bytes(b[: len(b) // 3])
    sd = copy.deepcopy(s)
    sd["data"]["processed_dir"] = "demo/data"
    return ParquetDataSource(root, sd["data"]), sd


class Runner:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.base_s = load_agent_settings()
        self.s_demo = copy.deepcopy(self.base_s)
        self.s_demo["data"]["processed_dir"] = "demo/data"
        self.demo = ParquetDataSource(ROOT, self.s_demo["data"])
        self._ds: dict[str, tuple] = {"demo": (self.demo, self.s_demo)}
        self.rows: list[dict] = []
        self.stage_ms: list[dict] = []
        self.trace = tmp / "trace.jsonl"

    def ds(self, name: str):
        if name not in self._ds:
            if name == "synth":
                self._ds[name] = (SynthDataSource(), copy.deepcopy(self.base_s))
            elif name.startswith("synth:"):
                v = name.split(":", 1)[1]
                fn = {"no_duration": cat_no_duration, "one_track": cat_one_track, "homonym": cat_homonym,
                      "no_tags": cat_no_tags, "no_prior": cat_no_prior}[v]
                d = SynthDataSource(fn, v)
                if v == "no_tags":
                    d.tag_space = lambda: None          # 태그 공간 자체가 없음
                self._ds[name] = (d, copy.deepcopy(self.base_s))
            elif name.startswith("parquet:"):
                self._ds[name] = _parquet_variant(name.split(":", 1)[1], self.tmp, self.base_s)
        return self._ds[name]

    def demo_users(self) -> dict[str, str]:
        prof = pd.read_parquet(ROOT / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "n_valid_artist_days"])
        prof = prof.sort_values("n_valid_artist_days")
        u = list(prof.user_id)
        return {"@sparse": u[0], "@normal": u[1], "@rich": u[2]}

    def run_scenario(self, sc: Scenario, user_map: dict[str, str]) -> list[dict]:
        ds, s = self.ds(sc.data)
        user = user_map.get(sc.user, sc.user)
        mem_root = self.tmp / "mem" / re.sub(r"[^A-Za-z0-9_]+", "_", sc.sid)[:60]
        llm = _mk_llm(sc.llm)
        rows = []
        try:
            c = ConciergeAgent(ds, s, llm, self.trace, root=mem_root, role_clients={})
            if sc.memory:
                c.memory.save(user, sc.memory)
            sess = c.start(user)
            c.welcome(sess)
        except Exception as e:  # noqa: BLE001 — 시작 자체가 실패 (데이터 로드 등)
            # 데이터 계약 오류로 시작이 막히면 정직한 실패(failed, 앱은 안내 문구를 보여 줌). 그 밖의 예외만 crash
            from hamo.recommend.data import DataContractError, DataUnavailableError
            honest = isinstance(e, (DataContractError, DataUnavailableError))
            for i, (text, exp) in enumerate(zip(sc.turns, sc.expect)):
                row = self._row(sc, i, text, exp, None, not honest, 0.0, f"start:{type(e).__name__}: {str(e)[:120]}", {})
                if honest:
                    row["outcome"] = "failed"
                    row["pass"] = ("failed" in exp) if isinstance(exp, (set, frozenset)) else exp in ("failed", "*")
                rows.append(row)
            return rows
        idx = None
        try:
            idx = CatalogIndex(ds.catalog())
        except Exception:  # noqa: BLE001
            pass
        for i, (text, exp) in enumerate(zip(sc.turns, sc.expect)):
            t0 = time.perf_counter()
            crashed, err, turn = False, "", None
            try:
                turn = c.handle(text, sess)
            except Exception as e:  # noqa: BLE001
                crashed, err = True, f"{type(e).__name__}: {str(e)[:160]}"
                traceback.format_exc()
            sec = time.perf_counter() - t0
            comp = check_compliance(turn.response, idx, sess.state.saved_settings) if (turn and idx) else {}
            rows.append(self._row(sc, i, text, exp, turn, crashed, sec, err, comp))
        return rows

    def _row(self, sc, i, text, exp, turn, crashed, sec, err, comp) -> dict:
        outcome = classify(turn, crashed)
        exp_set = exp if isinstance(exp, set) else ({exp} if exp != "*" else None)
        passed = (outcome != "crash") if exp_set is None else (outcome in exp_set)
        r = turn.response if turn else None
        fb = list(r.fallbacks) if r else []
        real_fb = [f for f in fb if f not in LLM_OFF_FALLBACKS]
        errors = list(r.errors) if r else []
        # 응답 문장에 드러나지 않은 오류/미적용 조건 (화면이 따로 보여 주지 않으면 사용자에게 안 보임)
        hidden = [e for e in errors if turn and e not in turn.text]
        stage = {}
        if r is not None:
            stage = self._stage_ms(r.request_id)
        row = {
            "scenario": sc.sid, "level": sc.level, "user_type": sc.user_type, "data": sc.data, "turn": i, "text": text,
            "expected": "*" if exp_set is None else "|".join(sorted(exp_set)), "outcome": outcome, "pass": passed,
            "kind": turn.kind if turn else None, "route": turn.route.intent if turn else None,
            "purpose": r.spec.purpose if r and r.spec else None, "parse_source": r.parse_source if r else None,
            "rerun_from": r.rerun_from if r else None,
            "context": r.spec.context if r and r.spec else None,
            "mood": (json.dumps({k: v for k, v in r.spec.mood.model_dump().items() if v is not None})
                     if r and r.spec else None),
            "duration_target_min": round(r.spec.duration_sec / 60) if r and r.spec else None,
            "fallbacks": ";".join(fb), "fallbacks_excl_llm_off": ";".join(real_fb),
            "llm_calls": len(r.llm_calls) if r else 0, "llm_calls_ok": sum(bool(x.get("ok")) for x in r.llm_calls) if r else 0,
            "explain_source": r.explanation.source if r and r.explanation else None,
            "user_text": (turn.text[:160] if turn else ""), "errors": " | ".join(errors)[:300],
            "errors_not_in_text": len(hidden), "suggestions": " | ".join(turn.suggestions) if turn else "",
            "memory_lines": " | ".join(turn.memory) if turn else "",
            "crash_error": err, "sec": round(sec, 4),
            "pool": stage.pop("_pool", None), "parse_attempts": stage.pop("_parse_attempts", None),
            "flags": ";".join(compliance_flags(comp, r.spec if r else None)
                              + (["saved_exclusion_overridden_silently"]
                                 if comp.get("saved_exclusion_hits") and "기억" not in (turn.text if turn else "") else [])),
            **{f"c_{k}": v for k, v in comp.items()},
        }
        if stage:
            self.stage_ms.append({"scenario": sc.sid, "turn": i, "level": sc.level, **stage})
        return row

    def _stage_ms(self, rid: str) -> dict:
        if not self.trace.exists():
            return {}
        recs = []
        with self.trace.open(encoding="utf-8") as f:
            for line in f:
                if f'"{rid}"' in line:
                    recs.append(json.loads(line))
        recs = [x for x in recs if x.get("request_id") == rid]
        out: dict = {}
        prev = 0.0
        for x in recs:
            e = float(x.get("elapsed_ms", 0.0))
            out[x["stage"]] = round(out.get(x["stage"], 0.0) + e - prev, 2)
            prev = e
            if x["stage"] == "candidates":
                out["_pool"] = x.get("n")
            if x["stage"] == "parse":
                out["_parse_attempts"] = x.get("attempts")
        out["total_ms"] = round(prev, 2)
        return out


# ---------------------------------------------------------------- 상태 격리
def isolation_check(runner: Runner, user_map: dict) -> dict:
    """같은 Concierge 로 두 사용자를 번갈아 처리: 상태·기억·캐시가 섞이지 않는지 (REAL_DEMO)."""
    ds, s = runner.ds("demo")
    c = ConciergeAgent(ds, s, None, runner.trace, root=runner.tmp / "mem_iso")
    a, b = c.start(user_map["@rich"], memory_scope="tabA"), c.start(user_map["@rich"], memory_scope="tabB")
    n = c.start(user_map["@normal"])
    c.handle("재즈 30분", a)
    c.handle("앞으로 메탈은 빼줘", a)
    rb = c.handle("비 오는 퇴근길 30분", b)
    rn = c.handle("왜 이 곡들이야?", n)       # 이 세션엔 이전 플레이리스트가 없다 → 다른 세션 결과를 설명(재사용)하면 안 됨
    return {
        "level": "REAL_DEMO",
        "same_user_other_tab_memory_empty": c.memory.load(b.memory_id) == {},
        "same_user_other_tab_saved_settings_empty": b.state.saved_settings == {},
        "other_tab_spec_not_genre": (rb.response.spec.purpose != "genre_focus") if rb.response and rb.response.spec else None,
        "other_session_explain_without_previous_kind": rn.kind,
        "other_session_did_not_reuse_other_result": (rn.response is None or rn.response.rerun_from != "EXPLAIN"),
        "other_session_snapshots": len(n.state.snapshots),
        "spec_objects_distinct": a.state.spec is not b.state.spec,
        "cache_objects_distinct": a.state.cache is not b.state.cache,
    }


# ---------------------------------------------------------------- 기준선 재현 (같은 환경, 42회)
def baseline_replay(runner: Runner, user_map: dict) -> dict:
    from hamo.agent.orchestrator import Agent
    ds, s = runner.ds("demo")
    cat = ds.catalog()
    names = cat.drop_duplicates("artist_key").set_index("artist_key").artist_name
    taste = TasteAgent(ds, s)
    trace = runner.tmp / "baseline_trace.jsonl"
    agent = Agent(ds, s, None, trace)
    import hashlib
    prof = pd.read_parquet(ROOT / "demo/data/listenbrainz/profiles.parquet", columns=["user_id", "profile_version"])
    users = sorted(prof[prof.profile_version == s["data"]["profile_version"]].user_id,
                   key=lambda u: hashlib.sha256(u.encode()).hexdigest())
    secs, status = [], {}
    t_all = time.perf_counter()
    for u in users + ["__new_user__"]:
        reqs = {"mood": "비 오는 퇴근길 30분", "no_mood": "30분 추천해줘", "discovery": "새로운 음악 30분",
                "replay": "자주 듣던 노래 30분", "genre_ko": "재즈 음악 추천해줘", "genre_en_focus": "jazz 위주로 30분",
                "genre_kpop": "케이팝 30분", "genre_unavailable": "트로트 30분", "discovery_genre": "새로운 재즈 30분"}
        if u != "__new_user__":
            top = ds.listening_summary(u, 30)
            seed = next((names[a] for a in top.artist_key if a in names.index), None)
            if seed:
                reqs["artist_focus"] = f"{seed} 위주로 30분"
            card = taste.card(u)
            if card.top_tags:
                reqs["taste_chip"] = f"{card.top_tags[0][0]} 위주로 30분"
        for text in reqs.values():
            st = agent.new_session(u)
            t = time.perf_counter()
            r = agent.handle(text, st)
            secs.append(time.perf_counter() - t)
            status[r.status] = status.get(r.status, 0) + 1
    cur = {"runs": len(secs), "status": status, "sec_median": float(np.median(secs)),
           "sec_p90": float(np.quantile(secs, .9)), "sec_max": float(np.max(secs)),
           "total_sec": round(time.perf_counter() - t_all, 1)}
    base = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    return {"level": "REAL_DEMO", "note": "같은 PC·같은 데모 묶음·같은 42개 요청. 다른 프로세스 부하에 따라 수십 % 흔들릴 수 있음",
            "baseline": {k: base.get(k) for k in ("runs", "status", "sec_median", "sec_p90", "sec_max", "total_sec", "peak_memory_mb")},
            "current": cur,
            "median_ratio": round(cur["sec_median"] / base["sec_median"], 2) if base.get("sec_median") else None}


def pct(xs, q):
    return round(float(np.quantile(xs, q)), 4) if len(xs) else None


def summarize(rows: list[dict], stage_rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {"runs": len(df), "pass": int(df["pass"].sum()), "fail": int((~df["pass"]).sum()),
           "outcome": df.outcome.value_counts().to_dict(),
           "by_level": {lv: g.outcome.value_counts().to_dict() for lv, g in df.groupby("level")},
           "crash": df[df.outcome == "crash"][["scenario", "turn", "text", "crash_error"]].to_dict("records"),
           "unexpected": df[~df["pass"]][["scenario", "turn", "text", "expected", "outcome", "user_text"]].to_dict("records"),
           "errors_not_in_text": df[df.errors_not_in_text > 0][["scenario", "turn", "text", "errors"]].to_dict("records"),
           "compliance_flags": df[df["flags"].fillna("") != ""][["scenario", "turn", "text", "flags"]].to_dict("records"),
           "playlist_fallback_only_llm_off": int(((df.outcome == "fallback") & (df.fallbacks_excl_llm_off == "")).sum()),
           "latency_sec": {"p50": pct(df.sec, .5), "p90": pct(df.sec, .9), "p95": pct(df.sec, .95), "max": round(float(df.sec.max()), 4)},
           "llm_calls_total": int(df.llm_calls.sum()), "llm_calls_ok_total": int(df.llm_calls_ok.sum()),
           "parse_retries_total": int(sum(max(0, (a or 0) - 1) for a in df.parse_attempts.fillna(0))),
           "pool_size": {"p50": pct(df.pool.dropna(), .5), "max": None if df.pool.dropna().empty else int(df.pool.max())}}
    if stage_rows:
        sd = pd.DataFrame(stage_rows)
        out["stage_ms"] = {c: {"p50": pct(sd[c].dropna(), .5), "p90": pct(sd[c].dropna(), .9), "p95": pct(sd[c].dropna(), .95)}
                           for c in sd.columns if c not in ("scenario", "turn", "level") and sd[c].notna().sum() >= 3}
    return out


def write_notes(out: Path, summ: dict, iso: dict, base: dict | None):
    L = ["# SERVICE_SCENARIO — 서비스 시나리오·예외·UX 점검 (작업 D, 자동 생성)", "",
         "생성: `scripts/run_agent_scenarios.py`. 실제 API 호출 0회 (LLM 은 꺼짐 또는 MOCK_LLM).",
         "목적 준수 검사는 기계적 검사(장르·제외·길이·중복·다양성·결측 노출·카탈로그 존재·설명 일치)이며 **취향 정확도 지표가 아님**.",
         "합성 사용자(syn:*, u_*)는 SYNTH fixture 이며 실제 사용자가 아님.", "",
         f"- 실행 {summ['runs']}턴: 기대와 일치 {summ['pass']}, 불일치 {summ['fail']}",
         f"- 결과 분포: {summ['outcome']}", f"- 수준별: {summ['by_level']}",
         f"- 처리되지 않은 예외(crash): {len(summ['crash'])}건",
         f"- 응답 문장에 드러나지 않은 오류/미적용 조건: {len(summ['errors_not_in_text'])}건 (화면은 별도 안내 줄로 보여 줌, app 4차 수정)",
         f"- LLM 꺼짐만으로 fallback 이 된 플레이리스트 턴: {summ['playlist_fallback_only_llm_off']}",
         f"- 지연(초) p50/p90/p95/max: {summ['latency_sec']}", f"- LLM 호출 시도 합계(꺼짐 기록 포함)/성공(MOCK): {summ['llm_calls_total']}/{summ['llm_calls_ok_total']}, "
         f"해석 재시도 합계: {summ['parse_retries_total']}", "",
         "## 상태 격리 (REAL_DEMO)", "", "```json", json.dumps(iso, ensure_ascii=False, indent=1), "```", ""]
    if base:
        L += ["## 기준선 비교 (같은 환경)", "", "```json", json.dumps(base, ensure_ascii=False, indent=1), "```", ""]
    L += ["## 기대와 다른 턴", ""]
    L += [f"- `{u['scenario']}` #{u['turn']} '{u['text']}': 기대 {u['expected']} → {u['outcome']} — {u['user_text'][:90]}"
          for u in summ["unexpected"]] or ["- 없음"]
    L += ["", "## crash", ""] + ([f"- `{c['scenario']}` '{c['text']}': {c['crash_error']}" for c in summ["crash"]] or ["- 없음"])
    L += ["", "## 문장에 안 드러난 오류", ""] + ([f"- `{c['scenario']}` '{c['text']}': {c['errors'][:120]}"
                                             for c in summ["errors_not_in_text"]] or ["- 없음"])
    L += ["", "## 준수 검사 플래그", ""] + ([f"- `{c['scenario']}` '{c['text']}': {c['flags']}" for c in summ["compliance_flags"]]
                                      or ["- 없음"])
    (out / "SERVICE_SCENARIO.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--quick", action="store_true", help="기준선 재현(42회) 생략")
    ap.add_argument("--only", default="", help="시나리오 id 접두어 필터 (쉼표 구분)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="hamo_scen_"))
    try:
        runner = Runner(tmp)
        um = runner.demo_users()
        ds, s = runner.ds("demo")
        cat = ds.catalog()
        names = cat.drop_duplicates("artist_key").set_index("artist_key").artist_name
        taste = TasteAgent(ds, s)
        seed_names, top_tags = {}, {}
        for u in (um["@sparse"], um["@normal"], um["@rich"]):
            top = ds.listening_summary(u, 30)
            if top is not None:
                sn = next((names[x] for x in top.artist_key if x in names.index), None)
                if sn:
                    seed_names[u] = sn
            card = taste.card(u)
            if card.top_tags:
                top_tags[u] = card.top_tags[0][0]
        scen = (demo_scenarios([um["@sparse"], um["@rich"], um["@normal"]], seed_names, top_tags)
                + chip_scenarios(s) + synth_scenarios())
        if a.only:
            pre = tuple(x.strip() for x in a.only.split(","))
            scen = [x for x in scen if x.sid.startswith(pre)]
        t_all = time.perf_counter()
        for sc in scen:
            runner.rows.extend(runner.run_scenario(sc, um))
        total = time.perf_counter() - t_all
        summ = summarize(runner.rows, runner.stage_ms)
        summ["total_sec"] = round(total, 1)
        summ["peak_memory_mb_after_scenarios"] = peak_mb()
        try:
            iso = isolation_check(runner, um)
        except Exception as e:  # noqa: BLE001 — 백엔드 동시 수정 중에도 나머지 결과는 남긴다
            iso = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        try:
            base = None if a.quick else baseline_replay(runner, um)
        except Exception as e:  # noqa: BLE001
            base = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        summ["peak_memory_mb"] = peak_mb()
        pd.DataFrame(runner.rows).to_csv(out / "scenario_turns.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(runner.stage_ms).to_csv(out / "stage_latency_ms.csv", index=False, encoding="utf-8-sig")
        (out / "scenario_summary.json").write_text(json.dumps({**summ, "isolation": iso, "baseline_compare": base},
                                                              ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        write_notes(out, summ, iso, base)
        print(json.dumps({k: summ[k] for k in ("runs", "pass", "fail", "outcome", "latency_sec", "total_sec")},
                         ensure_ascii=False))
        print("crash:", len(summ["crash"]), "unexpected:", len(summ["unexpected"]),
              "errors_not_in_text:", len(summ["errors_not_in_text"]), "isolation:", iso)
        if base:
            print("baseline:", json.dumps(base, ensure_ascii=False))
        return summ
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
