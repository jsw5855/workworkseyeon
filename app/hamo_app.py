"""하모 — 음악 비서 UI (Streamlit).

    uv sync --extra ui
    uv run streamlit run app/hamo_app.py

화면 구성
  왼쪽: 프로필(페르소나), 내 취향 카드, 기억해 둔 것, 에이전트 흐름(이번 턴에 일한 에이전트 강조), 설정
  가운데: 인사 배너 → 비서 대화. 플레이리스트는 커버·무드 게이지가 있는 카드, 근거·제약 검사는 펼쳐 보기,
          아래에 다음 행동 제안 칩.
백엔드는 hamo.agent.concierge.ConciergeAgent 하나만 부른다 (UI 는 계산을 하지 않는다).
"""

from __future__ import annotations

import copy
import hashlib
import html
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hamo.agent.concierge import AssistantSession, AssistantTurn, ConciergeAgent  # noqa: E402
from hamo.agent.llm import make_default_llm  # noqa: E402
from hamo.agent.memory import MemoryAgent  # noqa: E402
from hamo.agent.router import Route  # noqa: E402
from hamo.agent.settings import load_agent_settings  # noqa: E402
from hamo.recommend.data import FixtureDataSource, ParquetDataSource  # noqa: E402

st.set_page_config(page_title="하모 · 음악 비서", page_icon="🎧", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable.min.css');
:root {
  --ac:#5b4bdb; --ac2:#8b5cf6; --ac-soft:#efecff; --ink:#1d1b2e; --mute:#6c6a80; --line:#e8e5f5; --card:#ffffff;
  --bg:#fbfaff; --keep:#3f37c9; --keep-bg:#eceaff; --taste:#17714a; --taste-bg:#e8f7ef; --new:#a24b00; --new-bg:#fff1e3;
}
html, body, [class*="css"], .stMarkdown, .stChatMessage, button, input, textarea {
  font-family: "Pretendard Variable", Pretendard, -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif !important;
}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility:hidden; height:0; }
[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:1.2rem; padding-bottom:6rem; max-width:920px; }

/* ---------- hero ---------- */
.hero { position:relative; overflow:hidden; border-radius:22px; padding:22px 24px 20px; margin:4px 0 14px;
  background: radial-gradient(120% 140% at 0% 0%, #6d5cf0 0%, #5b4bdb 38%, #3a2f9c 100%); color:#fff;
  box-shadow:0 10px 30px -12px rgba(59,47,156,.55); }
.hero::after { content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px; border-radius:50%;
  background:radial-gradient(circle, rgba(255,255,255,.18), rgba(255,255,255,0) 70%); }
.hero-top { display:flex; align-items:center; gap:14px; }
.hero-logo { width:48px; height:48px; border-radius:14px; background:rgba(255,255,255,.16); display:flex; align-items:center;
  justify-content:center; backdrop-filter: blur(4px); flex:none; }
.eq { display:flex; gap:3px; align-items:flex-end; height:22px; }
.eq span { width:4px; border-radius:2px; background:#fff; animation:eq 1.1s ease-in-out infinite; }
.eq span:nth-child(1){height:40%;animation-delay:-.2s} .eq span:nth-child(2){height:90%;animation-delay:-.5s}
.eq span:nth-child(3){height:60%;animation-delay:-.8s} .eq span:nth-child(4){height:75%;animation-delay:-.35s}
@keyframes eq { 0%,100%{transform:scaleY(.35)} 50%{transform:scaleY(1)} }
.hero-kicker { font-size:.78rem; letter-spacing:.04em; opacity:.8; }
.hero h1 { font-size:1.45rem; font-weight:750; margin:2px 0 0; color:#fff; line-height:1.3; }
.hero p { margin:12px 0 0; font-size:.92rem; opacity:.88; line-height:1.55; max-width:640px; }
.hero-pills { display:flex; flex-wrap:wrap; gap:6px; margin-top:14px; }
.hero-pill { font-size:.74rem; padding:4px 10px; border-radius:999px; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] { background:transparent; padding:.35rem 0; }
[data-testid="stChatMessageContent"] { font-size:.95rem; line-height:1.6; }
.say { background:var(--card); border:1px solid var(--line); border-radius:4px 16px 16px 16px; padding:10px 14px;
  display:inline-block; box-shadow:0 1px 2px rgba(29,27,46,.04); }
.me { display:flex; justify-content:flex-end; margin:6px 0; }
.me > div { background:var(--ac); color:#fff; border-radius:16px 4px 16px 16px; padding:9px 14px; max-width:75%;
  font-size:.95rem; box-shadow:0 4px 12px -6px rgba(91,75,219,.6); }
.agents-used { margin:6px 0 2px; display:flex; flex-wrap:wrap; gap:4px; }
.agents-used span { font-size:.68rem; color:var(--mute); padding:1px 7px; border-radius:999px; background:#f4f3fa; border:1px solid var(--line); }

/* ---------- playlist card ---------- */
.pl { border:1px solid var(--line); border-radius:18px; background:var(--card); margin:10px 0 6px; overflow:hidden;
  box-shadow:0 6px 24px -14px rgba(29,27,46,.25); }
.pl-head { display:flex; gap:16px; padding:16px; background:linear-gradient(180deg,#f6f4ff 0%, #fff 100%); border-bottom:1px solid var(--line); }
.cover { width:92px; height:92px; border-radius:14px; display:grid; grid-template-columns:1fr 1fr; overflow:hidden; flex:none;
  box-shadow:0 8px 18px -10px rgba(29,27,46,.5); }
.cover div { display:flex; align-items:center; justify-content:center; color:rgba(255,255,255,.92); font-weight:700; font-size:.9rem; }
.pl-meta { flex:1; min-width:0; }
.pl-kicker { font-size:.72rem; color:var(--ac); font-weight:650; letter-spacing:.03em; }
.pl-title { font-size:1.15rem; font-weight:750; color:var(--ink); margin:2px 0 6px; }
.pl-stats { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.stat { font-size:.76rem; color:var(--ink); background:#fff; border:1px solid var(--line); border-radius:999px; padding:2px 9px; }
.status { font-size:.74rem; font-weight:650; padding:3px 10px; border-radius:999px; }
.status.ok { background:#e6f6ee; color:#17714a; } .status.warn { background:#fff1e3; color:#a24b00; }
.gauges { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-top:10px; }
.g-label { font-size:.7rem; color:var(--mute); display:flex; justify-content:space-between; }
.g-bar { height:6px; border-radius:4px; background:#ecebf3; overflow:hidden; margin-top:3px; }
.g-bar > span { display:block; height:100%; border-radius:4px; background:linear-gradient(90deg,var(--ac2),var(--ac)); }
.g-bar.none > span { background:repeating-linear-gradient(45deg,#d9d7e6 0 4px,#ecebf3 4px 8px); width:100% !important; }
.mix { display:flex; height:8px; border-radius:6px; overflow:hidden; margin-top:4px; gap:2px; }
.mix .p { background:#22a06b; } .mix .s { background:var(--ac); }
.mix-legend { font-size:.7rem; color:var(--mute); margin-top:3px; display:flex; gap:12px; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:4px; vertical-align:middle; }
.tracks { padding:4px 8px 8px; }
.tr { display:grid; grid-template-columns:26px 40px 1fr auto; gap:10px; align-items:center; padding:8px 8px; border-radius:12px; }
.tr:hover { background:#f7f6fd; }
.tr-n { color:var(--mute); font-size:.82rem; text-align:right; font-variant-numeric:tabular-nums; }
.tr-art { width:40px; height:40px; border-radius:10px; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:700; font-size:.85rem; }
.tr-t { font-weight:650; color:var(--ink); font-size:.93rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.tr-a { color:var(--mute); font-size:.8rem; }
.tr-d { color:var(--mute); font-size:.8rem; font-variant-numeric:tabular-nums; }
.bd { display:inline-flex; align-items:center; gap:4px; font-size:.68rem; font-weight:600; line-height:1.5; padding:1px 8px; margin:3px 4px 0 0; border-radius:999px; }
.bd::before { content:""; width:6px; height:6px; border-radius:50%; background:currentColor; opacity:.75; }
.bd.keep { background:var(--keep-bg); color:var(--keep); } .bd.like { background:var(--taste-bg); color:var(--taste); }
.bd.new { background:var(--new-bg); color:var(--new); } .bd.thin { background:#f1f0f5; color:var(--mute); }
.pl-foot { font-size:.74rem; color:var(--mute); padding:8px 16px 12px; border-top:1px dashed var(--line); }

/* ---------- taste card (chat) ---------- */
.taste { border:1px solid var(--line); border-radius:16px; padding:14px 16px; background:var(--card); margin-top:8px; }
.taste h4 { margin:0 0 8px; font-size:.95rem; color:var(--ink); }
.tag { display:inline-block; font-size:.76rem; padding:3px 10px; margin:2px 4px 2px 0; border-radius:999px; background:var(--ac-soft); color:var(--ac); font-weight:600; }
.tag.lg { font-size:.86rem; padding:4px 12px; }
.mood-row { display:grid; grid-template-columns:62px 1fr 38px; gap:8px; align-items:center; font-size:.74rem; color:var(--mute); margin:5px 0; }
.mood-track { position:relative; height:6px; border-radius:4px; background:#ecebf3; }
.mood-track > span { position:absolute; left:0; top:0; bottom:0; border-radius:4px; background:linear-gradient(90deg,var(--ac2),var(--ac)); }
.mood-track > i { position:absolute; top:-3px; width:2px; height:12px; background:#1d1b2e; opacity:.45; border-radius:1px; }

/* ---------- memory / history ---------- */
.mem { display:inline-flex; align-items:center; gap:6px; font-size:.8rem; padding:5px 11px; margin:3px 4px 3px 0; border-radius:10px;
  background:#fff7e8; color:#7a4a00; border:1px solid #f6e2bd; }
.hist { border:1px solid var(--line); border-radius:12px; padding:9px 12px; margin:6px 0; background:var(--card); font-size:.85rem; }
.hist b { color:var(--ink); }

/* ---------- suggestion chips (main area buttons) ---------- */
[data-testid="stMain"] .stButton > button p { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
[data-testid="stMain"] .stButton > button { border-radius:999px; border:1px solid #d9d4f7; background:#fff; color:var(--ac);
  font-weight:600; font-size:.84rem; padding:.35rem .9rem; min-height:0; transition:all .15s; }
[data-testid="stMain"] .stButton > button:hover { background:var(--ac); color:#fff; border-color:var(--ac); transform:translateY(-1px); }
.chip-title { font-size:.74rem; color:var(--mute); margin:10px 0 4px; }

/* ---------- chat input ---------- */
[data-testid="stChatInput"] { border-radius:18px !important; border:1.5px solid #d9d4f7 !important; box-shadow:0 8px 24px -16px rgba(59,47,156,.6); }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background:#f6f4fe; border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top:1rem; }
.side-h { font-size:.72rem; font-weight:700; letter-spacing:.06em; color:var(--mute); margin:18px 0 8px; text-transform:uppercase; }
.profile { display:flex; gap:12px; align-items:center; background:#fff; border:1px solid var(--line); border-radius:16px; padding:12px; }
.pf-av { width:44px; height:44px; border-radius:50%; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:750; flex:none; }
.pf-name { font-weight:700; font-size:.92rem; color:var(--ink); }
.pf-sub { font-size:.74rem; color:var(--mute); }
.side-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:12px; }
.flow { position:relative; padding-left:6px; }
.step { position:relative; display:flex; gap:10px; align-items:flex-start; padding:5px 0 5px 4px; }
.step::before { content:""; position:absolute; left:9px; top:20px; bottom:-6px; width:2px; background:#e3e0f3; }
.step:last-child::before { display:none; }
.step i { width:12px; height:12px; border-radius:50%; background:#fff; border:2px solid #cfcae8; margin-top:4px; flex:none; z-index:1; }
.step.on i { background:var(--ac); border-color:var(--ac); box-shadow:0 0 0 4px rgba(91,75,219,.18); }
.step b { font-size:.82rem; color:#8e8ba3; font-weight:650; } .step.on b { color:var(--ink); }
.step small { display:block; font-size:.7rem; color:#a3a0b8; } .step.on small { color:var(--mute); }
[class*="st-key-fb-"] button[aria-checked="true"] { color: var(--ac) !important; background: var(--ac-soft) !important; border-radius: 8px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

AGENT_LABELS = [
    ("router", "라우터", "말의 의도 분류"),
    ("request", "요청 해석", "상황·무드·길이 → 조건"),
    ("curator", "큐레이터", "후보·점수·구성·검증"),
    ("explainer", "설명", "근거로 이유 설명"),
    ("taste", "취향", "청취 기록 요약"),
    ("memory", "기억", "앞으로의 선호 저장"),
    ("briefing", "브리핑", "인사·다음 제안"),
]
AGENT_KO = {k: n for k, n, _ in AGENT_LABELS}
CTX_KO = {"rainy": "비 오는 날", "commute": "출퇴근길", "focus": "집중", "running": "운동", "sleep": "잠들기 전", "party": "파티"}
MOOD_KO = {"valence": "밝기", "energy": "에너지", "acousticness": "어쿠스틱"}
E = html.escape


# ---------------------------------------------------------------- 백엔드 준비 (캐시)
# 데이터 모드: real = data/processed (이 PC의 전체 실데이터, git 제외), demo = demo/data (공개 저장소의 작은 묶음,
# scripts/build_demo_bundle.py), fixture = 코드 안의 합성 데이터. 있는 것만 고를 수 있게 한다.
DATA_DIRS = {"real": "data/processed", "demo": "demo/data"}
MODE_KO = {"real": "실데이터", "demo": "데모 데이터", "fixture": "합성 데이터"}
FEEDBACK_REPO = "https://github.com/jsw5855/workworkseyeon"
# trace·기억 저장 위치. 기본 runs/ (git 제외). 테스트는 HAMO_RUNS_DIR 로 임시 폴더를 준다 (공개 파일에 사용자 기록을 쓰지 않음)
RUNS_DIR = Path(os.environ.get("HAMO_RUNS_DIR") or ROOT / "runs")


def available_modes() -> list[str]:
    modes = [m for m, d in DATA_DIRS.items() if (ROOT / d / "listenbrainz" / "catalog.parquet").exists()] + ["fixture"]
    only = [m.strip() for m in os.environ.get("HAMO_DATA_MODES", "").split(",") if m.strip()]   # 테스트용 제한
    if not only:
        return modes
    return [m for m in modes if m in only] or modes


@st.cache_resource(show_spinner="데이터를 불러오는 중…")
def get_data(mode: str):
    s = load_agent_settings()
    if mode == "fixture":
        return FixtureDataSource(), s
    s = copy.deepcopy(s)
    s["data"]["processed_dir"] = DATA_DIRS[mode]
    ds = ParquetDataSource(ROOT, s["data"])
    _ = (ds.catalog(), ds.artist_prior(), ds.tag_space())
    return ds, s


@st.cache_resource
def get_concierge(mode: str, use_llm: bool, runs_dir: str) -> ConciergeAgent:
    ds, s = get_data(mode)
    s = copy.deepcopy(s)
    s.setdefault("assistant", {})["memory_dir"] = str(Path(runs_dir) / "memory")   # 절대 경로 → root 와 무관
    llm = make_default_llm(s["llm"], s["timeout_sec"]) if use_llm else None
    return ConciergeAgent(ds, s, llm, Path(runs_dir) / "agent_trace.jsonl", root=ROOT)


@st.cache_data(show_spinner=False)
def demo_personas(mode: str) -> list[tuple[str, str, str]]:
    """(라벨, user_id, 설명). 원래 ID 대신 짧은 해시만 보여 준다."""
    if mode == "fixture":
        # u_sparse 는 프로필 자체가 없는 합성 사용자(=처음 온 사용자), u_notag 는 태그 없는 기록만 있는 합성 사용자
        return [("기록 많은 사용자 (합성)", "u_rich", "합성 데이터"),
                ("태그 없는 기록만 있는 사용자 (합성)", "u_notag", "합성 데이터 · 취향 태그 없음"),
                ("처음 온 사용자 (합성)", "u_sparse", "합성 데이터 · 기록 없음")]
    d = ROOT / DATA_DIRS[mode] / "listenbrainz"
    prof = pd.read_parquet(d / "profiles.parquet", columns=["user_id", "n_valid_artist_days", "profile_version"],
                           filters=[("profile_version", "==", "taste_demo_v1")])
    us = pd.read_parquet(d / "user_stats.parquet", columns=["user_id", "flag_abnormal_rate"])
    prof = prof.merge(us, on="user_id")
    prof = prof[~prof.flag_abnormal_rate]
    prof["h"] = prof.user_id.map(lambda u: hashlib.sha256(u.encode()).hexdigest()[:6])
    prof = prof.sort_values("h")
    out = []
    for label, lo, hi in (("기록 많은 사용자", 3000, 6000), ("기록 보통 사용자", 600, 1200), ("기록 적은 사용자", 5, 40)):
        x = prof[prof.n_valid_artist_days.between(lo, hi)]
        if len(x):
            r = x.iloc[0]
            out.append((label, r.user_id, f"#{r.h} · 기록 {int(r.n_valid_artist_days):,} artist-day"))
    out.append(("처음 온 사용자", "__new_user__", "기록 없음"))
    return out


# ---------------------------------------------------------------- 작은 그리기 도우미
def hue(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:4], 16) % 360


def art_bg(s: str) -> str:
    h = hue(s)
    return f"linear-gradient(135deg, hsl({h},62%,62%), hsl({(h + 38) % 360},58%,44%))"


def initial(name: str) -> str:
    name = (name or "?").strip()
    return E(name[:1].upper())


def ctx_label(ctx: str | None) -> str:
    if not ctx:
        return "나만의 플레이리스트"
    parts = ctx.split()
    return " ".join(CTX_KO.get(w, w) for w in parts) if all(w in CTX_KO for w in parts) else ctx


def clean_name(name: str) -> str:
    """이름 대신 내부 키(nm:이름)가 넘어온 경우 사용자에게는 이름 부분만 보여 준다."""
    return name[3:] if isinstance(name, str) and name.startswith("nm:") else name


def clean_text(text: str) -> str:
    return text.replace("nm:", "")


FALLBACK_KO = {
    "parser:rule_fallback(llm_unavailable:disabled)": "요청 해석을 규칙으로 했어요 (Claude 꺼짐)",
    "parser:rule_fallback(schema_error_after_retry)": "Claude 해석 결과가 형식에 맞지 않아 규칙으로 해석했어요",
    "explain:template": "설명은 근거 템플릿으로 만들었어요",
}


def fallback_ko(code: str) -> str:
    if code in FALLBACK_KO:
        return FALLBACK_KO[code]
    if code.startswith("parser:rule_fallback(llm_unavailable:"):
        return "Claude 연결 문제로 요청 해석을 규칙으로 했어요"
    if code.startswith("personal:no_profile"):
        return "취향 기록이 없어 많은 사람이 오래 듣는 정도만으로 골랐어요"
    return "대체 경로를 썼어요"


def llm_off_only(r) -> bool:
    """Claude 를 끈 상태라서 생긴 폴백뿐인지 (사용자가 고른 동작 방식이지 장애가 아님)."""
    return bool(r.fallbacks) and all(f in ("parser:rule_fallback(llm_unavailable:disabled)", "explain:template")
                                     for f in r.fallbacks)


def llm_note(r) -> str:
    """이번 응답에서 Claude 를 실제로 썼는지 (켜기 스위치가 아니라 실제 호출 결과 기준)."""
    if r.parse_source == "llm":
        parse = "요청 해석: Claude"
    elif r.parse_source == "session":
        parse = "요청 해석: 이전 조건 재사용"
    else:
        reason = next((f for f in r.fallbacks if f.startswith("parser:rule_fallback")), "")
        if "disabled" in reason or not reason:
            parse = "요청 해석: 규칙 기반 (Claude 연결 안 됨)" if use_llm else "요청 해석: 규칙 기반 (Claude 꺼짐)"
        else:
            parse = "요청 해석: 규칙 기반 (Claude 응답 실패로 대체)"
    if r.explanation is None:
        return parse
    return parse + " · 설명: " + ("Claude 다듬기" if r.explanation.source == "llm" else "근거 템플릿")


def user_notes(turn) -> list[str]:
    """응답 문장에 안 들어간 미적용 조건·오류 (예: 찾지 못한 아티스트). 성공처럼 보이지 않게 따로 보여 준다."""
    r = turn.response
    if r is None:
        return []
    return [e.replace("['", "'").replace("']", "'") for e in r.errors if e and e not in turn.text]


def fmt_dur(sec: int) -> str:
    return f"{sec // 60}:{sec % 60:02d}"


def mood_rows(mood: dict, ref: dict | None = None) -> str:
    out = []
    for d, n in MOOD_KO.items():
        v = mood.get(d)
        if v is None:
            continue
        tick = ""
        if ref and ref.get(d) is not None:
            tick = f'<i style="left:calc({ref[d] * 100:.0f}% - 1px)" title="전체 곡 중앙값"></i>'
        out.append(f'<div class="mood-row"><span>{n}</span><div class="mood-track"><span style="width:{v * 100:.0f}%"></span>{tick}</div>'
                   f'<span>{v:.2f}</span></div>')
    return "".join(out)


def taste_html(card, title: str = "내 취향 요약", show_artists: bool = True) -> str:
    if card is None or (not card.top_tags and not card.top_artists):
        return ('<div class="taste"><h4>아직 취향 정보가 없어요</h4><div class="tr-a">기록이 쌓이기 전까지는 '
                '많은 사람이 처음 들은 뒤에도 계속 들은 곡 위주로 추천해요.</div></div>')
    tags = "".join(f'<span class="tag{" lg" if i < 2 else ""}">{E(t)}</span>' for i, (t, _) in enumerate(card.top_tags[:7]))
    arts = ""
    if show_artists and card.top_artists:
        arts = ('<div class="tr-a" style="margin:10px 0 4px">많이 들은 아티스트</div><div style="display:flex;gap:8px;flex-wrap:wrap">'
                + "".join(f'<div style="display:flex;gap:6px;align-items:center"><div class="tr-art" style="width:26px;height:26px;'
                          f'border-radius:8px;font-size:.7rem;background:{art_bg(a["name"])}">{initial(clean_name(a["name"]))}</div>'
                          f'<span style="font-size:.8rem">{E(clean_name(a["name"]))}</span></div>' for a in card.top_artists[:4]) + "</div>")
    moods = mood_rows(card.mood, card.catalog_mood_median)
    mood_block = (f'<div class="tr-a" style="margin:10px 0 0">분위기 (막대: 내 기록 · 세로선: 전체 곡 중앙값, 장르 태그 기반 추정)</div>{moods}'
                  if moods else "")
    w = round(card.w * 100)
    mix = (f'<div class="tr-a" style="margin-top:10px">추천 점수 구성</div><div class="mix"><div class="p" style="width:{w}%"></div>'
           f'<div class="s" style="width:{100 - w}%"></div></div><div class="mix-legend"><span><span class="dot" style="background:#22a06b"></span>'
           f'내 취향 {w}%</span><span><span class="dot" style="background:var(--ac)"></span>오래 듣는 정도 {100 - w}%</span></div>')
    return f'<div class="taste"><h4>{E(title)}</h4>{tags}{arts}{mood_block}{mix}</div>'



# ---------------------------------------------------------------- 피드백 (공유 데모에서 팀원 의견 모으기)
def collect_feedback() -> list[dict]:
    """플레이리스트마다 남긴 👍/👎·메모를 모은다 (위젯 값은 session_state 에 있다)."""
    rows = []
    for rid, c in st.session_state.get("fb_ctx", {}).items():
        v = st.session_state.get(f"fb-{rid}")
        m = (st.session_state.get(f"fbm-{rid}") or "").strip()
        if v is None and not m:
            continue
        rows.append({**c, "verdict": None if v is None else ("👍" if v == 1 else "👎"), "memo": m})
    return rows


def feedback_body(meta: dict, overall: str, rows: list[dict]) -> str:
    cell = lambda x: str(x).replace("|", "/").replace("\n", " ")  # noqa: E731
    lines = ["## 하모 화면 피드백", "",
             f"- 데이터: {meta['data']} · 사용자: {meta['persona']} · Claude 연결: {meta['claude']}", "",
             "### 전체 의견", overall.strip() or "(없음)", ""]
    if rows:
        lines += ["### 플레이리스트별 평가", "| 요청 | 결과 | 평가 | 메모 |", "| --- | --- | --- | --- |"]
        lines += [f"| {cell(r['request'])} | {cell(r['title'])} · {r['minutes']}분 · {r['tracks']}곡 · {r['status']} "
                  f"| {r['verdict'] or '-'} | {cell(r['memo']) or '-'} |" for r in rows]
    return "\n".join(lines)


def issue_url(body: str) -> str:
    body = body if len(body) <= 5500 else body[:5500] + "\n\n…(길어서 잘림 — 나머지는 JSON 파일로 첨부해 주세요)"
    return f"{FEEDBACK_REPO}/issues/new?title={quote('[피드백] 하모 화면')}&body={quote(body)}"


# ---------------------------------------------------------------- 사이드바: 설정
with st.sidebar:
    st.markdown('<div class="side-h">들어볼 사람</div>', unsafe_allow_html=True)
    modes = available_modes()
    mode = st.segmented_control("데이터", modes, default=modes[0], label_visibility="collapsed",
                                format_func=MODE_KO.get) or modes[0]
    try:
        personas = demo_personas(mode)
    except Exception as e:  # noqa: BLE001
        st.error(f"{MODE_KO[mode]}를 찾지 못했어요({type(e).__name__}). 다른 데이터로 바꿔 주세요.")
        st.stop()
    labels = [p[0] for p in personas]
    label = st.selectbox("사용자", labels, label_visibility="collapsed")
    _, user_id, persona_sub = next(p for p in personas if p[0] == label)

use_llm = st.session_state.get("use_llm", False)
try:
    concierge = get_concierge(mode, use_llm, str(RUNS_DIR))
except Exception as e:  # noqa: BLE001 — 데이터 파일 없음·손상: 성공처럼 보이지 않게 멈추고 이유를 알린다
    st.error(f"{MODE_KO[mode]}를 불러오지 못해 추천을 할 수 없어요 ({type(e).__name__}). 다른 데이터를 골라 주세요.")
    st.stop()
llm_live = concierge.llm is not None          # 스위치를 켜도 자격증명·SDK 가 없으면 None (규칙 기반)
if "sid" not in st.session_state:          # 브라우저 세션 id: 공유 데모에서 기억·피드백을 사람별로 나눈다
    st.session_state.sid = uuid.uuid4().hex[:10]
    st.session_state.fb_ctx = {}
key = f"{mode}|{user_id}|{use_llm}"
if st.session_state.get("key") != key:
    try:
        sess = concierge.start(user_id, memory_scope=None if mode == "real" else st.session_state.sid)
        welcome = concierge.welcome(sess)
    except Exception as e:  # noqa: BLE001 — 프로필 파일 손상 등
        st.error(f"사용자 정보를 불러오지 못해 대화를 시작할 수 없어요 ({type(e).__name__}). 다른 사용자나 데이터를 골라 주세요.")
        st.stop()
    st.session_state.key = key
    st.session_state.sess = sess
    st.session_state.turns = [("assistant", welcome)]
    st.session_state.pending = None
sess: AssistantSession = st.session_state.sess

try:
    card_now = concierge.taste.card(user_id) if user_id != "__new_user__" else None
except Exception:  # noqa: BLE001 — 취향 카드는 보조 정보: 못 만들면 '기록 없음' 표시로 둔다
    card_now = None
last_agents = next((t.agents for r, t in reversed(st.session_state.turns) if r == "assistant"), [])

with st.sidebar:
    st.markdown(f'<div class="profile"><div class="pf-av" style="background:{art_bg(user_id)}">{E(label[:1])}</div>'
                f'<div><div class="pf-name">{E(label)}</div><div class="pf-sub">{E(persona_sub)}</div></div></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="side-h">내 취향</div>', unsafe_allow_html=True)
    if card_now is not None and card_now.top_tags:
        tags = "".join(f'<span class="tag">{E(t)}</span>' for t, _ in card_now.top_tags[:6])
        st.markdown(f'<div class="side-card">{tags}{mood_rows(card_now.mood, card_now.catalog_mood_median)}'
                    f'<div class="pf-sub" style="margin-top:6px">취향 반영 {round(card_now.w * 100)}% · 기록 {card_now.n_valid_artist_days:,} artist-day</div></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="side-card pf-sub">기록이 없어요. 많은 사람이 오래 듣는 곡 위주로 추천해요.</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-h">기억해 둔 것</div>', unsafe_allow_html=True)
    mem_lines = MemoryAgent.describe(concierge.memory.load(sess.memory_id))
    if mem_lines:
        st.markdown("".join(f'<div class="mem">📌 {E(m)}</div>' for m in mem_lines), unsafe_allow_html=True)
        if st.button("기억 모두 지우기", key="mem-clear", use_container_width=True):
            st.session_state.pending = "기억해 둔 거 다 잊어줘"      # 대화로 보내 결과를 화면에 남긴다
            st.rerun()
    else:
        st.markdown('<div class="pf-sub">아직 없어요. "앞으로 메탈은 빼줘"처럼 말해 보세요.</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-h">이번 응답의 에이전트 흐름</div>', unsafe_allow_html=True)
    steps = "".join(f'<div class="step {"on" if k in last_agents else ""}"><i></i><div><b>{n}</b><small>{d}</small></div></div>'
                    for k, n, d in AGENT_LABELS)
    st.markdown(f'<div class="side-card flow">{steps}</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-h">피드백</div>', unsafe_allow_html=True)
    fb_rows = collect_feedback()
    n_up = sum(r["verdict"] == "👍" for r in fb_rows)
    n_down = sum(r["verdict"] == "👎" for r in fb_rows)
    with st.expander(f"💬 피드백 보내기 · 👍 {n_up} 👎 {n_down}"):
        st.caption("플레이리스트 아래 👍/👎와 메모가 여기 모여요. 전체 의견을 적고 GitHub 이슈로 보내 주세요.")
        overall = st.text_area("전체 의견", key="fb_overall", height=110, label_visibility="collapsed",
                               placeholder="좋았던 점, 헷갈린 점, 바꿨으면 하는 점…")
        meta = {"data": MODE_KO[mode], "persona": label,
                "claude": "켜짐" if llm_live else ("켜짐(연결 안 됨 → 규칙 기반)" if use_llm else "꺼짐")}
        body = feedback_body(meta, overall, fb_rows)
        st.link_button("GitHub 이슈로 보내기", issue_url(body), use_container_width=True, type="primary",
                       disabled=not (overall.strip() or fb_rows))
        st.download_button("피드백 파일 받기 (JSON)", use_container_width=True, file_name="hamo_feedback.json",
                           mime="application/json", disabled=not (overall.strip() or fb_rows),
                           data=json.dumps({**meta, "overall": overall, "playlists": fb_rows,
                                            "at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=2))

    st.markdown('<div class="side-h">설정</div>', unsafe_allow_html=True)
    st.toggle("Claude 연결 사용", key="use_llm",
              help="켜면 요청 해석과 설명 다듬기에 Claude 를 씁니다. 자격증명이 없거나 실패하면 규칙 기반으로 돌아가고 "
                   "화면에 표시됩니다. 바꾸면 대화가 새로 시작돼요.")
    if use_llm and not llm_live:
        st.caption("⚠️ Claude 연결을 만들지 못해 지금은 규칙 기반으로 동작해요.")
    elif use_llm:
        st.caption("Claude 연결됨 — 응답마다 실제로 썼는지 표시해요.")
    else:
        st.caption("Claude 꺼짐 — 요청을 규칙으로 해석해요.")
    if st.button("대화 새로 시작", use_container_width=True):
        st.session_state.key = None
        st.rerun()


# ---------------------------------------------------------------- 본문: 인사 배너
h = datetime.now().hour
greet = "좋은 아침이에요" if 5 <= h < 11 else "오후도 힘내요" if h < 17 else "오늘 하루 수고했어요" if h < 22 else "편안한 밤 보내세요"
st.markdown(
    f'<div class="hero"><div class="hero-top"><div class="hero-logo"><div class="eq"><span></span><span></span><span></span><span></span></div></div>'
    f'<div><div class="hero-kicker">MUSIC CONCIERGE · 하모 · {greet}</div><h1>오늘은 어떤 음악이 필요해요?</h1></div></div>'
    '<p>상황과 기분을 말하면 플레이리스트를 만들어 드려요. 많은 사람이 <b>처음 들은 뒤에도 몇 달씩 계속 들은 곡</b>과 '
    '<b>내 취향</b>을 함께 보고, 왜 골랐는지 근거도 보여 드립니다.</p>'
    '<div class="hero-pills"><span class="hero-pill">🎧 ListenBrainz 2023–2025 청취 기록</span>'
    '<span class="hero-pill">🔁 오래 듣는 정도 × 내 취향</span><span class="hero-pill">📌 선호를 기억하는 비서</span></div></div>',
    unsafe_allow_html=True)


# ---------------------------------------------------------------- 본문: 대화
def badges(t) -> str:
    b = []
    if t.prior_status == "observed" and t.S_norm >= 0.7:
        b.append('<span class="bd keep">오래 듣는 곡</span>')
    if t.prior_status != "observed" or (t.prior_n is not None and t.prior_n < 20):
        b.append('<span class="bd thin">근거 적음</span>')
    if t.tag_overlap:
        b.append(f'<span class="bd like">취향 · {E(", ".join(t.tag_overlap[:2]))}</span>')
    if t.is_new_track:
        b.append('<span class="bd new">처음 듣는 곡</span>')
    return "".join(b)


def render_playlist(turn: AssistantTurn, req: str | None = None):
    r = turn.response
    p, spec = r.playlist, r.spec
    rule_only = r.status == "fallback" and llm_off_only(r) and not use_llm
    ok = r.status == "ok" or rule_only
    status = ("조건 충족 · 규칙 해석" if rule_only else
              {"ok": "조건 충족", "fallback": "대체 경로 포함", "unmet": "일부 미충족"}.get(r.status, r.status))
    arts = []
    for t in r.tracks:
        if t.artist_name not in arts:
            arts.append(t.artist_name)
    arts = (arts + arts * 4)[:4]
    cover = "".join(f'<div style="background:{art_bg(a)}">{initial(a)}</div>' for a in arts)
    nov = "판정 불가" if p.novelty_actual is None else f"{round(p.novelty_actual * 100)}%"
    mood = spec.mood.model_dump() if spec.mood else {}
    gauges = "".join(
        f'<div><div class="g-label"><span>{n}</span><span>{"" if mood.get(d) is None else f"{mood[d]:.2f}"}</span></div>'
        f'<div class="g-bar {"none" if mood.get(d) is None else ""}"><span style="width:{(mood.get(d) or 0) * 100:.0f}%"></span></div></div>'
        for d, n in MOOD_KO.items())
    w = round((r.rank_summary or {}).get("w_user", 0) * 100)
    rows = "".join(
        f'<div class="tr"><div class="tr-n">{i}</div><div class="tr-art" style="background:{art_bg(t.artist_name)}">{initial(t.artist_name)}</div>'
        f'<div style="min-width:0"><div class="tr-t">{E(t.title)}</div><div class="tr-a">{E(t.artist_name)}</div><div>{badges(t)}</div></div>'
        f'<div class="tr-d">{fmt_dur(t.duration_sec)}</div></div>'
        for i, t in enumerate(r.tracks, 1))
    st.markdown(
        f'<div class="pl"><div class="pl-head"><div class="cover">{cover}</div><div class="pl-meta">'
        f'<div class="pl-kicker">PLAYLIST BY 하모</div><div class="pl-title">{E(ctx_label(spec.context))}</div>'
        f'<div class="pl-stats"><span class="status {"ok" if ok else "warn"}">{status}</span>'
        f'<span class="stat">⏱ {round(p.duration_actual_sec / 60)}분 / 목표 {round(p.duration_target_sec / 60)}분</span>'
        f'<span class="stat">🎵 {len(r.tracks)}곡</span><span class="stat">✦ 처음 듣는 곡 {nov} (목표 {round(p.novelty_target * 100)}%)</span></div>'
        f'<div class="gauges">{gauges}</div>'
        f'<div class="g-label" style="margin-top:10px"><span>추천 점수 구성</span></div><div class="mix"><div class="p" style="width:{w}%"></div><div class="s" style="width:{100 - w}%"></div></div>'
        f'<div class="mix-legend"><span><span class="dot" style="background:#22a06b"></span>내 취향 {w}%</span>'
        f'<span><span class="dot" style="background:var(--ac)"></span>오래 듣는 정도 {100 - w}%</span></div>'
        f'</div></div><div class="tracks">{rows}</div>'
        f'<div class="pl-foot">무드 게이지는 요청에서 해석한 목표값(빗금 = 지정 안 함)이고, 점수는 확률이 아니라 후보끼리의 상대 비교예요.</div></div>',
        unsafe_allow_html=True)
    with st.expander("🔎 왜 이 곡들인가요? · 근거와 검사", expanded=r.rerun_from == "EXPLAIN"):   # '왜?' 질문엔 펼쳐서
        if r.explanation:
            st.write(r.explanation.text)
            st.caption(f"설명 출처: {'Claude 다듬기' if r.explanation.source == 'llm' else '근거 템플릿'}")
        st.markdown("**제약 검사**")
        st.dataframe(pd.DataFrame([{"검사": c.name, "목표": c.target, "실제": c.actual, "통과": "✅" if c.passed else "⚠️"}
                                   for c in p.constraints]), hide_index=True, use_container_width=True)
        if r.fallbacks:
            st.markdown("**대체 경로(폴백)** — 성공으로 숨기지 않고 표시합니다")
            st.markdown("\n".join(f"- {fallback_ko(f)} (`{f}`)" for f in r.fallbacks))
        rs = r.rank_summary
        if rs:
            st.caption(f"정규화 {rs.get('normalization')}, 취향 상태 {rs.get('personal_status')}, w 방식 {rs.get('w_mode', '-')}")
        if r.rejected_counts:
            st.caption("후보에서 뺀 곡 수: " + ", ".join(f"{k} {v:,}" for k, v in r.rejected_counts.items()))
        st.caption(f"trace: {r.request_id}")
    rid = r.request_id
    st.session_state.setdefault("fb_ctx", {})[rid] = {
        "request": req or "", "title": ctx_label(spec.context), "status": status,
        "minutes": round(p.duration_actual_sec / 60), "tracks": len(r.tracks)}
    c1, c2 = st.columns([1, 5], vertical_alignment="center")
    with c1:
        st.feedback("thumbs", key=f"fb-{rid}")
    with c2:
        st.text_input("메모", key=f"fbm-{rid}", placeholder="이 플레이리스트에 한마디 (선택) — 사이드바 '피드백'에 모여요",
                      label_visibility="collapsed")


def render_turn(role: str, turn, req: str | None = None):
    if role == "user":
        st.markdown(f'<div class="me"><div>{E(turn)}</div></div>', unsafe_allow_html=True)
        return
    with st.chat_message("assistant", avatar="🎧"):
        text = turn.text
        if turn.kind == "taste":
            text = clean_text(text)
        elif turn.kind == "playlist" and turn.response is not None and llm_off_only(turn.response) and not use_llm:
            # Claude 를 끈 것은 장애가 아니라 고른 방식 → '대체 경로' 경고 대신 규칙 해석임을 알린다 (concierge 패치 제안 참고)
            text = text.replace(" 일부는 대체 경로로 계산했어요(아래 '근거'에 표시).", " (Claude 꺼짐: 요청을 규칙으로 해석했어요)")
        st.markdown(f'<div class="say">{E(text)}</div>', unsafe_allow_html=True)
        for note in user_notes(turn):
            st.warning(note, icon="⚠️")
        if turn.kind == "playlist" and turn.response and turn.response.tracks:
            render_playlist(turn, req)
        elif turn.kind == "taste" and turn.taste:
            st.markdown(taste_html(turn.taste), unsafe_allow_html=True)
        elif turn.kind == "memory" and turn.memory:
            st.markdown("".join(f'<div class="mem">📌 {E(m)}</div>' for m in turn.memory), unsafe_allow_html=True)
        elif turn.kind == "history":
            for hst in turn.history:
                names = ", ".join(E(t["title"]) for t in hst.get("tracks", [])[:4])
                st.markdown(f'<div class="hist"><b>{E(ctx_label(hst["spec"].get("context")))}</b> · '
                            f'{round(hst["result"]["duration_actual_sec"] / 60)}분 · <span class="tr-a">{names}…</span></div>',
                            unsafe_allow_html=True)
        if turn.agents:
            st.markdown('<div class="agents-used">' + "".join(f"<span>{AGENT_KO.get(a, a)}</span>" for a in turn.agents) + "</div>",
                        unsafe_allow_html=True)
        if turn.response is not None:
            st.caption(llm_note(turn.response))


prev_user = None
for role, turn in st.session_state.turns:
    render_turn(role, turn, prev_user)
    if role == "user":
        prev_user = turn

# 마지막 비서 응답의 제안 칩
last = next((t for r, t in reversed(st.session_state.turns) if r == "assistant"), None)
if last is not None and last.suggestions:
    st.markdown('<div class="chip-title">이렇게 말해 볼까요?</div>', unsafe_allow_html=True)
    chips = list(dict.fromkeys(last.suggestions))        # 같은 문장이 두 번 오면 버튼 key 가 겹쳐 화면이 깨진다
    cols = st.columns(len(chips))
    for c, s in zip(cols, chips):
        if c.button(s, key=f"chip-{len(st.session_state.turns)}-{s}", use_container_width=True):
            st.session_state.pending = s
            st.rerun()

text = st.chat_input("하모에게 말하기 — 예: 비 오는 퇴근길 30분, 잔잔하게")
if st.session_state.get("pending"):
    text, st.session_state.pending = st.session_state.pending, None
if text:
    st.session_state.turns.append(("user", text))
    with st.spinner("하모가 곡을 고르는 중…"):
        try:
            turn = concierge.handle(text, sess)
        except Exception as e:  # noqa: BLE001 — 처리되지 않은 오류도 화면을 깨지 않고 '실패'로 알린다
            turn = AssistantTurn("error", "요청을 처리하다 문제가 생겨 플레이리스트를 만들지 못했어요(실패). 다시 시도하거나 "
                                 f"'대화 새로 시작'을 눌러 주세요. ({type(e).__name__})", Route("music", "system"),
                                 suggestions=["30분 추천해줘"])
    st.session_state.turns.append(("assistant", turn))
    st.rerun()

st.markdown(
    '<div class="pl-foot" style="text-align:center;margin-top:28px">데이터: ListenBrainz 청취 기록 2023–2025 (CC0) · '
    'MusicBrainz 태그·장르 (CC BY-NC-SA 3.0, 장르로 추정한 무드 포함) · 비상업 연구용 PoC</div>',
    unsafe_allow_html=True)
