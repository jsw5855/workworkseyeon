"""HAMO — 음악 비서 UI (Streamlit).

    uv sync --extra ui
    uv run streamlit run app/hamo_app.py

화면 구성 (한 번에 한 화면)
  상단 바: HAMO(홈) · 내 취향 · 재생목록 · 설정
  홈: 질문 + 검색창 + 키워드 (처음 온 사용자는 좋아하는 아티스트 고르기)
  결과: 한 곡씩 + 저장 + 재생목록에 담기 · 비슷한 곡(라디오) · 아티스트 빼기 + '오래 사랑받는 곡 ↔ 내 취향' 조절 + 추가 검색
  내 취향(저장한 곡·기억 포함) / 재생목록(분위기별, 목록마다 어울리는 곡 추천) / 설정
백엔드는 hamo.agent.concierge.ConciergeAgent 하나만 부른다 (UI 는 계산을 하지 않는다).
"""

from __future__ import annotations

import copy
import base64
import hashlib
import html
import math
import sys
import uuid
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hamo.agent.concierge import AssistantSession, AssistantTurn, ConciergeAgent  # noqa: E402
from hamo.agent.llm import make_default_llm  # noqa: E402
from hamo.agent.memory import MemoryAgent  # noqa: E402
from hamo.agent.settings import load_agent_settings  # noqa: E402
from hamo.recommend.data import FixtureDataSource, ParquetDataSource  # noqa: E402

st.set_page_config(page_title="HAMO · 음악 비서", page_icon="🎧", layout="wide", initial_sidebar_state="collapsed")

CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable.min.css');
:root { --ac:#A9BFA8; --ac2:#66776A; --ac-soft:#1D241E; --ink:#E8E9E6; --mute:#8D928C; --line:#2A2E2A; --card:#171917; --bg:#0F100F; }
html, body, [class*="css"], .stMarkdown, button, input, textarea {
  font-family:"Pretendard Variable", Pretendard, -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif !important; }
.stApp { background:var(--bg); }
#MainMenu, footer, [data-testid="stDecoration"] { visibility:hidden; height:0; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display:none; }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:720px; }
.q { text-align:center; font-size:1.6rem; font-weight:600; color:var(--ink); margin:7vh 0 1.2rem; word-break:keep-all; }
.sec { color:var(--mute); font-size:.9rem; margin:1.6rem 0 .4rem; }

.stButton > button, [data-testid="stFormSubmitButton"] > button { border-radius:10px; border:1px solid var(--line);
  background:transparent; color:var(--ink); min-height:40px; }
.stButton > button p { white-space:nowrap; }
.stButton > button:hover { border-color:var(--ac); color:var(--ac); }
.stButton > button[kind="tertiary"] { border:0; background:transparent; color:var(--mute); }
.stButton > button[kind="tertiary"]:hover { color:var(--ac); }
.st-key-logo button p { font-size:1.15rem; font-weight:700; letter-spacing:.14em; color:var(--ink); }
button[kind="primary"], button[kind="primaryFormSubmit"], a[kind="primary"] {
  background:var(--ac) !important; border-color:var(--ac) !important; color:#10140f !important; }
button[kind="primary"] p, button[kind="primaryFormSubmit"] p { color:#10140f !important; font-weight:600; }
button:disabled { opacity:.35; }
[data-testid="stForm"] { border:1px solid var(--line); border-radius:14px; background:var(--card); padding:6px 6px 6px 8px; }
[data-testid="stForm"] [data-baseweb="input"], [data-testid="stForm"] [data-baseweb="base-input"],
[data-testid="stForm"] [data-testid="stTextInputRootElement"] { background:transparent; border:0; box-shadow:none; }
[data-testid="InputInstructions"] { display:none; }

.st-key-hero { min-height:calc(100vh - 140px); }

.st-key-songcard { position:relative; background:var(--card); border-radius:16px; padding:72px 24px 64px; margin:4px 0 14px; }
.st-key-songcard [data-testid="stElementContainer"], .st-key-songcard [data-testid="stMarkdown"] { width:100% !important; }
.st-key-songcard .st-key-heart { position:absolute; top:14px; right:14px; width:auto !important; z-index:2; }
.st-key-heart button p { font-size:1.7rem; line-height:1; }
.st-key-songcard .st-key-heart button { color:var(--ac); }
.st-key-prev button p, .st-key-next button p { font-size:1.4rem; }
.song { text-align:center; }
.wave { display:block; width:100vw !important; max-width:none !important; height:clamp(180px,38vh,360px); position:relative; left:50%; transform:translateX(-50%); margin-top:2vh; }
.wavebox { width:100%; }
.st-key-hero [data-testid="stElementContainer"], .st-key-hero [data-testid="stMarkdown"] { width:100% !important; }
[data-testid="stMain"] { overflow-x:hidden; }
.cover { position:relative; width:290px; height:200px; margin:0 auto 44px; }
.disc { position:absolute; right:0; top:5px; width:190px; height:190px; border-radius:50%; animation:spin 4s linear infinite;
  background:radial-gradient(circle at 74% 50%, #10140f 0 4px, transparent 5px),
    radial-gradient(circle, var(--card) 0 4px, var(--ac) 5px 32px, transparent 33px),
    conic-gradient(transparent 0 35deg, rgba(232,233,230,.20) 60deg, transparent 85deg 215deg, rgba(232,233,230,.20) 240deg, transparent 265deg),
    repeating-radial-gradient(circle, #0a0b0a 0 4px, #343b34 5px, #0a0b0a 6px); }
@keyframes spin { to { transform:rotate(360deg); } }
.art { position:absolute; left:0; top:0; box-shadow:8px 0 18px rgba(0,0,0,.45); width:200px; height:200px; border-radius:12px; display:flex; align-items:center;
  justify-content:center; font-size:3.4rem; font-weight:600; color:#10140f; }
.song .t { font-size:1.25rem; font-weight:600; color:var(--ink); }
.song .a { color:var(--mute); margin:12px 0 26px; }
.bd { display:inline-block; font-size:.76rem; padding:3px 10px; margin:3px; border-radius:999px; background:var(--ac-soft); color:var(--ac); }
.row { display:flex; gap:14px; align-items:center; }
.mini { width:44px; height:44px; border-radius:8px; flex:none; display:flex; align-items:center; justify-content:center;
  color:#10140f; font-weight:600; }
.say { background:var(--card); border-radius:12px; padding:14px 18px; margin:8px 0 14px; }

.taste { border-radius:14px; padding:20px; background:var(--card); }
.taste h4 { margin:0 0 10px; color:var(--ink); }
.tr-a { color:var(--mute); font-size:.82rem; }
.tr-art { width:26px; height:26px; border-radius:6px; display:flex; align-items:center; justify-content:center; color:#10140f; font-weight:600; }
.tag { display:inline-block; font-size:.8rem; padding:4px 11px; margin:2px 4px 2px 0; border-radius:999px; background:var(--ac-soft); color:var(--ac); }
.tag.lg { font-size:.9rem; }
.mood-row { display:grid; grid-template-columns:70px 1fr 38px; gap:8px; align-items:center; font-size:.78rem; color:var(--mute); margin:6px 0; }
.mood-track { position:relative; height:6px; border-radius:6px; background:var(--line); }
.mood-track > span { position:absolute; left:0; top:0; bottom:0; border-radius:6px; background:var(--ac); }
.mood-track > i { position:absolute; top:-3px; width:2px; height:12px; background:var(--ink); }
.mix { display:flex; height:6px; border-radius:6px; overflow:hidden; margin-top:4px; gap:2px; }
.mix .p { background:var(--ac); } .mix .s { background:var(--ac2); }
.mix-legend { font-size:.74rem; color:var(--mute); margin-top:4px; display:flex; gap:12px; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:4px; }
.mem { display:inline-block; font-size:.82rem; padding:5px 11px; margin:3px 4px 3px 0; border-radius:8px; background:var(--ac-soft); color:var(--ac); }
/* 재생목록 */
.pl-card { border-radius:14px; background:var(--card); padding:16px; margin-bottom:6px; }
.pl-cover { width:100%; aspect-ratio:1/1; border-radius:10px; display:grid; grid-template-columns:1fr 1fr; overflow:hidden; gap:2px; margin-bottom:12px; }
.pl-cover > div { display:flex; align-items:center; justify-content:center; font-size:1.3rem; font-weight:600; color:#10140f; }
.pl-cover.empty { display:flex; align-items:center; justify-content:center; background:var(--ac-soft); color:var(--ac); font-size:2.2rem; }
.pl-name { font-size:1.02rem; font-weight:600; color:var(--ink); }
.pl-sub { color:var(--mute); font-size:.78rem; margin-top:3px; word-break:keep-all; min-height:2.4em; }
.pl-cover.one { display:flex; align-items:center; justify-content:center; font-size:2.6rem; font-weight:600; color:#10140f; }
.pl-head { display:flex; gap:18px; align-items:center; margin:6px 0 10px; }
.pl-head .pl-cover { width:120px; flex:none; margin:0; }
.pl-head h3 { margin:0; color:var(--ink); }
.pl-row { display:grid; grid-template-columns:28px 44px 1fr auto; gap:12px; align-items:center; }
.pl-row .n { color:var(--mute); font-size:.8rem; text-align:right; }
.pl-row .d { color:var(--mute); font-size:.8rem; }
.pick { font-size:.72rem; color:#10140f; background:var(--ac); border-radius:999px; padding:1px 7px; margin-left:6px; }
[data-testid="stPopover"] button { border-radius:10px; }
.st-key-wbox { background:var(--card); border-radius:14px; padding:12px 18px 0; margin:0 0 12px; }
.wlab { display:flex; justify-content:space-between; font-size:.8rem; color:var(--mute); }
.wlab b { color:var(--ink); font-weight:600; }
.st-key-wbox [data-testid="stSliderTickBar"] { display:none; }
.st-key-onb { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px 18px 10px; margin:6px 0 10px; }
.st-key-onb button[kind="pillsActive"] { background:var(--ac) !important; border-color:var(--ac) !important; }
.st-key-onb button[kind="pillsActive"] p { color:#10140f !important; font-weight:600; }
.onb-t { font-size:1.05rem; font-weight:600; color:var(--ink); margin-bottom:4px; }
.sug-h { display:flex; align-items:baseline; gap:10px; }
.foot { text-align:center; font-size:.7rem; color:#5f645e; margin-top:36px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

CTX_KO = {"rainy": "비 오는 날", "commute": "출퇴근길", "focus": "집중", "running": "운동", "sleep": "잠들기 전", "party": "파티"}
MOOD_KO = {"valence": "밝기", "energy": "에너지", "acousticness": "어쿠스틱"}
E = html.escape


# ---------------------------------------------------------------- 백엔드 준비 (캐시)
# 데이터 모드: real = data/processed (이 PC의 전체 실데이터, git 제외), demo = demo/data (공개 저장소의 작은 묶음,
# scripts/build_demo_bundle.py), fixture = 코드 안의 합성 데이터. 있는 것만 고를 수 있게 한다.
DATA_DIRS = {"real": "data/processed", "demo": "demo/data"}
MODE_KO = {"real": "실데이터", "demo": "데모 데이터", "fixture": "합성 데이터"}
FEEDBACK_REPO = "https://github.com/jsw5855/workworkseyeon"


def available_modes() -> list[str]:
    return [m for m, d in DATA_DIRS.items() if (ROOT / d / "listenbrainz" / "catalog.parquet").exists()] + ["fixture"]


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
def get_concierge(mode: str, use_llm: bool) -> ConciergeAgent:
    ds, s = get_data(mode)
    llm = make_default_llm(s["llm"], s["timeout_sec"]) if use_llm else None
    return ConciergeAgent(ds, s, llm, ROOT / "runs" / "agent_trace.jsonl", root=ROOT)


@st.cache_data(show_spinner=False)
def demo_personas(mode: str) -> list[tuple[str, str, str]]:
    """(라벨, user_id, 설명). 원래 ID 대신 짧은 해시만 보여 준다."""
    if mode == "fixture":
        return [("기록 많은 사용자", "u_rich", "합성 데이터"), ("기록 적은 사용자", "u_sparse", "합성 데이터"),
                ("새 사용자", "u_notag", "합성 데이터")]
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
@st.cache_data(show_spinner=False)
def wave_img() -> str:
    """첫 화면의 움직이는 소리 파동 (직접 그린 SVG 애니메이션, 실제 소리에 반응하지는 않는다)."""
    frames = 36

    def path(j: int, t: float) -> str:
        pts = []
        for x in range(0, 1201, 10):
            env = math.sin(math.pi * x / 1200) ** 2.2
            beat = .72 + .28 * math.sin(2 * t + x / 170)
            y = 180 + env * beat * (95 * math.sin((x + 120) / 95 + j * .23 - t)
                                    + 30 * math.sin((x + 120) / 41 - j * .4 - 2 * t) + (j - 7.5) * 5)
            pts.append(f"{x} {y:.1f}")
        return "M" + "L".join(pts)

    lines = []
    for j in range(16):
        keys = [path(j, 2 * math.pi * f / frames) for f in range(frames)]
        op = .18 + .82 * (1 - abs(j - 7.5) / 8)
        lines.append(f'<path d="{keys[0]}" fill="none" stroke="#A9BFA8" stroke-width="1.4" opacity="{op:.2f}" '
                     f'vector-effect="non-scaling-stroke"><animate attributeName="d" dur="5s" repeatCount="indefinite" '
                     f'values="{";".join(keys + keys[:1])}"/></path>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 30 1200 300" preserveAspectRatio="none">'
           + "".join(lines) + "</svg>")
    data = base64.b64encode(svg.encode()).decode()
    return f'<div class="wavebox"><img class="wave" alt="" src="data:image/svg+xml;base64,{data}"></div>'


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
                          f'border-radius:8px;font-size:.7rem;background:{cover(a["name"])}">{initial(a["name"])}</div>'
                          f'<span style="font-size:.8rem">{E(a["name"])}</span></div>' for a in card.top_artists[:4]) + "</div>")
    moods = mood_rows(card.mood, card.catalog_mood_median)
    mood_block = (f'<div class="tr-a" style="margin:10px 0 0">분위기 (막대: 내 기록 · 세로선: 전체 곡 중앙값, 장르 태그 기반 추정)</div>{moods}'
                  if moods else "")
    w = round(card.w * 100)
    mix = (f'<div class="tr-a" style="margin-top:10px">추천 점수 구성</div><div class="mix"><div class="p" style="width:{w}%"></div>'
           f'<div class="s" style="width:{100 - w}%"></div></div><div class="mix-legend"><span><span class="dot" style="background:var(--ac)"></span>'
           f'내 취향 {w}%</span><span><span class="dot" style="background:var(--ac2)"></span>오래 듣는 정도 {100 - w}%</span></div>')
    return f'<div class="taste"><h4>{E(title)}</h4>{tags}{arts}{mood_block}{mix}</div>'



# ---------------------------------------------------------------- 화면 상태
KEYWORDS = ["비 오는 날 30분", "퇴근길 30분", "집중 30분", "잠들기 전 30분"]
MOOD_CARDS = [("잔잔한 피아노", "잔잔한 어쿠스틱 30분"), ("새벽 감성", "잠들기 전 어둡고 잔잔하게 30분"),
              ("집중 비트", "집중할 때 듣는 비트 30분"), ("따뜻한 팝", "밝고 잔잔하게 30분")]
CARD_LIMIT = 5                                         # "이런 음악은 어때요?" 카드는 5곡만
COVERS = ["#A9BFA8", "#8FA595", "#B9C4B2", "#7F9488"]


# 분위기별 재생목록: 이름 → (설명, 분위기 중심값, "더 찾기" 검색어).
# 중심값은 카탈로그 무드(장르 태그 기반 추정)를 표준화한 값(평균 0, 표준편차 1) 기준. 원래 값은 0.5 근처에 몰려 있어서
# 그대로 쓰면 대부분 한 목록으로 쏠린다. 데모 카탈로그 기준 분포: 집중 33% · 잔잔한 22% · 운동 21% · 신나는 18% · 새벽 감성 6%.
PLAYLIST_MOODS: dict[str, tuple[str, dict[str, float], str]] = {
    "잔잔한": ("조용하고 부드러운 곡", {"valence": 0.0, "energy": -1.2, "acousticness": 1.2}, "잔잔한 어쿠스틱 30분"),
    "신나는": ("밝고 에너지 있는 곡", {"valence": 1.2, "energy": 0.8, "acousticness": -0.5}, "밝고 신나게 30분"),
    "집중": ("튀지 않고 흐름이 이어지는 곡", {"valence": -0.2, "energy": 0.0, "acousticness": 0.0}, "집중 30분"),
    "새벽 감성": ("어둡고 차분한 곡", {"valence": -1.2, "energy": -0.6, "acousticness": 0.3}, "잠들기 전 어둡고 잔잔하게 30분"),
    "운동": ("빠르고 힘 있는 곡", {"valence": 0.0, "energy": 1.3, "acousticness": -0.8}, "운동 30분"),
}
NO_MOOD = "분위기 지정 안 함"


def new_playlists() -> dict:
    return {name: {"mood": name, "tracks": {}} for name in PLAYLIST_MOODS}


def cover(s: str) -> str:
    return COVERS[hue(s) % len(COVERS)]


def go(screen: str) -> None:
    st.session_state.screen = screen
    st.session_state.pl_open = None


def ask(text: str, fresh: bool = False, limit: int | None = None) -> None:
    """검색 예약. fresh=True 면 이전 조건을 이어받지 않는다 (첫 화면에서 시작하는 검색)."""
    st.session_state.pending = (text, fresh, limit)


def submit(box: str, fresh: bool) -> None:
    text = st.session_state.get(box, "").strip()
    if text:
        ask(text, fresh)


def toggle_save(track_key: str, title: str, artist: str) -> None:
    saved = st.session_state.saved
    if saved.pop(track_key, None) is None:
        saved[track_key] = {"title": title, "artist": artist}


def move(step: int) -> None:
    st.session_state.idx += step


def search_box(box: str, placeholder: str, button: str, fresh: bool) -> None:
    with st.form(f"form-{box}", clear_on_submit=True):
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.text_input("검색", key=box, placeholder=placeholder, label_visibility="collapsed")
        c2.form_submit_button(button, type="primary", width="stretch", on_click=submit, args=(box, fresh))


# ---------------------------------------------------------------- 설정값 (설정 화면을 벗어나도 유지)
modes = available_modes()
cfg = st.session_state.setdefault("cfg", {"mode": modes[0], "label": None, "use_llm": False, "overall": ""})
mode = cfg["mode"]
try:
    personas = demo_personas(mode)
except Exception as e:  # noqa: BLE001
    st.error(f"실데이터를 찾지 못했어요: {e}")
    cfg["mode"] = "fixture"
    st.stop()
labels = [p[0] for p in personas]
label = cfg["label"] if cfg["label"] in labels else labels[0]
_, user_id, persona_sub = next(p for p in personas if p[0] == label)

use_llm = cfg["use_llm"]
concierge = get_concierge(mode, use_llm)
if "sid" not in st.session_state:          # 브라우저 세션 id: 공유 데모에서 기억·피드백을 사람별로 나눈다
    st.session_state.sid = uuid.uuid4().hex[:10]


def new_session(prev: AssistantSession | None = None) -> AssistantSession:
    s_ = concierge.start(user_id, memory_scope=None if mode == "real" else st.session_state.sid)
    if prev is not None:                    # 새 검색이어도 화면에서 정한 가중치·처음 고른 취향은 이어 간다
        s_.state.w_override = prev.state.w_override
        if prev.state.seed_profile is not None:
            s_.state.seed_profile = prev.state.seed_profile
            s_.state.profile_version = prev.state.profile_version
    return s_


DEFAULT_W = float(get_data(mode)[1]["personal"].get("fixed_w") or 0.5)
W_STEPS = [0.0, 0.25, 0.5, 0.75, 1.0]


key = f"{mode}|{user_id}|{use_llm}"
if st.session_state.get("key") != key:
    st.session_state.update(key=key, sess=new_session(),
                            screen="settings" if st.session_state.get("screen") == "settings" else "home", turn=None, asked="", idx=0, saved={}, pending=None,
                            playlists=new_playlists(), pl_open=None, action=None, w_slider=DEFAULT_W, seed_names=[],
                            onb_skip=False, onb_pick=[], sug_cache={})

if st.session_state.pending:
    text, fresh, limit = st.session_state.pending
    st.session_state.pending = None
    if fresh:
        st.session_state.sess = new_session(st.session_state.sess)
    with st.spinner("HAMO가 곡을 고르는 중…"):
        turn = concierge.handle(text, st.session_state.sess)
    if turn.kind == "taste":
        st.session_state.screen = "taste"
    else:
        st.session_state.update(screen="result", turn=turn, asked=text, idx=0, limit=limit)


def act(name: str, arg=None) -> None:
    """화면 버튼 동작 예약 (문장 없이 에이전트 기능을 바로 부른다)."""
    st.session_state.action = (name, arg)


if st.session_state.get("action"):
    name_, arg_ = st.session_state.action
    st.session_state.action = None
    s_ = st.session_state.sess
    upd: dict = {}
    with st.spinner("HAMO가 다시 고르는 중…"):
        if name_ == "weight":
            turn = concierge.set_weight(s_, arg_)
        elif name_ == "radio":
            turn = concierge.radio_from_track(s_, arg_[0])
            upd = {"asked": f"📻 {arg_[1]} 라디오", "limit": None}
        else:                                        # exclude: (아티스트, 라디오 시작 곡 | None)
            artist, seed = arg_
            turn = concierge.exclude_artist(s_, artist, rebuild=seed is None)
            if seed is not None and seed[2] != artist:      # 라디오 화면이면 같은 곡에서 라디오를 다시
                t2 = concierge.radio_from_track(s_, seed[0])
                t2.text, t2.memory = turn.text + " " + t2.text, turn.memory
                turn = t2
    if turn is not None:
        st.session_state.update(screen="result", turn=turn, idx=0, **upd)

sess: AssistantSession = st.session_state.sess
screen = st.session_state.screen

# ---------------------------------------------------------------- 상단 바
nav = st.columns([5, 1.2, 1.3, 1], vertical_alignment="center")
nav[0].button("HAMO", key="logo", type="tertiary", on_click=go, args=("home",), help="첫 화면으로")
for col, (name, target) in zip(nav[1:], (("내 취향", "taste"), ("재생목록", "playlists"), ("설정", "settings"))):
    col.button(name, key=f"nav-{name}", type="tertiary", on_click=go, args=(target,), width="stretch")


# ---------------------------------------------------------------- 화면
def seed_pick() -> None:
    keys = list(st.session_state.get("onb_pick") or [])
    names = {a["artist_key"]: a["name"] for a in concierge.starter_artists()}
    if concierge.seed_taste(st.session_state.sess, keys):
        st.session_state.seed_names = [names.get(k, k) for k in keys]
        st.session_state.w_slider = st.session_state.sess.state.w_override if st.session_state.sess.state.w_override is not None else DEFAULT_W


def reset_seed() -> None:
    s_ = st.session_state.sess
    s_.state.seed_profile, s_.state.profile_version, s_.state.cache = None, None, {}
    st.session_state.update(seed_names=[], onb_pick=[], onb_skip=False)


def onboarding() -> None:
    """처음 온 사용자: 좋아하는 아티스트를 골라 첫 취향을 만든다 (고른 아티스트들의 장르 태그 평균)."""
    if sess.state.seed_profile is not None:
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.markdown(f'<div class="tr-a">고른 아티스트로 취향을 만들었어요: {E(", ".join(st.session_state.seed_names))}</div>',
                    unsafe_allow_html=True)
        c2.button("다시 고르기", key="onb-redo", type="tertiary", on_click=reset_seed)
        return
    if st.session_state.get("onb_skip"):
        st.button("좋아하는 아티스트 고르기", key="onb-open", type="tertiary", on_click=lambda: st.session_state.update(onb_skip=False))
        return
    opts = {a["artist_key"]: a for a in concierge.starter_artists()}
    if not opts:
        return
    with st.container(key="onb"):
        st.markdown('<div class="onb-t">처음이시네요! 좋아하는 아티스트를 3명 이상 골라 주세요</div>'
                    '<div class="tr-a">고른 아티스트의 장르로 첫 취향을 만들어요. 건너뛰면 오래 사랑받는 곡 위주로 추천해요.</div>',
                    unsafe_allow_html=True)
        st.pills("아티스트", list(opts), key="onb_pick", selection_mode="multi", label_visibility="collapsed",
                 format_func=lambda k: opts[k]["name"])
        n = len(st.session_state.get("onb_pick") or [])
        c1, c2 = st.columns([3, 1])
        c1.button(f"이 취향으로 시작 ({n}명 선택)", key="onb-go", type="primary", disabled=n < 3, on_click=seed_pick, width="stretch")
        c2.button("건너뛰기", key="onb-skip", on_click=lambda: st.session_state.update(onb_skip=True), width="stretch")


def home_screen() -> None:
    with st.container(key="hero"):                     # 첫 화면은 질문·검색·키워드만
        st.markdown('<div class="q">어떤 음악이 듣고 싶어?</div>', unsafe_allow_html=True)
        search_box("q_home", "상황이나 기분을 말해 주세요", "검색", True)
        for col, query in zip(st.columns(4), KEYWORDS):
            col.button(query, key=f"kw-{query}", type="tertiary", on_click=ask, args=(query, True), width="stretch")
        if user_id == "__new_user__":
            onboarding()
        st.markdown(wave_img(), unsafe_allow_html=True)
    st.markdown('<div class="sec">이런 음악은 어때요?</div>', unsafe_allow_html=True)
    for i, (col, (name, query)) in enumerate(zip(st.columns(4), MOOD_CARDS)):
        col.button(name, key=f"mood-{i}", on_click=ask, args=(query, True, CARD_LIMIT), width="stretch")


def track_keywords(track_key: str) -> str:
    """카탈로그의 장르 태그 (아티스트 태그 기반)."""
    cat = get_data(mode)[0].catalog()
    row = cat.loc[cat.track_key == track_key, "tags"]
    tags = row.iloc[0] if len(row) else None
    if tags is None or isinstance(tags, float):
        return ""
    return "".join(f'<span class="bd">#{E(str(t))}</span>' for t in list(tags)[:4])


def weight_box(r) -> None:
    """'오래 사랑받는 곡 ↔ 내 취향' 조절 (가중치 w). 움직이면 같은 조건으로 다시 고른다."""
    ok = r.rank_summary.get("personal_status") == "ok"
    with st.container(key="wbox"):
        st.markdown('<div class="wlab"><span>◀ <b>오래 사랑받는 곡</b> (많은 사람이 계속 듣는)</span>'
                    '<span><b>내 취향</b> (내가 듣던 장르) ▶</span></div>', unsafe_allow_html=True)
        st.select_slider("추천 기준", W_STEPS, key="w_slider", label_visibility="collapsed", disabled=not ok,
                         format_func=lambda v: f"취향 {round(v * 100)}%", on_change=lambda: act("weight", st.session_state.w_slider))
        if not ok:
            st.caption("들은 기록이 없어 지금은 오래 사랑받는 곡 기준으로만 골라요. 처음 온 사용자는 홈에서 좋아하는 아티스트를 고르면 조절할 수 있어요.")


def result_screen() -> None:
    turn: AssistantTurn = st.session_state.turn
    r = turn.response
    tracks = r.tracks[:st.session_state.get("limit")] if (turn.kind in ("playlist", "memory") and r) else []
    idx = max(0, min(st.session_state.idx, len(tracks) - 1))
    st.session_state.idx = idx
    head, close = st.columns([8, 1], vertical_alignment="center")
    count = f" · {idx + 1} / {len(tracks)} · 총 {round(sum(x.duration_sec for x in tracks) / 60)}분" if tracks else ""
    asked = st.session_state.asked
    head.markdown(f'{E(asked) if asked.startswith("📻") else chr(34) + E(asked) + chr(34)}{count}', unsafe_allow_html=True)
    close.button("✕", key="close", on_click=go, args=("home",), help="첫 화면으로")

    if not tracks:                                     # 되묻기·기억·도움말·오류
        st.markdown(f'<div class="say">{E(turn.text)}</div>', unsafe_allow_html=True)
        for h in turn.history:
            st.markdown(f'- {E(ctx_label(h["spec"].get("context")))} · {round(h["result"]["duration_actual_sec"] / 60)}분')
        for col, s in zip(st.columns(max(1, len(turn.suggestions))), turn.suggestions):
            col.button(s, key=f"sug-{s}", on_click=ask, args=(s,), width="stretch")
    else:
        if turn.notice:
            st.markdown(f'<div class="say">{E(turn.notice)}</div>', unsafe_allow_html=True)
        elif r.status == "unmet" or turn.memory or r.spec is None:   # 미충족·기억 확인·라디오 설명은 숨기지 않는다
            st.caption(turn.text)
        if r.spec is not None:
            weight_box(r)
        t = tracks[idx]
        left, mid, right = st.columns([1, 9, 1], vertical_alignment="center")
        left.button(r"\<\<", key="prev", type="tertiary", on_click=move, args=(-1,), disabled=idx == 0, width="stretch")
        saved = t.track_key in st.session_state.saved
        with mid.container(key="songcard"):
            st.button("♥" if saved else "♡", key="heart", type="tertiary", on_click=toggle_save,
                      args=(t.track_key, t.title, t.artist_name), help="저장 해제" if saved else "저장")
            st.markdown(f'<div class="song"><div class="cover"><div class="disc"></div><div class="art" style="background:{cover(t.artist_name)}">{initial(t.artist_name)}</div></div>'
                        f'<div class="t">{E(t.title)}</div><div class="a">{E(t.artist_name)} · {fmt_dur(t.duration_sec)}</div>'
                        f'{track_keywords(t.track_key)}</div>', unsafe_allow_html=True)
        right.button(r"\>\>", key="next", type="tertiary", on_click=move, args=(1,), disabled=idx == len(tracks) - 1, width="stretch")
        with mid:
            seed = None if r.spec is not None else (tracks[0].track_key, tracks[0].title, tracks[0].artist_name)
            a1, a2, a3 = st.columns([1.35, 1, 1.15])
            with a1:
                add_to_playlist(t)
            a2.button("📻 비슷한 곡", key="radio", on_click=act, args=("radio", (t.track_key, t.title)), width="stretch",
                      help="이 곡에서 시작하는 라디오: 장르 태그가 비슷한 아티스트의 곡을 이어요")
            a3.button("🚫 가수 빼기", key="excl", on_click=act, args=("exclude", (t.artist_name, seed)), width="stretch",
                      help=f"앞으로 {t.artist_name}의 곡은 추천하지 않아요 ('내 취향'에서 기억을 지울 수 있어요)")

    search_box("q_more", "더 구체적으로: 조금 더 신나게", "추가 검색", False)


def saved_list() -> None:
    st.markdown('<div class="sec">저장한 곡</div>', unsafe_allow_html=True)
    st.caption("이번 접속에서 저장한 곡만 보여요" if st.session_state.saved else "아직 저장한 곡이 없어요")
    for k, v in list(st.session_state.saved.items()):
        c1, c2 = st.columns([8, 1], vertical_alignment="center")
        c1.markdown(f'<div class="row"><div class="mini" style="background:{cover(v["artist"])}">{initial(v["artist"])}</div>'
                    f'<div><div>{E(v["title"])}</div><div class="tr-a">{E(v["artist"])}</div></div></div>', unsafe_allow_html=True)
        c2.button("♥", key=f"del-{k}", on_click=toggle_save, args=(k, v["title"], v["artist"]), help="저장 해제")


# ---------------------------------------------------------------- 재생목록
def track_mood(track_key: str) -> dict[str, float]:
    """카탈로그의 곡 무드(장르 태그 기반 추정). 없으면 빈 dict."""
    cat = get_data(mode)[0].catalog()
    row = cat.loc[cat.track_key == track_key]
    if not len(row):
        return {}
    out = {}
    for d in MOOD_KO:
        v = row.iloc[0].get(d) if d in row.columns else None
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            out[d] = float(v)
    return out


@st.cache_data(show_spinner=False)
def mood_stats(mode_: str) -> dict[str, tuple[float, float]]:
    """카탈로그 무드 차원별 (평균, 표준편차)."""
    cat = get_data(mode_)[0].catalog()
    out = {}
    for d in MOOD_KO:
        if d in cat.columns:
            col = pd.to_numeric(cat[d], errors="coerce").dropna()
            if len(col) > 1 and col.std() > 0:
                out[d] = (float(col.mean()), float(col.std()))
    return out


def suggest_playlist(track_key: str) -> str | None:
    """곡 무드(표준화)와 가장 가까운 분위기 재생목록 (무드 정보가 없으면 None)."""
    stats = mood_stats(mode)
    m = {d: (v - stats[d][0]) / stats[d][1] for d, v in track_mood(track_key).items() if d in stats}
    if not m:
        return None
    def dist(name: str) -> float:
        c = PLAYLIST_MOODS[name][1]
        return sum((m[d] - c[d]) ** 2 for d in m)
    return min(PLAYLIST_MOODS, key=dist)


def toggle_in_playlist(name: str, t: dict) -> None:
    tracks = st.session_state.playlists[name]["tracks"]
    if tracks.pop(t["key"], None) is None:
        tracks[t["key"]] = {"title": t["title"], "artist": t["artist"], "dur": t["dur"]}


def make_playlist(name_box: str, mood_box: str, track: dict | None = None) -> None:
    name = st.session_state.get(name_box, "").strip()[:30]
    if not name:
        return
    pls = st.session_state.playlists
    if name not in pls:
        mood_name = st.session_state.get(mood_box) if mood_box else None
        pls[name] = {"mood": mood_name if mood_name in PLAYLIST_MOODS else None, "tracks": {}}
    if track:
        pls[name]["tracks"][track["key"]] = {"title": track["title"], "artist": track["artist"], "dur": track["dur"]}
    st.session_state[name_box] = ""


def add_to_playlist(t) -> None:
    """곡 카드 아래: 재생목록 고르기 (곡 무드에 가까운 목록에 '추천' 표시)."""
    info = {"key": t.track_key, "title": t.title, "artist": t.artist_name, "dur": int(t.duration_sec)}
    pls = st.session_state.playlists
    inside = [n for n, p in pls.items() if t.track_key in p["tracks"]]
    label = f"✓ {', '.join(inside)}에 담김" if inside else "＋ 재생목록에 담기"
    pick = suggest_playlist(t.track_key)
    with st.popover(label, width="stretch"):
        if pick:
            st.caption(f"이 곡은 분위기가 '{pick}'에 가까워요 (장르 태그로 추정)")
        for i, (name, p) in enumerate(pls.items()):
            mark = "✓ " if t.track_key in p["tracks"] else ""
            star = " · 추천" if name == pick else ""
            st.button(f"{mark}{name} ({len(p['tracks'])}곡){star}", key=f"addpl-{i}", on_click=toggle_in_playlist,
                      args=(name, info), width="stretch", type="primary" if name == pick and not mark else "secondary")
        with st.form("form-quickpl", clear_on_submit=False, border=False):
            c1, c2 = st.columns([2.6, 1], vertical_alignment="center")
            c1.text_input("새 재생목록", key="quickpl", placeholder="새 재생목록 이름", label_visibility="collapsed")
            c2.form_submit_button("만들기", on_click=make_playlist, args=("quickpl", "", info))


def pl_cover(p: dict, name: str) -> str:
    arts = [v["artist"] for v in p["tracks"].values()]
    seen = list(dict.fromkeys(arts))[:4]
    if not seen:
        return '<div class="pl-cover empty">♪</div>'
    if len(seen) == 1:
        return f'<div class="pl-cover one" style="background:{cover(seen[0])}">{initial(seen[0])}</div>'
    cells = (seen * 4)[:4]
    return '<div class="pl-cover">' + "".join(f'<div style="background:{cover(a)}">{initial(a)}</div>' for a in cells) + "</div>"


def pl_sub(p: dict) -> str:
    n = len(p["tracks"])
    mins = round(sum(v["dur"] for v in p["tracks"].values()) / 60)
    desc = PLAYLIST_MOODS[p["mood"]][0] if p.get("mood") in PLAYLIST_MOODS else "직접 만든 재생목록"
    return f"{desc} · {n}곡" + (f" · {mins}분" if n else "")


def sort_saved() -> None:
    """♥ 저장한 곡을 무드가 가장 가까운 분위기 재생목록에 나눠 담는다."""
    for k, v in st.session_state.saved.items():
        name = suggest_playlist(k)
        if name:
            cat = get_data(mode)[0].catalog()
            row = cat.loc[cat.track_key == k, "duration_sec"]
            st.session_state.playlists[name]["tracks"][k] = {"title": v["title"], "artist": v["artist"],
                                                             "dur": int(row.iloc[0]) if len(row) else 0}


def open_pl(name: str | None) -> None:
    st.session_state.pl_open = name


def delete_pl(name: str) -> None:
    st.session_state.playlists.pop(name, None)
    st.session_state.pl_open = None


def remove_from_pl(name: str, k: str) -> None:
    st.session_state.playlists[name]["tracks"].pop(k, None)


def playlist_detail(name: str) -> None:
    p = st.session_state.playlists[name]
    st.button("← 재생목록", key="pl-back", type="tertiary", on_click=open_pl, args=(None,))
    st.markdown(f'<div class="pl-head">{pl_cover(p, name)}<div><h3>{E(name)}</h3><div class="pl-sub">{E(pl_sub(p))}</div></div></div>',
                unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    if p.get("mood") in PLAYLIST_MOODS:
        b1.button(f"'{name}' 분위기로 더 찾기", key="pl-more", type="primary", width="stretch",
                  on_click=ask, args=(PLAYLIST_MOODS[p["mood"]][2], True))
    else:
        b1.button("새 곡 찾으러 가기", key="pl-more", type="primary", width="stretch", on_click=go, args=("home",))
    if p.get("mood") not in PLAYLIST_MOODS or p.get("mood") != name:
        b2.button("재생목록 삭제", key="pl-del", width="stretch", on_click=delete_pl, args=(name,))
    if not p["tracks"]:
        st.markdown('<div class="tr-a" style="margin-top:18px">아직 곡이 없어요. 아래 추천곡을 담거나, 추천 화면의 곡 카드 아래 '
                    '"＋ 재생목록에 담기"로 넣어 보세요.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sec">곡</div>', unsafe_allow_html=True)
        for i, (k, v) in enumerate(list(p["tracks"].items()), 1):
            c1, c2 = st.columns([10, 1], vertical_alignment="center")
            c1.markdown(f'<div class="pl-row"><span class="n">{i}</span><div class="mini" style="background:{cover(v["artist"])}">'
                        f'{initial(v["artist"])}</div><div><div>{E(v["title"])}</div><div class="tr-a">{E(v["artist"])}</div></div>'
                        f'<span class="d">{fmt_dur(v["dur"]) if v["dur"] else ""}</span></div>', unsafe_allow_html=True)
            c2.button("✕", key=f"pl-rm-{i}", type="tertiary", on_click=remove_from_pl, args=(name, k), help="재생목록에서 빼기")
    pl_suggestions(name, p)


def pl_suggestions(name: str, p: dict) -> None:
    """목록 아래 '어울리는 곡': 담긴 곡의 아티스트와 장르가 비슷하고, 분위기 목록이면 그 분위기에 가까운 곡."""
    keys = list(p["tracks"])
    mood_ = p.get("mood") if p.get("mood") in PLAYLIST_MOODS else None
    ck = (key, name, tuple(keys), tuple(sorted(sess.state.saved_settings.get("exclude_artist_names", []))),
          sess.state.seed_profile is not None)
    cache = st.session_state.setdefault("sug_cache", {})
    if ck not in cache:
        cache.clear()
        cache[ck] = concierge.suggest_for(sess, keys, PLAYLIST_MOODS[mood_][1] if mood_ else None, n=5)
    sugs = cache[ck]
    if not sugs:
        return
    basis = "담긴 곡과 장르가 비슷한" if keys else ("내 취향에 맞는" if (sess.state.seed_profile or user_id != "__new_user__") else "오래 사랑받는")
    st.markdown(f'<div class="sec">이 목록에 어울리는 곡 · {basis} 곡{f", {mood_} 분위기" if mood_ else ""}</div>',
                unsafe_allow_html=True)
    for i, t in enumerate(sugs):
        info = {"key": t.track_key, "title": t.title, "artist": t.artist_name, "dur": int(t.duration_sec)}
        c1, c2 = st.columns([10, 1], vertical_alignment="center")
        c1.markdown(f'<div class="pl-row"><span class="n">＋</span><div class="mini" style="background:{cover(t.artist_name)}">'
                    f'{initial(t.artist_name)}</div><div><div>{E(t.title)}</div><div class="tr-a">{E(t.artist_name)}</div></div>'
                    f'<span class="d">{fmt_dur(t.duration_sec)}</span></div>', unsafe_allow_html=True)
        c2.button("담기", key=f"pl-sug-{i}", type="tertiary", on_click=toggle_in_playlist, args=(name, info), help="이 재생목록에 담기")


def playlists_screen() -> None:
    name = st.session_state.get("pl_open")
    if name in st.session_state.playlists:
        playlist_detail(name)
        return
    st.markdown("#### 재생목록")
    st.caption("분위기별 재생목록이 기본으로 있어요. 곡 카드에서 담거나, 직접 새 목록을 만들 수 있어요. (이번 접속 동안만 저장돼요)")
    n_saved = len(st.session_state.saved)
    if n_saved:
        st.button(f"♥ 저장한 곡 {n_saved}개를 분위기별로 나눠 담기", key="pl-sort", on_click=sort_saved, width="stretch")
    pls = list(st.session_state.playlists.items())
    for row in range(0, len(pls), 3):
        cols = st.columns(3)
        for col, (pname, p) in zip(cols, pls[row:row + 3]):
            with col:
                st.markdown(f'<div class="pl-card">{pl_cover(p, pname)}<div class="pl-name">{E(pname)}</div>'
                            f'<div class="pl-sub">{E(pl_sub(p))}</div></div>', unsafe_allow_html=True)
                st.button("열기", key=f"pl-open-{row}-{pname}", on_click=open_pl, args=(pname,), width="stretch")
    st.markdown('<div class="sec">새 재생목록 만들기</div>', unsafe_allow_html=True)
    with st.form("form-newpl", clear_on_submit=False):
        c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="center")
        c1.text_input("이름", key="newpl", placeholder="예: 비 오는 출근길", label_visibility="collapsed")
        c2.selectbox("분위기", [NO_MOOD, *PLAYLIST_MOODS], key="newpl_mood", label_visibility="collapsed")
        c3.form_submit_button("만들기", type="primary", width="stretch", on_click=make_playlist, args=("newpl", "newpl_mood"))


def taste_screen() -> None:
    st.markdown("#### 내 취향")
    saved_list()
    card = concierge.taste.card(user_id) if user_id != "__new_user__" else None
    if card is None and st.session_state.get("seed_names"):
        st.markdown('<div class="sec">처음에 고른 아티스트</div>' + "".join(f'<span class="tag lg">{E(n)}</span>'
                    for n in st.session_state.seed_names), unsafe_allow_html=True)
    else:
        st.markdown(taste_html(card), unsafe_allow_html=True)
    st.markdown('<div class="sec">기억해 둔 선호</div>', unsafe_allow_html=True)
    lines = MemoryAgent.describe(concierge.memory.load(sess.memory_id))
    st.markdown("".join(f'<span class="mem">📌 {E(m)}</span>' for m in lines) if lines
                else '<div class="tr-a">아직 없어요. "앞으로 메탈은 빼줘"처럼 말하거나 곡 카드의 "아티스트 빼기"를 눌러 보세요.</div>',
                unsafe_allow_html=True)
    if lines:
        st.button("기억 모두 지우기", key="mem-forget", on_click=forget_memory)


def forget_memory() -> None:
    concierge.memory.forget(sess.memory_id)
    sess.state.saved_settings, sess.state.cache = {}, {}


def keep(name: str) -> None:
    value = st.session_state.get(f"w-{name}")
    if value is not None:
        st.session_state.cfg[name] = value


def restart() -> None:
    st.session_state.key = None


def settings_screen() -> None:
    st.markdown("#### 설정")
    for name, value in (("mode", mode), ("label", label), ("use_llm", use_llm), ("overall", cfg["overall"])):
        st.session_state.setdefault(f"w-{name}", value)
    if st.session_state["w-label"] not in labels:
        st.session_state["w-label"] = label
    st.markdown('<div class="sec">들어볼 사람</div>', unsafe_allow_html=True)
    st.segmented_control("데이터", modes, key="w-mode", on_change=keep, args=("mode",),
                         label_visibility="collapsed", format_func=MODE_KO.get)
    st.selectbox("사용자", labels, key="w-label", on_change=keep, args=("label",), label_visibility="collapsed")
    st.caption(persona_sub)
    st.toggle("Claude 연결 사용", key="w-use_llm", on_change=keep, args=("use_llm",),
              help="켜면 요청 해석과 설명 다듬기에 Claude 를 씁니다. 자격증명이 없거나 실패하면 규칙 기반으로 돌아가고 화면에 표시됩니다.")
    st.button("대화 새로 시작", key="restart", on_click=restart)

    st.markdown('<div class="sec">피드백</div>', unsafe_allow_html=True)
    overall = st.text_area("전체 의견", key="w-overall", on_change=keep, args=("overall",), height=110,
                           label_visibility="collapsed", placeholder="좋았던 점, 헷갈린 점, 바꿨으면 하는 점…")
    body = "\n".join(["## HAMO 화면 피드백", "", f"- 데이터: {MODE_KO[mode]} · 사용자: {label}", "", overall.strip()])
    st.link_button("GitHub 이슈로 보내기", f"{FEEDBACK_REPO}/issues/new?title={quote('[피드백] HAMO 화면')}&body={quote(body[:5500])}",
                   disabled=not overall.strip())


{"home": home_screen, "result": result_screen, "taste": taste_screen, "playlists": playlists_screen,
 "settings": settings_screen}[screen]()

st.markdown('<div class="foot">데이터: ListenBrainz 청취 기록 2023–2025 (CC0) · MusicBrainz 태그·장르 '
            '(CC BY-NC-SA 3.0, 장르로 추정한 무드 포함) · 비상업 연구용 PoC</div>', unsafe_allow_html=True)
