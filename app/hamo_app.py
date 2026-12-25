"""하모 — 음악 비서 UI (Streamlit).

    uv sync --extra ui
    uv run streamlit run app/hamo_app.py

화면 구성
  왼쪽: 누구로 들어볼지(페르소나), 내 취향 카드, 기억해 둔 것, 에이전트 구성(이번 턴에 일한 에이전트 강조), 설정
  가운데: 비서 대화. 플레이리스트는 카드로, 근거·제약 검사·대체 경로는 펼쳐 보기, 아래에 다음 행동 제안 버튼.
백엔드는 hamo.agent.concierge.ConciergeAgent 하나만 부른다 (UI 는 계산을 하지 않는다).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hamo.agent.concierge import AssistantSession, AssistantTurn, ConciergeAgent  # noqa: E402
from hamo.agent.llm import make_default_llm  # noqa: E402
from hamo.agent.memory import MemoryAgent  # noqa: E402
from hamo.agent.settings import load_agent_settings  # noqa: E402
from hamo.recommend.data import FixtureDataSource, ParquetDataSource  # noqa: E402

st.set_page_config(page_title="하모 · 음악 비서", page_icon="🎧", layout="wide")

CSS = """
<style>
:root { --hamo-accent:#5b5bd6; --hamo-soft:#f1f0fb; --hamo-ink:#1f2330; --hamo-mute:#6b7080; --hamo-line:#e6e6ef; }
.block-container { padding-top: 1.4rem; max-width: 980px; }
.hamo-hero { display:flex; gap:14px; align-items:center; padding:14px 18px; border:1px solid var(--hamo-line);
  border-radius:16px; background:linear-gradient(120deg,#f7f6ff 0%,#fff 70%); margin-bottom:10px; }
.hamo-avatar { width:46px; height:46px; border-radius:50%; background:var(--hamo-accent); color:#fff; display:flex;
  align-items:center; justify-content:center; font-weight:700; font-size:20px; flex:none; }
.hamo-hero h1 { font-size:1.15rem; margin:0; color:var(--hamo-ink); }
.hamo-hero p { margin:2px 0 0; color:var(--hamo-mute); font-size:.88rem; }
.hamo-card { border:1px solid var(--hamo-line); border-radius:14px; padding:12px 14px; background:#fff; margin:6px 0 4px; }
.hamo-card-head { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; }
.hamo-card-head b { font-size:1rem; color:var(--hamo-ink); }
.hamo-status { font-size:.75rem; padding:2px 8px; border-radius:999px; background:var(--hamo-soft); color:var(--hamo-accent); }
.hamo-status.warn { background:#fff4e5; color:#a15c00; }
.hamo-track { display:grid; grid-template-columns:28px 1fr auto; gap:8px; padding:7px 2px; border-top:1px solid #f2f2f6; align-items:center; }
.hamo-track:first-of-type { border-top:none; }
.hamo-num { color:var(--hamo-mute); font-size:.85rem; text-align:right; }
.hamo-title { font-weight:600; color:var(--hamo-ink); font-size:.93rem; }
.hamo-artist { color:var(--hamo-mute); font-size:.83rem; }
.hamo-dur { color:var(--hamo-mute); font-size:.82rem; font-variant-numeric:tabular-nums; }
.hamo-badge { display:inline-block; font-size:.7rem; padding:1px 7px; margin:2px 4px 0 0; border-radius:999px;
  border:1px solid var(--hamo-line); color:#3d4150; background:#fafafe; }
.hamo-badge.keep { border-color:#cfd3ff; background:#eef0ff; color:#3b3fb0; }
.hamo-badge.taste { border-color:#cdebd9; background:#effaf3; color:#1f6b43; }
.hamo-badge.new { border-color:#ffd9b8; background:#fff5ec; color:#a04a00; }
.hamo-badge.thin { border-color:#e6e6ef; background:#f6f6f8; color:#6b7080; }
.hamo-chip-row { margin-top:4px; }
.hamo-side h4 { margin:.6rem 0 .3rem; font-size:.9rem; }
.hamo-tag { display:inline-block; font-size:.75rem; padding:2px 8px; margin:2px 4px 2px 0; border-radius:999px; background:var(--hamo-soft); color:var(--hamo-accent); }
.hamo-agent { font-size:.78rem; padding:3px 8px; border-radius:8px; margin:2px 0; color:var(--hamo-mute); border:1px dashed var(--hamo-line); }
.hamo-agent.on { color:#fff; background:var(--hamo-accent); border:1px solid var(--hamo-accent); }
.hamo-mood { font-size:.78rem; color:var(--hamo-mute); margin-top:2px; }
.hamo-bar { height:6px; background:#eee; border-radius:4px; overflow:hidden; margin:2px 0 6px; }
.hamo-bar > span { display:block; height:100%; background:var(--hamo-accent); }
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


# ---------------------------------------------------------------- 백엔드 준비 (캐시)
@st.cache_resource(show_spinner="데이터를 불러오는 중…")
def get_data(mode: str):
    s = load_agent_settings()
    if mode == "fixture":
        return FixtureDataSource(), s
    ds = ParquetDataSource(ROOT, s["data"])
    _ = (ds.catalog(), ds.artist_prior(), ds.tag_space())
    return ds, s


@st.cache_resource
def get_concierge(mode: str, use_llm: bool) -> ConciergeAgent:
    ds, s = get_data(mode)
    llm = make_default_llm(s["llm"], s["timeout_sec"]) if use_llm else None
    return ConciergeAgent(ds, s, llm, ROOT / "runs" / "agent_trace.jsonl", root=ROOT)


@st.cache_data(show_spinner=False)
def demo_personas(mode: str) -> list[tuple[str, str]]:
    """(라벨, user_id). 원래 ID 대신 짧은 해시만 보여 준다."""
    if mode == "fixture":
        return [("기록 많은 사용자 (합성)", "u_rich"), ("기록 적은 사용자 (합성)", "u_sparse"), ("새 사용자 (합성)", "u_notag")]
    d = ROOT / "data" / "processed" / "listenbrainz"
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
            out.append((f"{label} · #{r.h}", r.user_id))
    out.append(("처음 온 사용자 (기록 없음)", "__new_user__"))
    return out


# ---------------------------------------------------------------- 사이드바
with st.sidebar:
    st.markdown("### 하모 설정")
    mode = st.radio("데이터", ["real", "fixture"], format_func=lambda m: "실데이터 (ListenBrainz)" if m == "real" else "합성 데이터",
                    horizontal=True)
    use_llm = st.toggle("Claude 연결 사용", value=False,
                        help="켜면 요청 해석과 설명 다듬기에 Claude 를 씁니다. 자격증명이 없거나 실패하면 규칙 기반으로 돌아가고 화면에 표시됩니다.")
    try:
        personas = demo_personas(mode)
    except Exception as e:  # noqa: BLE001
        st.error(f"실데이터를 찾지 못했어요: {e}. 합성 데이터로 바꿔 주세요.")
        st.stop()
    label = st.selectbox("누구로 들어볼까요?", [p[0] for p in personas])
    user_id = dict(personas)[label]

concierge = get_concierge(mode, use_llm)
key = f"{mode}|{user_id}|{use_llm}"
if st.session_state.get("key") != key:
    sess = concierge.start(user_id)
    st.session_state.key = key
    st.session_state.sess = sess
    st.session_state.turns = [("assistant", concierge.welcome(sess))]
    st.session_state.pending = None
sess: AssistantSession = st.session_state.sess


CTX_KO = {"rainy": "비 오는 날", "commute": "출퇴근길", "focus": "집중", "running": "운동", "sleep": "잠들기 전", "party": "파티"}


def ctx_label(ctx: str | None) -> str:
    if not ctx:
        return "요청"
    parts = ctx.split()
    return " ".join(CTX_KO.get(w, w) for w in parts) if all(w in CTX_KO for w in parts) else ctx


def fmt_dur(sec: int) -> str:
    return f"{sec // 60}:{sec % 60:02d}"


def render_taste(card, compact: bool = False):
    if card is None:
        return
    if card.top_tags:
        st.markdown("".join(f'<span class="hamo-tag">{t}</span>' for t, _ in card.top_tags[:6]), unsafe_allow_html=True)
    if card.top_artists and not compact:
        st.caption("많이 들은 아티스트: " + ", ".join(a["name"] for a in card.top_artists[:5]))
    names = {"valence": "밝기", "energy": "에너지", "acousticness": "어쿠스틱"}
    for d, n in names.items():
        v = card.mood.get(d)
        if v is not None:
            st.markdown(f'<div class="hamo-mood">{n} {v:.2f} (전체 중앙값 {card.catalog_mood_median.get(d) or 0:.2f})</div>'
                        f'<div class="hamo-bar"><span style="width:{v * 100:.0f}%"></span></div>', unsafe_allow_html=True)
    if card.personal_status == "ok":
        st.caption(f"취향 반영 비중 {round(card.w * 100)}% · 기록 {card.n_valid_artist_days:,} artist-day")
    else:
        st.caption("취향 정보 없음 → 많은 사람이 오래 듣는 곡 위주")


last_agents = next((t.agents for r, t in reversed(st.session_state.turns) if r == "assistant"), [])
with st.sidebar:
    st.markdown('<div class="hamo-side">', unsafe_allow_html=True)
    st.markdown("#### 내 취향")
    render_taste(concierge.taste.card(user_id) if user_id != "__new_user__" else None)
    if user_id == "__new_user__":
        st.caption("기록이 없어요. 많은 사람이 오래 듣는 곡 위주로 추천합니다.")
    st.markdown("#### 기억해 둔 것")
    mem_lines = MemoryAgent.describe(concierge.memory.load(user_id))
    st.markdown("\n".join(f"- {m}" for m in mem_lines) if mem_lines else "_아직 없어요. '앞으로 메탈은 빼줘'처럼 말해 보세요._")
    st.markdown("#### 이번 응답에 일한 에이전트")
    for k, name, desc in AGENT_LABELS:
        on = "on" if k in last_agents else ""
        st.markdown(f'<div class="hamo-agent {on}"><b>{name}</b> · {desc}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    if st.button("대화 새로 시작", use_container_width=True):
        st.session_state.key = None
        st.rerun()


# ---------------------------------------------------------------- 본문
st.markdown(
    '<div class="hamo-hero"><div class="hamo-avatar">하</div><div><h1>하모 · 오래 두고 들을 음악을 찾아 주는 비서</h1>'
    '<p>상황과 기분을 말하면 플레이리스트를 만들고, 왜 골랐는지 근거를 보여 드려요. 많은 사람이 처음 들은 뒤에도 계속 들은 곡과 내 취향을 함께 봅니다.</p></div></div>',
    unsafe_allow_html=True)


def badges(t) -> str:
    b = []
    if t.prior_status == "observed" and t.S_norm >= 0.7:
        b.append('<span class="hamo-badge keep">오래 듣는 곡</span>')
    if t.prior_status != "observed" or (t.prior_n is not None and t.prior_n < 20):
        b.append('<span class="hamo-badge thin">근거 적음</span>')
    if t.tag_overlap:
        b.append(f'<span class="hamo-badge taste">취향: {", ".join(t.tag_overlap[:2])}</span>')
    if t.is_new_track:
        b.append('<span class="hamo-badge new">처음 듣는 곡</span>')
    return "".join(b)


def render_playlist(turn: AssistantTurn, idx: int):
    r = turn.response
    p, spec = r.playlist, r.spec
    ctx = ctx_label(spec.context)
    warn = "warn" if r.status in ("unmet", "fallback") else ""
    label = {"ok": "조건 충족", "fallback": "대체 경로 포함", "unmet": "일부 미충족"}.get(r.status, r.status)
    rows = "".join(
        f'<div class="hamo-track"><div class="hamo-num">{i}</div><div><div class="hamo-title">{t.title}</div>'
        f'<div class="hamo-artist">{t.artist_name}</div><div>{badges(t)}</div></div>'
        f'<div class="hamo-dur">{fmt_dur(t.duration_sec)}</div></div>'
        for i, t in enumerate(r.tracks, 1))
    nov = "판정 불가" if p.novelty_actual is None else f"{round(p.novelty_actual * 100)}%"
    st.markdown(
        f'<div class="hamo-card"><div class="hamo-card-head"><b>{ctx} · {round(p.duration_actual_sec / 60)}분 · {len(r.tracks)}곡</b>'
        f'<span class="hamo-status {warn}">{label}</span></div>{rows}'
        f'<div class="hamo-artist" style="margin-top:6px">목표 {round(p.duration_target_sec / 60)}분 · 처음 듣는 곡 비율 {nov} (목표 {round(p.novelty_target * 100)}%)</div></div>',
        unsafe_allow_html=True)
    with st.expander("왜 이 곡들인가요? · 근거와 검사"):
        if r.explanation:
            st.write(r.explanation.text)
            st.caption(f"설명 출처: {'Claude 다듬기' if r.explanation.source == 'llm' else '근거 템플릿'}")
        st.markdown("**제약 검사**")
        st.dataframe(pd.DataFrame([{"검사": c.name, "목표": c.target, "실제": c.actual, "통과": "예" if c.passed else "아니오"}
                                   for c in p.constraints]), hide_index=True, use_container_width=True)
        if r.fallbacks:
            st.markdown("**대체 경로(폴백)** — 성공으로 숨기지 않고 표시합니다")
            st.markdown("\n".join(f"- `{f}`" for f in r.fallbacks))
        rs = r.rank_summary
        if rs:
            st.caption(f"점수 = 취향 {round(rs.get('w_user', 0) * 100)}% + 오래 듣는 정도 {100 - round(rs.get('w_user', 0) * 100)}% "
                       f"(정규화 {rs.get('normalization')}, 취향 상태 {rs.get('personal_status')}). 점수는 확률이 아니라 후보끼리의 상대 비교예요.")
        if r.rejected_counts:
            st.caption("후보에서 뺀 곡 수: " + ", ".join(f"{k} {v:,}" for k, v in r.rejected_counts.items()))
        st.caption(f"trace: {r.request_id}")


def render_turn(role: str, turn, idx: int):
    if role == "user":
        with st.chat_message("user"):
            st.write(turn)
        return
    with st.chat_message("assistant", avatar="🎧"):
        st.write(turn.text)
        if turn.kind == "playlist" and turn.response and turn.response.tracks:
            render_playlist(turn, idx)
        elif turn.kind == "taste" and turn.taste:
            render_taste(turn.taste, compact=True)
        elif turn.kind == "memory" and turn.memory:
            st.markdown("\n".join(f"- {m}" for m in turn.memory))
        elif turn.kind == "history":
            for h in turn.history:
                names = ", ".join(f"{t['title']}" for t in h.get("tracks", [])[:4])
                st.markdown(f"- **{ctx_label(h['spec'].get('context'))}** · {round(h['result']['duration_actual_sec'] / 60)}분 · {names}…")
        if turn.response is not None and turn.response.parse_source == "rule_fallback" and turn.kind != "playlist":
            st.caption("Claude 없이 규칙으로 해석했어요.")


for i, (role, turn) in enumerate(st.session_state.turns):
    render_turn(role, turn, i)

# 마지막 비서 응답의 제안 칩
last = next((t for r, t in reversed(st.session_state.turns) if r == "assistant"), None)
if last is not None and last.suggestions:
    cols = st.columns(len(last.suggestions))
    for c, s in zip(cols, last.suggestions):
        if c.button(s, key=f"chip-{len(st.session_state.turns)}-{s}", use_container_width=True):
            st.session_state.pending = s
            st.rerun()

text = st.chat_input("예: 비 오는 퇴근길 30분, 잔잔하게 / 좀 더 신나게 / 내 취향 알려줘 / 앞으로 메탈은 빼줘")
if st.session_state.get("pending"):
    text, st.session_state.pending = st.session_state.pending, None
if text:
    st.session_state.turns.append(("user", text))
    with st.spinner("하모가 고르는 중…"):
        turn = concierge.handle(text, sess)
    st.session_state.turns.append(("assistant", turn))
    st.rerun()
