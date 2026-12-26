"""4.5차: 기억 저장 동시성·안정성 (합성, tmp_path). 원자적 파일 교체만으로 갱신 손실까지 막는다고 가정하지 않고 직접 확인한다."""

import json
import os
import threading

import pytest

from hamo.agent.concierge import ConciergeAgent
from hamo.agent.memory import MemoryAgent, MemoryStoreError, MemoryUpdate
from hamo.agent.settings import load_agent_settings
from hamo.recommend.data import FixtureDataSource

S = load_agent_settings()


def _mem(tmp_path):
    return MemoryAgent(S, tmp_path)


def _parallel(fn, n):
    errs = []
    start = threading.Barrier(n)

    def run(i):
        try:
            start.wait()
            fn(i)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return errs


def test_same_user_concurrent_updates_are_not_lost(tmp_path):
    """같은 사용자에게 20개 변경을 동시에: 읽기-수정-쓰기 사이에 끼어들어도 하나도 잃지 않는다."""
    m = _mem(tmp_path)
    n = 20
    errs = _parallel(lambda i: m.apply("u1", MemoryUpdate(added={"exclude_artist_names": [f"Artist {i:02d}"]})), n)
    assert not errs
    got = m.load("u1").get("exclude_artist_names", [])
    assert sorted(got) == [f"Artist {i:02d}" for i in range(n)]


def test_different_users_concurrent_updates_are_isolated(tmp_path):
    m = _mem(tmp_path)
    errs = _parallel(lambda i: m.apply(f"user{i}", MemoryUpdate(added={"exclude_artist_names": [f"A{i}"]})), 12)
    assert not errs
    for i in range(12):
        assert m.load(f"user{i}")["exclude_artist_names"] == [f"A{i}"]


def test_two_sessions_same_user_both_changes_kept(tmp_path):
    """두 탭(세션)이 같은 사용자 기억을 번갈아 바꿔도 서로의 변경을 덮어쓰지 않는다."""
    c = ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "t.jsonl", root=tmp_path)
    s1, s2 = c.start("u_rich"), c.start("u_rich")          # 둘 다 빈 기억으로 시작
    c.handle("앞으로 jazz는 빼줘", s1)
    c.handle("앞으로 rock은 빼줘", s2)                     # s2 는 s1 의 변경을 모르는 상태에서 저장
    tags = set(c.memory.load("u_rich").get("exclude_tags", []))
    assert "jazz" in tags and "rock" in tags


def test_failed_write_keeps_previous_memory(tmp_path, monkeypatch):
    m = _mem(tmp_path)
    m.apply("u1", MemoryUpdate(added={"exclude_artist_names": ["Keep Me"]}))
    import hamo.agent.memory as mod
    monkeypatch.setattr(mod.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(MemoryStoreError):
        m.apply("u1", MemoryUpdate(added={"exclude_artist_names": ["New One"]}))
    monkeypatch.undo()
    assert m.load("u1")["exclude_artist_names"] == ["Keep Me"]
    assert not [p for p in os.listdir(m.dir) if p.endswith(".tmp")]           # 임시 파일이 남지 않음


def test_duplicate_submission_is_idempotent(tmp_path):
    c = ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "t.jsonl", root=tmp_path)
    s = c.start("u_rich")
    for _ in range(3):
        c.handle("나는 jazz를 좋아해", s)
    mem = c.memory.load("u_rich")
    assert len(mem.get("like_genres", [])) == 1
    raw = json.loads((c.memory.dir / os.listdir(c.memory.dir)[0]).read_text(encoding="utf-8"))
    assert raw == {**mem, "updated_at": raw["updated_at"]}


def test_delete_in_one_tab_keeps_other_tabs_new_item(tmp_path):
    """탭 1 이 새로 저장한 항목을, 오래된 사본을 가진 탭 2 의 '항목 삭제'가 지우지 않는다 (수정 전 재현된 갱신 손실)."""
    c = ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "t.jsonl", root=tmp_path)
    s1 = c.start("u_rich")
    c.handle("앞으로 jazz는 빼줘", s1)
    s2 = c.start("u_rich")                                   # s2 사본: jazz 만
    c.handle("앞으로 rock은 빼줘", s1)                       # 파일: jazz + rock
    c.handle("jazz 제외는 잊어줘", s2)                       # s2 가 jazz 를 지움
    tags = set(c.memory.load("u_rich").get("exclude_tags", []))
    assert "rock" in tags and "jazz" not in tags


def test_same_user_sessions_concurrent_remember(tmp_path):
    """같은 사용자 세션 6개가 동시에 서로 다른 장기 기억을 저장해도 모두 남는다 (Streamlit 탭 = 같은 프로세스 스레드)."""
    c = ConciergeAgent(FixtureDataSource(), S, None, tmp_path / "t.jsonl", root=tmp_path)
    names = ["Rain Static", "Velvet Hours", "Brass Window"]
    sess = [c.start("u_rich") for _ in range(6)]
    texts = ["앞으로 jazz는 빼줘", "앞으로 rock은 빼줘", "앞으로 metal은 빼줘"] + [f"나는 {n} 좋아해" for n in names]
    errs = _parallel(lambda i: c.handle(texts[i], sess[i]), 6)
    assert not errs
    mem = c.memory.load("u_rich")
    assert {"jazz", "rock", "metal"} <= set(mem.get("exclude_tags", []))
    assert set(mem.get("like_artist_names", [])) == set(names)
