"""기준 시점(as-of) 모음과 미래 정보 위험 검사 (3차 감사 E2).

여러 산출물이 각자 다른 시점을 가진다: 청취 데이터 마지막 날, prior as_of·version, 태그 덤프 날짜,
취향 프로필 as_of, 평가 cutoff·라벨 창. 이 모듈은 manifest·config·데이터 프레임에서 그 날짜들을 모아
평가 기준 시점(eval cutoff)보다 뒤의 정보가 평가 입력에 들어갔는지 찾는다.

날짜 의미 (decision_log L02, half-open):
- eval cutoff / as_of 는 **배타적 상한**: as_of=2025-01-01 은 2024-12-31 까지의 정보.
  그래서 profile·prior as_of == cutoff 는 정상, > cutoff 는 위험. as_of 가 '포함되는 마지막 날'로 기록된
  산출물이면 == 도 위험이므로 info 로 확인을 요청한다.
- 태그 덤프 날짜는 덤프 생성일이다. 그 날짜까지 누적된 태그이므로 cutoff 이후 덤프면 cutoff 이후에
  붙은 태그가 섞인다. **과거 시점 태그(덤프)가 없어 이 불일치는 해결하지 못하고 탐지·경고만 한다.**

check(..., mode="research") 는 구조화된 경고 목록을 돌려주고, mode="strict" 는 warning 이상이 있으면
FutureInformationError 를 낸다.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

SEVERITY_ORDER = {"info": 0, "warning": 1, "error": 2}
TAG_DUMP_RE = re.compile(r"(\d{8})-\d{6}")
HISTORICAL_TAGS_NOTE = ("과거 시점 MusicBrainz 태그 덤프(평가 기준 시점 무렵)가 없어 태그 시점 불일치는 "
                        "해결하지 못하고 탐지·경고만 한다 (DATA_REQUEST R10).")


class FutureInformationError(RuntimeError):
    def __init__(self, findings: list["Finding"]):
        self.findings = findings
        super().__init__("; ".join(f"[{f.code}] {f.message}" for f in findings))


@dataclass
class RefDate:
    name: str               # 예: listening_max_day, prior_as_of, tag_dump, profile_as_of, eval_cutoff
    value: date | None
    source: str             # 어디서 읽었는지 (파일·필드)
    inferred: bool = False  # 직접 기록이 아니라 규칙으로 추론했으면 True
    note: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["value"] = self.value.isoformat() if self.value else None
        return d


@dataclass
class Finding:
    code: str
    severity: str           # info | warning | error
    message: str
    evidence: dict = field(default_factory=dict)
    resolved: bool = False  # 탐지만 하고 해결하지 못했으면 False

    def to_dict(self) -> dict:
        return asdict(self)


def _d(x) -> date | None:
    if x is None:
        return None
    if isinstance(x, date):
        return x if type(x) is date else x.date() if hasattr(x, "date") else x
    s = str(x)
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", s)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    return date.fromisoformat(s[:10])


def tag_dump_date(text: str | None) -> date | None:
    """'20261223-001001' 또는 'mbtags_20261223-001001_df5' 같은 문자열에서 덤프 날짜."""
    if not text:
        return None
    m = TAG_DUMP_RE.search(str(text))
    return _d(m[1]) if m else None


@dataclass
class Timeline:
    context: str                         # 예: kit_eval, demo_service
    eval_cutoff: date | None = None
    refs: list[RefDate] = field(default_factory=list)
    prior_version: str | None = None
    label_spec: dict | None = None       # LabelSpec 필드(early_end, predict_start, predict_end ...)
    observation_windows: tuple[int, ...] = ()

    def add(self, ref: RefDate) -> None:
        self.refs.append(ref)

    def get(self, name: str) -> list[RefDate]:
        return [r for r in self.refs if r.name == name]

    def to_dict(self) -> dict:
        return {"context": self.context, "eval_cutoff": self.eval_cutoff.isoformat() if self.eval_cutoff else None,
                "prior_version": self.prior_version, "label_spec": self.label_spec,
                "observation_windows": list(self.observation_windows),
                "refs": [r.to_dict() for r in self.refs]}


# ---------------------------------------------------------------- 수집

def from_config(cfg: dict, dataset: str, context: str = "config") -> Timeline:
    tl = Timeline(context=context)
    cut = cfg["split"]["cutoff"][dataset]
    tl.eval_cutoff = _d(cut)
    tl.add(RefDate("eval_cutoff", tl.eval_cutoff, f"configs/default.yaml split.cutoff.{dataset}"))
    td = cfg.get("catalog", {}).get("tag_dump")
    tl.add(RefDate("tag_dump", tag_dump_date(td), "configs/default.yaml catalog.tag_dump", extra={"raw": td}))
    lab = cfg["label"]
    tl.label_spec = {"pre_days": lab["pre_observation_days"], "early_end": lab["early_window_days"][1],
                     "predict_start": lab["predict_window_days"][0], "predict_end": lab["predict_window_days"][1]}
    return tl


def from_kit_manifest(manifest: dict, source: str = "kit manifest.json", cfg: dict | None = None) -> Timeline:
    """W4 키트 manifest: as_of(평가 기준 시점), prior_version, profile_version, tag_vocab_version."""
    tl = Timeline(context="kit_eval")
    tl.eval_cutoff = _d(manifest.get("as_of"))
    tl.add(RefDate("eval_cutoff", tl.eval_cutoff, f"{source}:as_of"))
    tl.prior_version = manifest.get("prior_version")
    if tl.prior_version and tl.prior_version.startswith("eval_train_users"):
        # run_w2.py: eval_train_users 판의 as_of = split cutoff (train 사용자 & label_end < cutoff)
        tl.add(RefDate("prior_as_of", tl.eval_cutoff, f"{source}:prior_version={tl.prior_version}", inferred=True,
                       note="run_w2.py 규칙: eval_train_users_* 의 as_of 는 split cutoff"))
    tl.add(RefDate("profile_as_of", tl.eval_cutoff, f"{source}:profile_version={manifest.get('profile_version')}",
                   inferred=True, note="키트 README: 기준 시점 이전 기록으로 프로필 생성 (직접 as_of 열 없음)"))
    tv = manifest.get("tag_vocab_version")
    tl.add(RefDate("tag_dump", tag_dump_date(tv), f"{source}:tag_vocab_version", extra={"raw": tv}))
    if cfg is not None:
        lab = cfg["label"]
        tl.label_spec = {"pre_days": lab["pre_observation_days"], "early_end": lab["early_window_days"][1],
                         "predict_start": lab["predict_window_days"][0], "predict_end": lab["predict_window_days"][1]}
    return tl


def from_demo_bundle(demo_dir: Path, eval_cutoff: date | str | None = None) -> Timeline:
    """데모 묶음(demo/data): artist_prior(as_of, version), profiles(as_of), catalog(version → 태그 덤프),
    user_stats(last_day → 청취 데이터 마지막 날). eval_cutoff 는 '이 묶음을 평가에 쓴다면' 비교할 기준."""
    import pandas as pd

    demo_dir = Path(demo_dir)
    tl = Timeline(context="demo_service", eval_cutoff=_d(eval_cutoff) if eval_cutoff else None)
    if tl.eval_cutoff:
        tl.add(RefDate("eval_cutoff", tl.eval_cutoff, "인자 (비교 기준, 데모 자체는 평가용 아님)"))
    lb = demo_dir / "listenbrainz"
    pr = lb / "artist_prior.parquet"
    if pr.exists():
        p = pd.read_parquet(pr, columns=["as_of", "version"])
        vers = sorted(p["version"].unique())
        tl.prior_version = vers[0] if len(vers) == 1 else ",".join(vers)
        for a in sorted(pd.to_datetime(p["as_of"]).unique()):
            tl.add(RefDate("prior_as_of", _d(pd.Timestamp(a)), f"{pr.as_posix()}:as_of", extra={"version": tl.prior_version}))
    pf = lb / "profiles.parquet"
    if pf.exists():
        p = pd.read_parquet(pf, columns=["as_of", "profile_version", "tag_vocab_version"])
        for a in sorted(p["as_of"].astype(str).unique()):
            tl.add(RefDate("profile_as_of", _d(a), f"{pf.as_posix()}:as_of",
                           extra={"profile_version": sorted(p["profile_version"].unique())}))
        for tv in sorted(p["tag_vocab_version"].unique()):
            tl.add(RefDate("tag_dump", tag_dump_date(tv), f"{pf.as_posix()}:tag_vocab_version", extra={"raw": tv}))
    cat = lb / "catalog.parquet"
    if cat.exists():
        for v in sorted(pd.read_parquet(cat, columns=["version"])["version"].unique()):
            tl.add(RefDate("tag_dump", tag_dump_date(v), f"{cat.as_posix()}:version", extra={"raw": v}))
    us = lb / "user_stats.parquet"
    if us.exists():
        u = pd.read_parquet(us, columns=["last_day"])
        tl.add(RefDate("listening_max_day", _d(max(map(str, u["last_day"]))), f"{us.as_posix()}:max(last_day)",
                       note="데모 페르소나 기록의 마지막 날 (원본 LB 전체 기간은 manifest built_from 참고)"))
    man = demo_dir / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        tl.add(RefDate("bundle_manifest", None, man.as_posix(), extra={"built_from": m.get("built_from"),
                                                                       "profile_version": m.get("profile_version")}))
    return tl


# ---------------------------------------------------------------- 검사

def check_label_windows(label_spec: dict | None, observation_windows=()) -> list[Finding]:
    """초기 관찰 창과 예측창이 겹치지 않는지 (초기 0~w-1일 < predict_start)."""
    out: list[Finding] = []
    if not label_spec:
        return out
    ps, pe = label_spec["predict_start"], label_spec["predict_end"]
    windows = {"config_early_window": label_spec["early_end"] + 1}
    windows.update({f"variant_{w}d": w for w in observation_windows})
    for name, w in windows.items():
        last = w - 1
        if last >= ps:
            out.append(Finding("LABEL_WINDOW_OVERLAP", "error",
                               f"{name}: 초기 관찰 마지막 날 t0+{last} 가 예측창 시작 t0+{ps} 이상 (피처가 라벨 기간을 봄)",
                               {"observation_last_offset": last, "predict_window": [ps, pe]}))
    if ps > pe:
        out.append(Finding("LABEL_WINDOW_INVALID", "error", f"예측창 시작 {ps} > 끝 {pe}", {}))
    return out


def detect_risks(tl: Timeline) -> list[Finding]:
    out: list[Finding] = []
    cut = tl.eval_cutoff
    for r in tl.get("tag_dump"):
        if cut and r.value and r.value >= cut:
            out.append(Finding("TAG_DUMP_AFTER_EVAL_ASOF", "warning",
                               f"태그 덤프 {r.value} 가 평가 기준 시점 {cut} 이후 → 기준 시점 이후 붙은 태그가 "
                               f"P·후보·무드에 섞였을 수 있음. {HISTORICAL_TAGS_NOTE}",
                               {"tag_dump": r.value.isoformat(), "eval_cutoff": cut.isoformat(), "source": r.source,
                                "lag_days": (r.value - cut).days}, resolved=False))
        elif r.value is None:
            out.append(Finding("TAG_DUMP_DATE_UNKNOWN", "info", "태그 덤프 날짜를 읽지 못함", {"source": r.source}))
    v = tl.prior_version or ""
    if "full_all_labeled" in v:
        sev = "warning" if cut else "info"
        out.append(Finding("PRIOR_FULL_PERIOD", sev,
                           f"prior version={v}: 전체 기간·모든 사용자 라벨로 만든 시연용 prior. 평가 입력이면 누수 "
                           f"(eval_train_users_* 를 써야 함)", {"prior_version": v}))
    for name, code in (("prior_as_of", "PRIOR_ASOF_AFTER_EVAL"), ("profile_as_of", "PROFILE_ASOF_AFTER_EVAL"),
                       ("listening_max_day", "LISTENING_AFTER_EVAL")):
        for r in tl.get(name):
            if not (cut and r.value):
                continue
            ev = {name: r.value.isoformat(), "eval_cutoff": cut.isoformat(), "source": r.source, "inferred": r.inferred}
            if r.value > cut:
                out.append(Finding(code, "warning", f"{name} {r.value} > 평가 기준 시점 {cut}", ev))
            elif r.value == cut and name != "listening_max_day":
                out.append(Finding(code + "_EQUAL", "info",
                                   f"{name} == 평가 기준 시점 {cut}: as_of 가 배타적 상한(half-open)이면 정상. "
                                   f"'포함 마지막 날'이면 하루 누수 — 확인 필요", ev))
    out += check_label_windows(tl.label_spec, tl.observation_windows)
    return out


def check(tl: Timeline, mode: str = "research") -> list[dict]:
    """research: 구조화된 경고 목록 반환. strict: warning 이상이 있으면 FutureInformationError."""
    if mode not in ("research", "strict"):
        raise ValueError("mode 는 'research' 또는 'strict'")
    findings = detect_risks(tl)
    if mode == "strict":
        bad = [f for f in findings if SEVERITY_ORDER[f.severity] >= SEVERITY_ORDER["warning"]]
        if bad:
            raise FutureInformationError(bad)
    return [f.to_dict() for f in findings]
