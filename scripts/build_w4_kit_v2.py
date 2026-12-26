"""W4 실험 키트 v2 추가 파일 만들기 — 팀원 데이터 요청(docs/DATA_REQUEST_V2.md, review/pipeline-audit 브랜치) 대응.

    uv run python scripts/build_w4_kit_v2.py --audit-src <pipeline-audit 브랜치의 src 폴더>
        → data/share/w4_kit_v2/ (git 제외). 키트 v1(data/share/w4_kit/)이 먼저 있어야 한다.

만드는 파일 (그룹 g = valid, test; 사용자·후보 순서는 키트 v1 과 같다):
  V1  candidates_v2.parquet         기준 시점 전 청취자 3명 이상 아티스트 전체 (+v1 후보). 태그·S 조건 없음
  V1b {g}_v2.npz, {g}_v2_P1..P8.npz  v2 후보 기준 S·POP·들은 목록·정답, P (태그 없는 후보는 NaN)
  V2  users_v2.parquet              사용자별 태그 커버리지·전체 기록량·유효 태그 기록량
  V3  {g}_P_recent.npz              최근 30/90/180일·반감기 30/90/180일 취향 P (v1 후보 5,700개 기준)
  V4  {g}_omitted_truth.parquet     v1 후보 밖 정답 수와 제외 사유
  V5  prior_eval_alpha.parquet      W2 평가판 prior (n_eff, k_eff, global_mu), w2_valid_labels.parquet (W2 valid 정답)

최근 취향 식은 팀원 모듈 hamo.models.taste_profiles 를 그대로 불러 쓴다(식이 두 곳에서 갈라지지 않게).
원본 청취 기록·날짜·ListenBrainz 사용자 ID 는 넣지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hamo.config import PROJECT_ROOT  # noqa: E402
from hamo.data.events import connect  # noqa: E402
from build_w4_kit import csr  # noqa: E402
from run_w4 import DS, EVAL_ASOF, EVENTS, load_space  # noqa: E402

KIT_V1 = PROJECT_ROOT / "data" / "share" / "w4_kit"
OUT = PROJECT_ROOT / "data" / "share" / "w4_kit_v2"
TEMPLATE = PROJECT_ROOT / "share" / "w4_kit_v2"
MIN_PRE_USERS = 3        # V1 후보 조건: 기준 시점 전 청취자 수
P_PARTS = 8              # v2 P 를 사용자 행 기준으로 나눌 파일 수
GROUPS = ("valid", "test")


def kit_users(groups: pd.DataFrame, pairs: pd.DataFrame, g: str) -> list[str]:
    """build_w4_kit.py 와 같은 사용자 순서 (그룹 사용자 ∩ 기준 시점 이후 pairs 사용자, user_id 정렬)."""
    return sorted(set(groups[groups.user_group == g].user_id) & set(pairs.user_id))


def user_activity(con, users: list[str], tagged: set[str]) -> pd.DataFrame:
    """기준 시점 전 (사용자, 아티스트) 별 청취 날 수·청취 수 → 사용자별 커버리지·집중도 (V2)."""
    ua = con.execute(f"""
        SELECT user_id, artist_key, count(DISTINCT day_utc)::BIGINT AS days, count(*)::BIGINT AS listens
        FROM read_parquet('{EVENTS.as_posix()}')
        WHERE day_utc < DATE '{EVAL_ASOF}'
        GROUP BY ALL
    """).df()
    ua = ua[ua.user_id.isin(set(users))]
    ua["tag"] = ua.artist_key.isin(tagged)
    ua["vd"] = np.where(ua.tag, ua.days, 0)
    ua["vl"] = np.where(ua.tag, ua.listens, 0)
    g = ua.groupby("user_id").agg(n_artist_days_total=("days", "sum"), n_listens_pre=("listens", "sum"),
                                  n_valid_artist_days_pre=("vd", "sum"), n_valid_listens_pre=("vl", "sum"),
                                  n_artists_pre=("artist_key", "size"), top=("listens", "max"))
    tot = ua.user_id.map(g.n_listens_pre)
    p = ua.listens / tot
    ent = (-(p * np.log(p))).groupby(ua.user_id).sum()
    out = pd.DataFrame(index=pd.Index(users, name="user_id"))
    out = out.join(g).join(ent.rename("artist_entropy_pre"))
    for c in ("n_artist_days_total", "n_listens_pre", "n_valid_artist_days_pre", "n_valid_listens_pre", "n_artists_pre"):
        out[c] = out[c].fillna(0).astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["coverage_artist_days"] = np.where(out.n_artist_days_total > 0,
                                               out.n_valid_artist_days_pre / out.n_artist_days_total, np.nan)
        out["coverage_listens"] = np.where(out.n_listens_pre > 0, out.n_valid_listens_pre / out.n_listens_pre, np.nan)
        out["top_artist_share_pre"] = np.where(out.n_listens_pre > 0, out.top / out.n_listens_pre, np.nan)
    out["artist_entropy_pre"] = np.where(out.n_listens_pre > 0, out.artist_entropy_pre, np.nan)
    return out.drop(columns="top")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audit-src", type=Path, default=None,
                    help="hamo.models.taste_profiles 가 있는 src 폴더 (pipeline-audit 브랜치가 main 에 합쳐지기 전)")
    a = ap.parse_args(argv)
    if a.audit_src:                      # hamo 패키지는 이미 이 저장소 src 에서 불러왔으므로 models 경로만 덧붙인다
        import hamo.models
        hamo.models.__path__.append(str((a.audit_src / "hamo" / "models").resolve()))
    try:
        from hamo.models import taste_profiles as tp
    except ImportError:
        print("hamo.models.taste_profiles 를 찾을 수 없음 — --audit-src 로 pipeline-audit 브랜치의 src 를 지정", file=sys.stderr)
        return 2
    if not (KIT_V1 / "users.parquet").exists():
        print(f"키트 v1 없음: {KIT_V1} — 먼저 scripts/build_w4_kit.py", file=sys.stderr)
        return 2

    t = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.iterdir():
        if p.is_file():
            p.unlink()
    con = connect(PROJECT_ROOT / "data" / "interim" / "duckdb_tmp")
    vocab, vver, amat, arow = load_space()
    tagged = set(arow)

    # ---- 키트 v1 기준
    v1u = pd.read_parquet(KIT_V1 / "users.parquet")
    v1c = pd.read_parquet(KIT_V1 / "candidates.parquet").sort_values("col").reset_index(drop=True)
    v1idx = {k: i for i, k in enumerate(v1c.artist_key)}

    prior_all = pd.read_parquet(DS / "artist_prior.parquet")
    prior = prior_all[prior_all.version.str.startswith("eval_train_users")].reset_index(drop=True)
    prior_version = str(prior.version.iloc[0])
    obs = prior[prior.prior_status == "observed"].set_index("artist_key")
    status_map = prior.set_index("artist_key").prior_status

    pre = con.execute(f"""
        SELECT artist_key, count(DISTINCT user_id)::BIGINT AS pre_users
        FROM read_parquet('{EVENTS.as_posix()}') WHERE day_utc < DATE '{EVAL_ASOF}' GROUP BY 1
    """).df().set_index("artist_key").pre_users

    # ---- V1 후보: 기준 시점 전 청취자 ≥ 3 ∪ v1 후보. v1 후보를 앞(col 0..5699, 같은 순서)에 두고 나머지는 artist_key 순
    extra = sorted(set(pre[pre >= MIN_PRE_USERS].index) - set(v1idx))
    keys = list(v1c.artist_key) + extra
    cidx = {k: i for i, k in enumerate(keys)}
    names = pd.read_parquet(DS / "artists.parquet", columns=["artist_key", "display_name"]).set_index("artist_key").display_name
    kser = pd.Series(keys)
    s_obs = kser.isin(obs.index).to_numpy()
    cands = pd.DataFrame({
        "col": np.arange(len(keys), dtype=np.int64), "artist_key": keys, "artist_name": kser.map(names).to_numpy(),
        "S_a": np.where(s_obs, kser.map(obs.S_a).to_numpy(float), np.nan).astype(np.float32),
        "pop_users": kser.map(pre).fillna(0).to_numpy(np.float32),
        "has_tag_vector": kser.isin(tagged).to_numpy(), "s_observed": s_obs,
        "prior_status": kser.map(status_map).fillna("unobserved").to_numpy(),
        "in_v1": np.arange(len(keys)) < len(v1c)})
    assert np.allclose(cands.S_a[:len(v1c)], v1c.S_a, atol=1e-6) and np.allclose(cands.pop_users[:len(v1c)], v1c.pop_users)
    assert (cands.has_tag_vector & cands.s_observed)[:len(v1c)].all()
    cands.to_parquet(OUT / "candidates_v2.parquet", index=False)
    tag_cols = np.flatnonzero(cands.has_tag_vector.to_numpy())
    A2 = amat[[arow[k] for k in cands.artist_key.to_numpy()[tag_cols]]]
    A1 = amat[[arow[k] for k in v1c.artist_key]]

    # ---- 사용자·프로필·정답 재료
    prof = pd.read_parquet(DS / "profiles.parquet", filters=[("profile_version", "==", "taste_eval_v1")]).set_index("user_id")
    groups = pd.read_parquet(DS / "splits.parquet", columns=["user_id", "user_group"]).drop_duplicates()
    pairs_all = pd.read_parquet(DS / "pairs.parquet", columns=["user_id", "artist_key", "t0", "status", "y", "flag_abnormal"])
    pairs = pairs_all[pd.to_datetime(pairs_all.t0) >= pd.Timestamp(EVAL_ASOF)]
    sus = pairs[(pairs.status == "LABELED") & (pairs.y == 1)]
    sus_by = sus.groupby("user_id").artist_key.apply(set)
    disc_by = pairs.groupby("user_id").artist_key.apply(set)
    known_by = con.execute(f"""
        SELECT DISTINCT user_id, artist_key FROM read_parquet('{EVENTS.as_posix()}') WHERE day_utc < DATE '{EVAL_ASOF}'
    """).df().groupby("user_id").artist_key.apply(set)

    agg = tp.aggregate_user_artist_sql(con, EVENTS, EVAL_ASOF)
    pset = tp.build_profile_set(agg, amat, arow, as_of=EVAL_ASOF)

    users_v2, summary, uid_of = [], {}, {}
    for g in GROUPS:
        users = kit_users(groups, pairs, g)
        u1 = v1u[v1u.group == g].sort_values("row").reset_index(drop=True)
        assert len(users) == len(u1), (g, len(users), len(u1))
        uid_of[g] = users
        n_v1 = np.array([int(prof.loc[u, "n_valid_artist_days"]) if u in prof.index else 0 for u in users])
        assert np.array_equal(n_v1, u1.n_valid_artist_days.to_numpy()), f"{g}: 사용자 순서가 키트 v1 과 다름"

        # V1b: v2 후보 기준 P·S·POP·들은 목록·정답
        nu, nc = len(users), len(keys)
        U = np.zeros((nu, len(vocab)), dtype=np.float32)
        has = np.zeros(nu, dtype=bool)
        for i, u in enumerate(users):
            if u in prof.index and prof.loc[u, "profile_vec"] is not None:
                v = np.asarray(prof.loc[u, "profile_vec"], dtype=np.float32)
                if np.linalg.norm(v) > 0:
                    U[i], has[i] = v, True
        assert np.array_equal(has, u1.has_profile.to_numpy())
        P = np.full((nu, nc), np.nan, dtype=np.float32)
        P[np.ix_(has, tag_cols)] = np.asarray(U[has] @ A2.T.toarray(), dtype=np.float32) if has.any() else 0
        # v1 키트 P 와 같은 값인지 (v1 후보는 앞 5,700열)
        p1 = np.concatenate([np.load(f)["P"] for f in sorted(KIT_V1.glob(f"{g}_P*.npz"))], axis=0)
        assert np.allclose(P[:, :len(v1c)], p1, atol=1e-5, equal_nan=True), f"{g}: v1 P 재현 실패"
        for j, part in enumerate(np.array_split(P, P_PARTS, axis=0), start=1):
            np.savez_compressed(OUT / f"{g}_v2_P{j}.npz", P=part)
        del P, p1
        ki, kx = csr([[cidx[k] for k in known_by.get(u, ()) if k in cidx] for u in users])
        si, sx = csr([[cidx[k] for k in sus_by.get(u, ()) if k in cidx] for u in users])
        di, dx = csr([[cidx[k] for k in disc_by.get(u, ()) if k in cidx] for u in users])
        np.savez_compressed(OUT / f"{g}_v2.npz", S=cands.S_a.to_numpy(np.float32), POP=cands.pop_users.to_numpy(np.float32),
                            known_indptr=ki, known_indices=kx, sus_indptr=si, sus_indices=sx,
                            disc_indptr=di, disc_indices=dx)

        # V3: 최근·감쇠 P (v1 후보 기준). full 은 키트 v1 P 와 같아야 한다
        pm = tp.p_matrices(pset, users, A1)
        full = np.concatenate([np.load(f)["P"] for f in sorted(KIT_V1.glob(f"{g}_P*.npz"))], axis=0)
        assert np.allclose(pm[tp.KIND_FULL], full, atol=1e-5, equal_nan=True), f"{g}: taste_profiles full ≠ 키트 P"
        rec = {f"P_{w}d": pm[tp.recent_kind(w)] for w in tp.WINDOWS}
        rec.update({f"P_hl{h}": pm[tp.decay_kind(h)] for h in tp.HALF_LIVES})
        rec.update({f"n_{w}d": tp.evidence_for(pset, users, tp.recent_kind(w)).astype(np.float64) for w in tp.WINDOWS})
        np.savez_compressed(OUT / f"{g}_P_recent.npz", **rec)

        # V4: v1 후보 밖 정답 (발견·지속)과 사유
        om = []
        for i, u in enumerate(users):
            d, s = disc_by.get(u, set()), sus_by.get(u, set())
            d_out = [k for k in d if k not in v1idx]
            s_out = [k for k in s if k not in v1idx]
            no_tag = sum(1 for k in d_out if k not in tagged and k in obs.index)
            no_s = sum(1 for k in d_out if k in tagged and k not in obs.index)
            both = sum(1 for k in d_out if k not in tagged and k not in obs.index)
            om.append({"row": i, "n_sus_outside": len(s_out), "n_disc_outside": len(d_out),
                       "n_outside_no_tag": no_tag, "n_outside_no_S": no_s, "n_outside_both": both,
                       "n_sus_inside": len(s) - len(s_out), "n_disc_inside": len(d) - len(d_out),
                       "n_sus_outside_in_v2": sum(1 for k in s_out if k in cidx),
                       "n_disc_outside_in_v2": sum(1 for k in d_out if k in cidx)})
        omd = pd.DataFrame(om).astype(np.int64)
        assert (omd.n_outside_no_tag + omd.n_outside_no_S + omd.n_outside_both == omd.n_disc_outside).all()
        omd.to_parquet(OUT / f"{g}_omitted_truth.parquet", index=False)

        # V2: 사용자별 커버리지·기록량
        act = user_activity(con, users, tagged)
        assert np.array_equal(act.n_valid_artist_days_pre.to_numpy(), n_v1), f"{g}: 유효 태그 기록량이 v1 과 다름"
        ud = u1.copy()
        for c in ("coverage_artist_days", "coverage_listens", "n_artists_pre", "top_artist_share_pre",
                  "artist_entropy_pre", "n_artist_days_total", "n_listens_pre", "n_valid_listens_pre"):
            ud[c] = act[c].to_numpy()
        users_v2.append(ud)

        summary[g] = {"users": nu, "users_with_profile": int(has.sum()),
                      "users_with_sustained_v2": int((np.diff(si) > 0).sum()),
                      "users_with_discovered_v2": int((np.diff(di) > 0).sum()),
                      "sustained_total": int(omd.n_sus_inside.sum() + omd.n_sus_outside.sum()),
                      "sustained_outside_v1": int(omd.n_sus_outside.sum()),
                      "sustained_outside_v1_in_v2": int(omd.n_sus_outside_in_v2.sum()),
                      "discovered_total": int(omd.n_disc_inside.sum() + omd.n_disc_outside.sum()),
                      "discovered_outside_v1": int(omd.n_disc_outside.sum()),
                      "discovered_outside_v1_in_v2": int(omd.n_disc_outside_in_v2.sum()),
                      "outside_reason_no_tag": int(omd.n_outside_no_tag.sum()),
                      "outside_reason_no_S": int(omd.n_outside_no_S.sum()),
                      "outside_reason_both": int(omd.n_outside_both.sum()),
                      "recent_profile_users": {k: int(np.isfinite(v).any(axis=1).sum()) for k, v in rec.items()
                                               if k.startswith("P_")}}
    pd.concat(users_v2, ignore_index=True).to_parquet(OUT / "users_v2.parquet", index=False)

    # ---- V5: W2 평가판 prior 와 W2 valid 정답
    pcols = ["artist_key", "n_valid", "k_sustained", "n_eff", "k_eff", "S_a", "global_mu", "alpha", "as_of", "version",
             "prior_status"]
    prior[pcols].to_parquet(OUT / "prior_eval_alpha.parquet", index=False)
    sp = pd.read_parquet(DS / "splits.parquet", columns=["user_id", "artist_key", "split"])
    lab = pairs_all.merge(sp, on=["user_id", "artist_key"])
    lab = lab[lab.split == "valid"].copy()
    row_of = {u: i for i, u in enumerate(uid_of["valid"])}
    code_of = dict(zip(v1u[v1u.group == "valid"].row, v1u[v1u.group == "valid"].user))
    others = sorted(set(lab.user_id) - set(row_of))
    other_code = {u: f"w{i + 1:04d}" for i, u in enumerate(others)}
    lab["row"] = lab.user_id.map(row_of).fillna(-1).astype(np.int64)
    lab["user"] = [code_of[r] if r >= 0 else other_code[u] for r, u in zip(lab.row, lab.user_id)]
    lab["y"] = lab.y.astype("Int8")
    lab = lab[["user", "row", "artist_key", "status", "y", "flag_abnormal"]].sort_values(["row", "user", "artist_key"])
    lab.to_parquet(OUT / "w2_valid_labels.parquet", index=False)

    # ---- 안내·해시·manifest
    for f in TEMPLATE.iterdir():
        if f.is_file():
            shutil.copy2(f, OUT / f.name)
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in ("manifest.json", "SHA256SUMS.txt"))
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files), encoding="utf-8", newline="\n")
    lb = lab[lab.status == "LABELED"]
    manifest = {
        "kit": "hamo_w4_weight_kit_v2_addon", "base_kit": "hamo_w4_weight_kit_v1", "as_of": EVAL_ASOF,
        "request": "docs/DATA_REQUEST_V2.md (review/pipeline-audit) V1, V1b, V2, V3, V4, V5",
        "candidates_v2": {"rule": f"기준 시점 전 청취자 ≥ {MIN_PRE_USERS} 아티스트 ∪ v1 후보; v1 후보는 col 0..{len(v1c) - 1} 같은 순서",
                          "count": len(keys), "has_tag_vector": int(cands.has_tag_vector.sum()),
                          "s_observed": int(cands.s_observed.sum()),
                          "tag_and_S": int((cands.has_tag_vector & cands.s_observed).sum()),
                          "neither": int((~cands.has_tag_vector & ~cands.s_observed).sum()),
                          "s_observed_rule": "eval prior 의 prior_status == observed (low_support·unobserved 는 S_a=NaN)"},
        "p_recent": {"candidate_space": "v1", "module": "hamo.models.taste_profiles (pipeline-audit)",
                     "day_policy": tp.DAY_POLICY, "n_keys": "기간 안 태그 있는 아티스트의 artist-day 수"},
        "omitted_truth_reasons": "발견 기준 사유: no_tag=태그 없음·S 관측, no_S=태그 있음·S 미관측(low_support 포함), both=둘 다 없음",
        "prior_version": prior_version, "prior_rows": len(prior), "alpha": float(prior.alpha.iloc[0]),
        "global_mu": float(prior.global_mu.iloc[0]),
        "w2_valid_labels": {"rows": len(lab), "labeled": len(lb), "positive_rate": round(float(lb.y.astype(float).mean()), 4),
                            "users": int(lab.user.nunique()), "users_not_in_kit": len(others)},
        "tag_vocab_version": vver, "profile_version": "taste_eval_v1", "groups": summary,
        "source_script": "scripts/build_w4_kit_v2.py",
        "sizes_bytes": {p.name: p.stat().st_size for p in files}, "elapsed_sec": round(time.time() - t, 1)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sizes_bytes"}, ensure_ascii=False, indent=1))
    print(f"총 {sum(manifest['sizes_bytes'].values()) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
