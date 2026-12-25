"""W4 실행: 사용자 취향 프로필·들은 곡 목록 생성, 랭킹 결합 오프라인 실험 (ListenBrainz).

    uv run python scripts/run_w4.py build      # profiles.parquet, user_known_items.parquet (약 2~3분)
    uv run python scripts/run_w4.py evaluate   # docs/results/w4_results.json (약 1~2분)

오프라인 실험 (§4.4–4.5, 결정 W01/W02/R01/R02):
  기준 시점 2025-01-01 이전 기록으로 프로필과 S_a(eval_train_users 버전)를 만들고,
  2025-01-01 이후 새로 발견해 31~120일에도 계속 들은 아티스트(y=1)를 얼마나 상위에 올리는지 본다.
  후보 = S_a 근거 있음(observed) + 태그 벡터 있음, 사용자가 기준 시점 전에 들은 아티스트는 제외.
  valid 사용자로 비교·선택, test 사용자는 선택된 설정만 한 번 보고한다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamo.config import PROJECT_ROOT  # noqa: E402
from hamo.contracts import CONTRACTS, validate_frame  # noqa: E402
from hamo.data.events import connect  # noqa: E402
from hamo.models import taste  # noqa: E402

DS = PROJECT_ROOT / "data" / "processed" / "listenbrainz"
W3 = PROJECT_ROOT / "data" / "processed" / "w3"
EVENTS = DS / "events.parquet"
RESULTS = PROJECT_ROOT / "docs" / "results" / "w4_results.json"
EVAL_ASOF = "2025-01-01"
DEMO_ASOF = "2026-01-01"
K_TOP = 50


def load_space():
    vocab = list(pd.read_parquet(W3 / "tag_vocab.parquet", columns=["tag"]).tag)
    vec = pd.read_parquet(W3 / "artist_tag_vectors.parquet")
    version = str(vec.version.iloc[0])
    amat, arow = taste.artist_matrix(vec, vocab)
    return vocab, version, amat, arow


def cmd_build() -> None:
    t = time.time()
    con = connect(PROJECT_ROOT / "data" / "interim" / "duckdb_tmp")
    vocab, vver, amat, arow = load_space()
    rows, summary = [], {}
    for name, as_of in (("eval", EVAL_ASOF), ("demo", DEMO_ASOF)):
        uad = taste.user_artist_days(con, EVENTS, as_of)
        users, U, st = taste.build_profiles(uad, amat, arow)
        pver = f"taste_{name}_v1"
        for i, r in enumerate(st.itertuples()):
            vec = U[i] if r.n_valid_artist_days > 0 else None
            rows.append({"user_id": r.user_id, "as_of": as_of, "n_valid_artist_days": int(r.n_valid_artist_days),
                         "tag_vocab_version": vver, "profile_vec": None if vec is None else vec.tolist(),
                         "coverage": float(r.coverage), "profile_version": pver})
        n = st.n_valid_artist_days
        summary[name] = {"as_of": as_of, "users": len(st), "with_profile": int((n > 0).sum()),
                         "n_valid_artist_days_q": {q: float(n[n > 0].quantile(qq)) for q, qq in
                                                   (("p10", .1), ("p25", .25), ("p50", .5), ("p75", .75), ("p90", .9))},
                         "coverage_median": round(float(st.coverage.median()), 4)}
    prof = pd.DataFrame(rows)
    rep = validate_frame(prof, CONTRACTS["profiles"])
    if not rep.ok:
        raise RuntimeError(rep.errors)
    schema = pa.schema([("user_id", pa.string()), ("as_of", pa.string()), ("n_valid_artist_days", pa.int64()),
                        ("tag_vocab_version", pa.string()), ("profile_vec", pa.list_(pa.float32())),
                        ("coverage", pa.float64()), ("profile_version", pa.string())])
    pq.write_table(pa.Table.from_pandas(prof, schema=schema, preserve_index=False), DS / "profiles.parquet",
                   compression="zstd")
    # 들은 곡 목록 (시연 기준 시점) — 사용자별로 정렬해 행 그룹 필터로 한 사용자만 읽을 수 있게 한다
    out = DS / "user_known_items.parquet"
    con.execute(f"""
        COPY (SELECT user_id, '{DEMO_ASOF}' AS as_of, artist_key, track_key, count(*)::INT AS n_listens,
                     max(day_utc) AS last_day
              FROM read_parquet('{EVENTS.as_posix()}') WHERE day_utc < DATE '{DEMO_ASOF}'
              GROUP BY ALL ORDER BY user_id)
        TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)
    """)
    summary["known_items_rows"] = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
    summary["tag_vocab_version"] = vver
    summary["elapsed_sec"] = round(time.time() - t, 1)
    (PROJECT_ROOT / "artifacts" / "w4").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "artifacts" / "w4" / "build.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def cmd_evaluate() -> None:
    t = time.time()
    con = connect(PROJECT_ROOT / "data" / "interim" / "duckdb_tmp")
    vocab, vver, amat, arow = load_space()
    prof = pd.read_parquet(DS / "profiles.parquet", filters=[("profile_version", "==", "taste_eval_v1")])
    prior = pd.read_parquet(DS / "artist_prior.parquet")
    prior = prior[prior.version.str.startswith("eval_train_users")]
    cand = prior[(prior.prior_status == "observed") & prior.artist_key.isin(arow)].reset_index(drop=True)
    cidx = {a: i for i, a in enumerate(cand.artist_key)}
    A = amat[[arow[a] for a in cand.artist_key]]
    uad = taste.user_artist_days(con, EVENTS, EVAL_ASOF)
    pop = uad.groupby("artist_key").user_id.nunique()
    pop_c = cand.artist_key.map(pop).fillna(0).to_numpy(float)
    known = uad.groupby("user_id").artist_key.apply(set)
    groups = pd.read_parquet(DS / "splits.parquet", columns=["user_id", "user_group"]).drop_duplicates()
    pairs = pd.read_parquet(DS / "pairs.parquet", columns=["user_id", "artist_key", "t0", "status", "y"])
    pairs = pairs[pd.to_datetime(pairs.t0) >= pd.Timestamp(EVAL_ASOF)]
    n_q = prof[prof.n_valid_artist_days > 0].n_valid_artist_days.quantile([.25, .5, .75]).round().astype(int).tolist()
    pv = prof.set_index("user_id")

    def run_group(g: str, configs: list[tuple[str, dict]]) -> dict:
        users = sorted(set(groups[groups.user_group == g].user_id) & set(pairs.user_id))
        sus = pairs[(pairs.status == "LABELED") & (pairs.y == 1)]
        rel_s = sus.groupby("user_id").artist_key.apply(lambda s: {cidx[a] for a in s if a in cidx})
        rel_d = pairs.groupby("user_id").artist_key.apply(lambda s: {cidx[a] for a in s if a in cidx})
        U = np.zeros((len(users), len(vocab)), dtype=np.float32)
        n = np.zeros(len(users))
        for i, u in enumerate(users):
            if u in pv.index and pv.loc[u, "profile_vec"] is not None:
                U[i] = np.asarray(pv.loc[u, "profile_vec"], dtype=np.float32)
                n[i] = pv.loc[u, "n_valid_artist_days"]
        has_p = np.linalg.norm(U, axis=1) > 0
        P = np.asarray(U @ A.T.toarray(), dtype=np.float32) if A.shape[0] else np.zeros((len(users), 0))
        P[~has_p] = np.nan
        S = np.tile(cand.S_a.to_numpy(np.float32), (len(users), 1))
        POP = np.tile(pop_c.astype(np.float32), (len(users), 1))
        mask = np.zeros_like(S, dtype=bool)        # 기준 시점 전에 들은 아티스트는 후보 아님
        for i, u in enumerate(users):
            for a in known.get(u, ()):
                j = cidx.get(a)
                if j is not None:
                    mask[i, j] = True
        for M in (S, P, POP):
            M[mask] = np.nan
        Sp, Pp, POPp = taste.percentile_rows(S), taste.percentile_rows(P), taste.percentile_rows(POP)
        out = {"users": len(users), "users_with_profile": int(has_p.sum()), "candidates": int(A.shape[0])}
        res = {}
        for name, c in configs:
            if c["kind"] == "pop":
                R = POPp
            else:
                Sn, Pn = (Sp, Pp) if c.get("norm", "pct") == "pct" else (S, P)
                if c["kind"] == "S":
                    R = Sn
                elif c["kind"] == "P":
                    R = np.where(np.isnan(Pn), Sn, Pn)          # 프로필 없으면 S 로 대체(표시)
                else:
                    w = np.full(len(users), c["w"]) if "w" in c else n / (n + c["k"])
                    w = np.where(has_p, w, 0.0)[:, None]
                    R = w * np.nan_to_num(Pn, nan=0.0) + (1 - w) * Sn
                    R[np.isnan(Sn)] = np.nan
            res[name] = {"sustained": taste.ranking_metrics(R, [rel_s.get(u, set()) for u in users], K_TOP),
                         "discovered": taste.ranking_metrics(R, [rel_d.get(u, set()) for u in users], K_TOP)}
        out["results"] = res
        return out

    configs = [("popularity", {"kind": "pop"}), ("S_only", {"kind": "S"}), ("P_only", {"kind": "P"}),
               ("fixed_w0.5", {"kind": "R", "w": 0.5})]
    for q, k in zip(("q25", "q50", "q75"), n_q):
        configs.append((f"variable_k_{q}={k}", {"kind": "R", "k": k}))
    configs.append((f"variable_k_q50={n_q[1]}_raw", {"kind": "R", "k": n_q[1], "norm": "raw"}))
    valid = run_group("valid", configs)
    key = f"ndcg@{K_TOP}"
    best = max((c for c in configs if c[1]["kind"] == "R"), key=lambda c: valid["results"][c[0]]["sustained"][key])
    sel = [c for c in configs if c[0] in ("popularity", "S_only", "P_only", best[0])]
    test = run_group("test", sel)
    res = {"setup": {"as_of": EVAL_ASOF, "prior_version": "eval_train_users_cap0.99", "profile_version": "taste_eval_v1",
                     "tag_vocab_version": vver, "top_k": K_TOP, "k_candidates_from_n_quantiles": dict(zip(("q25", "q50", "q75"), n_q)),
                     "target_sustained": "t0>=as_of, LABELED, y=1", "target_discovered": "t0>=as_of, 모든 상태",
                     "candidate_rule": "S_a observed(eval) & 태그 벡터 있음, 기준 시점 전 청취 아티스트 제외"},
           "valid": valid, "selected_on_valid": best[0], "test": test, "elapsed_sec": round(time.time() - t, 1)}
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "evaluate"])
    a = ap.parse_args()
    {"build": cmd_build, "evaluate": cmd_evaluate}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
