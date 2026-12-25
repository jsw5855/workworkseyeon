"""W4 가중치 실험 키트 만들기 — 팀 드라이브 공유용 (원본 청취 기록 없이 w·결합식 실험 가능).

    uv run python scripts/build_w4_kit.py        # → data/share/w4_kit/ (git 제외)

scripts/run_w4.py evaluate 와 같은 재료(후보, P, S_a, 인기도, 기준 시점 전 청취 마스크, 정답)를
사용자 가명으로 바꿔 저장한다. 원본 청취 기록·날짜·ListenBrainz 사용자 ID 는 넣지 않는다.
코드(kit_lib.py, 예시 노트북, README)는 share/w4_kit/ 에서 복사한다.
"""

from __future__ import annotations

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
from hamo.models import taste  # noqa: E402
from run_w4 import DS, EVAL_ASOF, EVENTS, load_space  # noqa: E402

OUT = PROJECT_ROOT / "data" / "share" / "w4_kit"
TEMPLATE = PROJECT_ROOT / "share" / "w4_kit"


def csr(sets: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    indptr = np.zeros(len(sets) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(s) for s in sets])
    indices = np.array([j for s in sets for j in sorted(s)], dtype=np.int32)
    return indptr, indices


def main() -> int:
    t = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.iterdir():                    # 이전 빌드 잔여물 정리
        if p.is_file():
            p.unlink()
    con = connect(PROJECT_ROOT / "data" / "interim" / "duckdb_tmp")
    vocab, vver, amat, arow = load_space()
    prof = pd.read_parquet(DS / "profiles.parquet", filters=[("profile_version", "==", "taste_eval_v1")])
    prior = pd.read_parquet(DS / "artist_prior.parquet")
    prior = prior[prior.version.str.startswith("eval_train_users")]
    prior_version = str(prior.version.iloc[0])
    cand = prior[(prior.prior_status == "observed") & prior.artist_key.isin(arow)].reset_index(drop=True)
    cidx = {a: i for i, a in enumerate(cand.artist_key)}
    A = amat[[arow[a] for a in cand.artist_key]].toarray().astype(np.float32)
    uad = taste.user_artist_days(con, EVENTS, EVAL_ASOF)
    pop = uad.groupby("artist_key").user_id.nunique()
    pop_c = cand.artist_key.map(pop).fillna(0).to_numpy(np.float32)
    known = uad.groupby("user_id").artist_key.apply(set)
    groups = pd.read_parquet(DS / "splits.parquet", columns=["user_id", "user_group"]).drop_duplicates()
    pairs = pd.read_parquet(DS / "pairs.parquet", columns=["user_id", "artist_key", "t0", "status", "y"])
    pairs = pairs[pd.to_datetime(pairs.t0) >= pd.Timestamp(EVAL_ASOF)]
    sus = pairs[(pairs.status == "LABELED") & (pairs.y == 1)]
    rel_s = sus.groupby("user_id").artist_key.apply(lambda s: [cidx[a] for a in set(s) if a in cidx])
    rel_d = pairs.groupby("user_id").artist_key.apply(lambda s: [cidx[a] for a in set(s) if a in cidx])
    pv = prof.set_index("user_id")

    names = pd.read_parquet(DS / "artists.parquet", columns=["artist_key", "display_name"])
    cands = pd.DataFrame({"col": np.arange(len(cand)), "artist_key": cand.artist_key,
                          "artist_name": cand.artist_key.map(names.set_index("artist_key").display_name),
                          "S_a": cand.S_a.astype(np.float32), "pop_users": pop_c})
    cands.to_parquet(OUT / "candidates.parquet", index=False)

    user_rows, summary = [], {}
    for g in ("valid", "test"):
        users = sorted(set(groups[groups.user_group == g].user_id) & set(pairs.user_id))
        P = np.full((len(users), len(cand)), np.nan, dtype=np.float32)
        n = np.zeros(len(users), dtype=np.int64)
        has = np.zeros(len(users), dtype=bool)
        for i, u in enumerate(users):
            if u in pv.index and pv.loc[u, "profile_vec"] is not None:
                vec = np.asarray(pv.loc[u, "profile_vec"], dtype=np.float32)
                if np.linalg.norm(vec) > 0:
                    P[i] = A @ vec
                    has[i] = True
                n[i] = pv.loc[u, "n_valid_artist_days"]
        kn = [[cidx[a] for a in known.get(u, ()) if a in cidx] for u in users]
        ki, kx = csr(kn)
        si, sx = csr([rel_s.get(u, []) for u in users])
        di, dx = csr([rel_d.get(u, []) for u in users])
        # 드라이브 연결 업로드 한도(약 7MB) 때문에 P 를 사용자 행 기준 4개 파일로 나눔 (값은 그대로 float32)
        for j, part in enumerate(np.array_split(P, 4, axis=0), start=1):
            np.savez_compressed(OUT / f"{g}_P{j}.npz", P=part)
        np.savez_compressed(OUT / f"{g}.npz", S=cands.S_a.to_numpy(np.float32), POP=pop_c,
                            known_indptr=ki, known_indices=kx, sus_indptr=si, sus_indices=sx,
                            disc_indptr=di, disc_indices=dx)
        for i, u in enumerate(users):
            user_rows.append({"group": g, "row": i, "user": f"{g[0]}{i + 1:04d}",
                              "n_valid_artist_days": int(n[i]), "has_profile": bool(has[i])})
        summary[g] = {"users": len(users), "users_with_profile": int(has.sum()),
                      "users_with_sustained": int(sum(1 for s in si[1:] - si[:-1] if s)),
                      "users_with_discovered": int(sum(1 for s in di[1:] - di[:-1] if s))}
    pd.DataFrame(user_rows).to_parquet(OUT / "users.parquet", index=False)

    for f in TEMPLATE.iterdir():
        if f.is_file():
            shutil.copy2(f, OUT / f.name)
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in ("manifest.json", "SHA256SUMS.txt"))
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()), encoding="utf-8", newline="\n")
    manifest = {"kit": "hamo_w4_weight_kit_v1", "dataset": "ListenBrainz 2023-2025 (CC0), first 10GB of dump",
                "tags": "MusicBrainz artist tags (CC BY-NC-SA 3.0)", "as_of": EVAL_ASOF, "top_k": 50,
                "prior_version": prior_version, "profile_version": "taste_eval_v1", "tag_vocab_version": vver,
                "candidates": len(cand), "groups": summary, "source_script": "scripts/build_w4_kit.py",
                "sizes_bytes": {p.name: p.stat().st_size for p in files}, "elapsed_sec": round(time.time() - t, 1)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
