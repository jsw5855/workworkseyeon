"""MusicBrainz JSON 덤프(artist.tar.xz) 스트리밍 추출.

덤프 한 줄 = 아티스트 하나의 JSON. 필요한 필드(id, name, sort-name, disambiguation, type, country,
tags, genres)만 남겨 parquet 로 쓴다. 압축을 디스크에 풀지 않는다.

라이선스: MusicBrainz 핵심 데이터는 CC0, 태그·장르 등 보조 데이터는 CC BY-NC-SA 3.0.
태그로 만든 산출물은 비상업·출처 표시·동일 조건으로만 배포한다 (git 이 아닌 팀 드라이브).
"""

from __future__ import annotations

import lzma
import tarfile
from pathlib import Path

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

TAG = pa.list_(pa.struct([("name", pa.string()), ("count", pa.int32())]))
SCHEMA = pa.schema([
    ("mbid", pa.string()), ("name", pa.string()), ("sort_name", pa.string()),
    ("disambiguation", pa.string()), ("type", pa.string()), ("country", pa.string()),
    ("tags", TAG), ("genres", TAG),
])


def _tags(xs) -> list[dict]:
    out = []
    for t in xs or ():
        name = (t.get("name") or "").strip().lower()
        if name:
            out.append({"name": name, "count": int(t.get("count") or 0)})
    return out


def parse_line(line: bytes) -> dict | None:
    line = line.strip()
    if not line:
        return None
    a = orjson.loads(line)
    if not a.get("id"):
        return None
    return {
        "mbid": a["id"].lower(), "name": a.get("name"), "sort_name": a.get("sort-name"),
        "disambiguation": a.get("disambiguation") or None, "type": a.get("type"),
        "country": a.get("country"), "tags": _tags(a.get("tags")), "genres": _tags(a.get("genres")),
    }


def extract_artists(tar_xz: Path, out: Path, batch: int = 200_000, overwrite: bool = False) -> dict:
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} 이미 존재")
    out.parent.mkdir(parents=True, exist_ok=True)
    n = n_tagged = n_bad = 0
    members = []
    buf: list[dict] = []
    with lzma.open(tar_xz, "rb") as fx, tarfile.open(fileobj=fx, mode="r|") as tf, \
            pq.ParquetWriter(out, SCHEMA, compression="zstd") as w:
        for m in tf:
            members.append({"name": m.name, "size": m.size})
            if not m.isfile() or not m.name.endswith("mbdump/artist"):
                continue
            f = tf.extractfile(m)
            for line in f:
                try:
                    r = parse_line(line)
                except orjson.JSONDecodeError:
                    n_bad += 1
                    continue
                if r is None:
                    continue
                n += 1
                n_tagged += bool(r["tags"] or r["genres"])
                buf.append(r)
                if len(buf) >= batch:
                    w.write_table(pa.Table.from_pylist(buf, SCHEMA))
                    buf.clear()
        if buf:
            w.write_table(pa.Table.from_pylist(buf, SCHEMA))
    return {"artists": n, "with_tags_or_genres": n_tagged, "bad_lines": n_bad, "members": members}
