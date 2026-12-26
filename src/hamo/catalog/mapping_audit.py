"""식별자 매핑·태그 매칭 상태별 태그 커버리지 감사와 우세 MBID 병합 임계값 민감도 (3차 감사 E1).

읽기 전용 감사다. 태그를 새로 붙이거나 매칭을 바꾸지 않는다 (근거 없는 태그 부여 금지, decision_log T02).

매칭 상태 (catalog/tags.py match_artists):
- mbid           : mb:<MBID> 키가 MusicBrainz 덤프에 있음 (근거: 제공 MBID)
- name_unique    : nm:<이름> 키의 정규화 이름이 MusicBrainz 전체에서 1명 (근거: 유일 이름. 오매칭 가능성 → 검수 권장)
- name_ambiguous : 같은 정규화 이름이 MusicBrainz 에 여러 명 (동명이인) → 태그 없음
- name_not_found : 이름이 MusicBrainz 에 없음 → 태그 없음
- mbid_not_found : MBID 가 덤프에 없음 (병합된 옛 MBID 가능) → 태그 없음
매칭됐어도 덤프에 양수 득표 태그가 없으면 'matched_no_tags' 로 따로 센다 (매칭 실패와 구분).

우세 MBID 병합 (data/events.py, decision_log I02·I07):
MBID 없는 행의 정규화 이름이 MBID 청취에서 쓰인 MBID 가 1개면 name_to_unique_mbid, 여러 개라도 최다 MBID 의
비중이 DOMINANT_SHARE(0.9) 이상이면 name_to_dominant_mbid 로 그 MBID 에 병합, 아니면 ambiguous_name('nm:').
MBID 가 붙은 행은 제공값 유지. dominant_merge 는 이 규칙을 pandas 로 그대로 옮겨 임계값만 바꿔 본다.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

MATCHED = ("mbid", "name_unique")
FAILURE_REASON = {
    "name_not_found": "이름이 MusicBrainz 에 없음",
    "name_ambiguous": "동명이인: 같은 정규화 이름의 MusicBrainz 아티스트가 여러 명 (임의 선택하지 않음)",
    "mbid_not_found": "MBID 가 태그 덤프에 없음 (병합·삭제된 옛 MBID 가능)",
    "matched_no_tags": "매칭은 됐지만 덤프에 양수 득표 태그가 없음",
}
EXPECTED_PREFIX = {"mbid": "mb:", "mbid_not_found": "mb:", "name_unique": "nm:",
                   "name_ambiguous": "nm:", "name_not_found": "nm:"}
_WS = re.compile(r"[\t\n\f\r ]+")   # RE2 의 \s 와 같은 ASCII 공백 집합 (duckdb regexp_replace)
_MBID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def norm_name(x) -> str | None:
    """events.py norm_name 매크로와 같은 정규화: NFC → 연속 공백 1칸 → trim → 소문자, 빈 문자열은 None."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = _WS.sub(" ", unicodedata.normalize("NFC", str(x))).strip(" ").lower()
    return s or None


def valid_mbid(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip().lower()
    return s if _MBID.fullmatch(s) else None


# ---------------------------------------------------------------- 태그 커버리지

def _has_tags(tags: pd.Series) -> np.ndarray:
    return tags.map(lambda t: t is not None and not (isinstance(t, float) and np.isnan(t)) and len(t) > 0).to_numpy(bool)


def coverage_class(match_status: pd.Series, has_tags: np.ndarray) -> np.ndarray:
    ms = match_status.to_numpy(object)
    return np.where(has_tags, "tagged",
                    np.where(np.isin(ms, MATCHED), "matched_no_tags", np.char.add("no_match:", ms.astype(str))))


def coverage_breakdown(catalog: pd.DataFrame, tag_vector_artists: set[str] | None = None,
                       weight_col: str = "n_listens") -> dict:
    """곡·아티스트·청취 가중 기준 태그 커버리지를 매칭 상태별로.

    catalog: track_key, artist_key, match_status, tags (list|None), [n_listens].
    tag_vector_artists: TF-IDF 태그 벡터가 있는 artist_key 집합 (있으면 has_tag_vector 도 집계).
    integrity: 매칭 근거 없는 상태(name_ambiguous 등)에 태그가 붙은 행 = 근거 없는 태그 → 0 이어야 함.
    """
    c = catalog[["track_key", "artist_key", "match_status"]].copy()
    c["has_tags"] = _has_tags(catalog["tags"])
    c["w"] = catalog[weight_col].to_numpy(float) if weight_col in catalog.columns else 1.0
    if tag_vector_artists is not None:
        c["has_tag_vector"] = c["artist_key"].isin(tag_vector_artists).to_numpy()
    c["coverage_class"] = coverage_class(c["match_status"], c["has_tags"].to_numpy())
    flags = ["has_tags"] + (["has_tag_vector"] if tag_vector_artists is not None else [])

    def summarize(g: pd.DataFrame) -> dict:
        a = g.groupby("artist_key").agg(**{f: (f, "max") for f in flags}, w=("w", "sum"))
        r = {"tracks": int(len(g)), "artists": int(len(a)), "listens": float(g["w"].sum())}
        for f in flags:
            r[f"{f}_track_share"] = round(float(g[f].mean()), 4) if len(g) else None
            r[f"{f}_artist_share"] = round(float(a[f].mean()), 4) if len(a) else None
            r[f"{f}_listen_share"] = round(float((g["w"] * g[f]).sum() / g["w"].sum()), 4) if g["w"].sum() else None
        return r

    tot_t, tot_a, tot_w = len(c), c["artist_key"].nunique(), float(c["w"].sum())
    by_status = {}
    for s, g in c.groupby("match_status"):
        r = summarize(g)
        r.update({"share_of_tracks": round(r["tracks"] / tot_t, 4), "share_of_artists": round(r["artists"] / tot_a, 4),
                  "share_of_listens": round(r["listens"] / tot_w, 4),
                  "evidence": "provider_mbid" if s == "mbid" else
                              "unique_normalized_name (검수 권장)" if s == "name_unique" else "none",
                  "failure_reason": FAILURE_REASON.get(s)})
        by_status[s] = r
    by_class = {}
    for k, g in c.groupby("coverage_class"):
        by_class[k] = {"tracks": int(len(g)), "artists": int(g["artist_key"].nunique()),
                       "share_of_tracks": round(len(g) / tot_t, 4),
                       "share_of_listens": round(float(g["w"].sum()) / tot_w, 4),
                       "reason": FAILURE_REASON.get(k.removeprefix("no_match:")) if k != "tagged" else None}
    # 무결성: 근거 없는 태그, 키 접두어 불일치
    no_evidence = ~c["match_status"].isin(MATCHED) & c["has_tags"]
    pref = c["match_status"].map(EXPECTED_PREFIX)
    bad_prefix = pd.Series([isinstance(p, str) and not str(k).startswith(p)
                            for k, p in zip(c["artist_key"], pref)], index=c.index, dtype=bool)
    unknown_status = sorted(set(c["match_status"].dropna()) - set(EXPECTED_PREFIX))
    integrity = {
        "tags_without_match_evidence_rows": int(no_evidence.sum()),
        "key_prefix_mismatch_rows": int(bad_prefix.sum()),
        "unknown_match_status": unknown_status,
        "artists_with_multiple_status": int((c.groupby("artist_key")["match_status"].nunique() > 1).sum()),
    }
    integrity["ok"] = not (integrity["tags_without_match_evidence_rows"] or integrity["key_prefix_mismatch_rows"]
                           or unknown_status)
    return {"overall": summarize(c), "by_match_status": by_status, "by_coverage_class": by_class,
            "ambiguous_vs_unique": {
                "name_unique_artists": by_status.get("name_unique", {}).get("artists", 0),
                "name_ambiguous_artists": by_status.get("name_ambiguous", {}).get("artists", 0),
                "note": "name_unique 는 MusicBrainz 에 그 이름이 1명일 때만 매칭(유효), name_ambiguous(동명이인)는 "
                        "후보가 여러 명이라 매칭·태그를 붙이지 않는다"},
            "integrity": integrity}


# ---------------------------------------------------------------- 우세 MBID 병합 민감도

def name_stats(ev: pd.DataFrame) -> pd.DataFrame:
    """이름별 MBID 수, 최다 MBID, 최다 비중 (events.py name_mbid/name_stats 와 같음, 가중치 n=청취 수).
    최다가 동률이면 events.py(arg_max)는 임의 선택 → 여기서는 MBID 사전순 첫 번째 (ties 로 표시)."""
    m = ev[ev["artist_mbid"].notna() & ev["artist_name_norm"].notna()]
    nm = m.groupby(["artist_name_norm", "artist_mbid"], as_index=False)["n"].sum()
    nm = nm.sort_values(["artist_name_norm", "n", "artist_mbid"], ascending=[True, False, True])
    g = nm.groupby("artist_name_norm")
    st = pd.DataFrame({"n_mbids": g.size(), "top_mbid": g["artist_mbid"].first(), "top_n": g["n"].max(),
                       "sum_n": g["n"].sum()})
    st["top_share"] = st["top_n"] / st["sum_n"]
    st["top_ties"] = (nm["n"] == g["n"].transform("max")).groupby(nm["artist_name_norm"]).sum().astype(int)
    return st


def dominant_merge(ev: pd.DataFrame, threshold: float | None = 0.9) -> pd.DataFrame:
    """events-like 프레임(user_id, artist_name_norm, artist_mbid(None 허용), n) 에 artist_key, mapping_status 를 붙인다.
    threshold=None 이면 우세 병합을 끈다(유일 MBID 병합은 유지). artist_name_norm·artist_mbid 는 이미 정규화된 값."""
    out = ev.copy()
    st = name_stats(ev)
    j = out[["artist_name_norm"]].merge(st, left_on="artist_name_norm", right_index=True, how="left")
    has = out["artist_mbid"].notna().to_numpy()
    nmb = j["n_mbids"].fillna(0).to_numpy()
    share = j["top_share"].fillna(0).to_numpy()
    dom = (share >= threshold) if threshold is not None else np.zeros(len(out), bool)
    status = np.select([has, nmb == 1, (nmb > 1) & dom, nmb > 1],
                       ["mbid", "name_to_unique_mbid", "name_to_dominant_mbid", "ambiguous_name"], "name_only")
    top = j["top_mbid"].to_numpy(object)
    mb = out["artist_mbid"].to_numpy(object)
    name = out["artist_name_norm"].to_numpy(object)
    key = np.where(status == "mbid", np.char.add("mb:", mb.astype(str)),
                   np.where(np.isin(status, ["name_to_unique_mbid", "name_to_dominant_mbid"]),
                            np.char.add("mb:", top.astype(str)), np.char.add("nm:", name.astype(str))))
    out["artist_key"] = key
    out["mapping_status"] = status
    return out


def merge_sensitivity(ev: pd.DataFrame, thresholds=(0.8, 0.9, 0.95, None), reference: float | None = 0.9) -> dict:
    """임계값별 상태별 행 수·청취 수·키 수, 기준(0.9) 대비 키가 바뀐 행·청취."""
    res: dict = {"thresholds": [t if t is not None else "no_merge" for t in thresholds], "by_threshold": {}}
    ref = dominant_merge(ev, reference)["artist_key"].to_numpy()
    st = name_stats(ev)
    for t in thresholds:
        m = dominant_merge(ev, t)
        name = "no_merge" if t is None else f"{t:g}"
        changed = m["artist_key"].to_numpy() != ref
        res["by_threshold"][name] = {
            "rows": m.groupby("mapping_status").size().astype(int).to_dict(),
            "listens": m.groupby("mapping_status")["n"].sum().astype(float).to_dict(),
            "keys": m.groupby("mapping_status")["artist_key"].nunique().astype(int).to_dict(),
            "distinct_keys_total": int(m["artist_key"].nunique()),
            "names_merged_dominant": int(((st["n_mbids"] > 1) & (st["top_share"] >= t)).sum()) if t is not None else 0,
            "rows_key_changed_vs_ref": int(changed.sum()),
            "listens_key_changed_vs_ref": float(m.loc[changed, "n"].sum()),
        }
    res["reference"] = reference
    res["names_multi_mbid"] = int((st["n_mbids"] > 1).sum())
    res["names_multi_mbid_with_top_ties"] = int(((st["n_mbids"] > 1) & (st["top_ties"] > 1)).sum())
    return res
