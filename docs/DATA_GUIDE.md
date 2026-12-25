# HAMO 정제 데이터 안내 (팀원용)

W1(정제·식별자 정리) 결과물 안내입니다. 데이터 파일은 GitHub에 올리지 않고 **팀 드라이브**로 공유합니다.
코드는 `src/hamo/data/events.py`, 실행은 `scripts/build_events.py`, 규칙 결정 기록은 `docs/decision_log.md`의 I01~I07을 보세요.
모든 정제 규칙은 아직 **PROPOSED**(팀 승인 전)입니다.

## 1. 받는 방법

1. 팀 드라이브의 `HAMO_data/` 에서 `lastfm1k/`, `listenbrainz/` 폴더를 받습니다.
2. 저장소의 `data/processed/` 아래에 폴더 이름 그대로 넣습니다.
   ```
   data/processed/lastfm1k/events.parquet
   data/processed/listenbrainz/events.parquet
   ```
3. (선택) 받은 파일이 원본과 같은지 확인합니다. 각 폴더의 `SHA256SUMS.txt`와 비교하면 됩니다.
   ```powershell
   Get-FileHash data\processed\lastfm1k\events.parquet -Algorithm SHA256
   ```

| 폴더 | 크기 | 누가 쓰나 |
| --- | --- | --- |
| `lastfm1k/` | 약 0.45GB | 전원. P0 주 데이터 |
| `listenbrainz/` | 약 1.9GB | A(지속성)·B(카탈로그). 최신 데이터 검증용 |

C·D는 처음엔 합성 fixture로 개발하므로 `lastfm1k/`만 있어도 충분합니다.

## 2. 데이터 한눈에

| | Last.fm-1K | ListenBrainz |
| --- | --- | --- |
| 기간 | 2005-02 ~ 2009-05-05 | 2023-01-01 ~ 2025-12-31 |
| 청취(행) | 18,997,394 | 105,849,456 |
| 사용자 | 991 | 5,591 |
| 아티스트 키 | 176,057 | 1,588,860 |
| 곡 키 | 1,491,836 | 8,089,053 |
| 비정상 의심 사용자 | 4 | 91 (청취의 약 27%) |
| 라이선스 | **비상업·연구용** (팀 외부 공유 금지) | CC0 |

- ListenBrainz는 덤프 앞 10GB(사용자 ID 앞쪽 = 일찍 가입한 사용자)에서 뽑은 표본입니다. 전체 사용자를 대표하지 않습니다.
- ListenBrainz `user_id`는 `lb_` 접두사가 붙은 숫자 ID입니다. 공개 사용자명은 저장하지 않았습니다.

## 3. 파일별 설명

### `events.parquet` — 정제된 청취 기록 (1행 = 1회 청취)

| 열 | 뜻 |
| --- | --- |
| `user_id` | 사용자 ID |
| `ts_utc` / `day_utc` | 청취 시각(UTC) / 날짜 |
| `artist_key` | **분석에 쓰는 아티스트 ID.** `mb:<MBID>` 또는 `nm:<정규화한 이름>` |
| `track_key` | 분석용 곡 ID. `tr:` + (artist_key + 정규화 곡명)의 해시 16자 |
| `artist_name_orig`, `track_name_orig` | 원본 표기 (화면 표시용) |
| `artist_mbid_orig`, `track_mbid_orig` | 원본 MBID (없으면 null) |
| `mapping_status` | artist_key를 어떻게 정했는지 (아래 표) |
| `duration_ms` | 곡 길이. ListenBrainz 일부만 있음, Last.fm은 전부 null |
| `music_service` | 재생 서비스. ListenBrainz 일부만 있음 (spotify.com 약 23%) |

`mapping_status` 값:

| 값 | 뜻 | 신뢰도 |
| --- | --- | --- |
| `mbid` | 그 행에 아티스트 MBID가 있었음 | 높음 |
| `name_to_unique_mbid` | 행엔 MBID가 없지만, 같은 이름이 다른 행에서 MBID 하나로만 쓰임 | 높음 |
| `name_to_dominant_mbid` | 같은 이름에 MBID가 여러 개인데 하나가 90% 이상 → 그 MBID로 병합 (I07) | 중간 |
| `ambiguous_name` | 같은 이름에 MBID가 여러 개이고 우세한 게 없음 → 이름으로 분리 (`nm:`) | 낮음 (동명이인 가능) |
| `name_only` | 이 이름에 MBID가 한 번도 없음 → 이름 키 (`nm:`) | 중간 |

> 이름 정규화 = 유니코드 NFC → 소문자 → 앞뒤 공백 제거 → 연속 공백 1개로.
> 그래서 "Radiohead"와 "radiohead "는 같은 키가 됩니다. 철자가 다른 이름(예: "The Beatles" vs "Beatles")은 합치지 않습니다.

### `artists.parquet` — 아티스트별 요약 (1행 = 1 artist_key)

`display_name`(가장 많이 쓰인 표기), `n_listens`, `n_users`, `n_user_days`(사용자×날짜 수), `first_day`, `last_day`.

### `user_stats.parquet` — 사용자별 요약 (1행 = 1 user_id)

`n_listens`, `n_active_days`, `span_days`(첫~마지막 기록), `max_daily`, `max_gap_days`, `n_artists`, `n_tracks`, `top_artist_share`(가장 많이 들은 아티스트 비율), `flag_abnormal_rate`.

**`flag_abnormal_rate = true` 기준:** 하루 500건 넘게 들은 날이 활동일의 5% 초과 **또는** 하루 최대 2,000건 초과.
봇·중복 제출·팬덤 스트리밍 의심입니다. **삭제하지 않고 표시만** 했습니다. 제외 여부는 W2에서 A가 정합니다.

### `artist_mapping.parquet` — 원본 이름/MBID → artist_key 매핑표

원본 식별자(`source_id`, `source_name`)가 어떤 `artist_key`로 갔는지, 방법(`method`)과 근거 수(`n_listens`, `n_users`)를 담고 있습니다. 태그·카탈로그를 붙일 때(B) 기준표로 씁니다.

### `excluded.parquet` — 격리한 행과 사유 (`exclude_reason`)

- Last.fm: `ts_out_of_range` 153,473건 (문서상 종료일 2009-05-05 이후 기록)
- ListenBrainz: `missing_artist` 155건

### W2 산출물 (`scripts/run_w2.py`)

- `pairs.parquet`: (user_id, artist_key) 신규 발견 쌍. `t0`(처음 들은 날), `status`(LABELED / UNKNOWN_PRE / UNKNOWN_POST), `y`(31~120일 중 2일 이상 재청취=1), 초기 7일 피처(`init_listens`, `init_days`, `day0_listens`), 사전 피처(`prior_active_180`, `prior_new_90`, `asof_pop`), `flag_abnormal`.
- `splits.parquet`: `split`(train / valid / test / unused), `cutoff`, `user_group`. 정의는 결정 기록 SP01.
- `artist_prior.parquet`: 아티스트별 S_a. `version` 이 `full_all_labeled_*` 인 행이 시연용, `eval_train_users_*` 는 평가용. `n_valid`·`k_sustained`(원래 쌍 수), `n_eff`·`k_eff`(기여 상한 적용), `prior_status`(유효 n ≥ 20 이면 observed).
- 결과 해설: [w2_results.md](w2_results.md)

### W3 산출물 (`scripts/build_catalog.py`) — 태그 파생물은 CC BY-NC-SA 3.0 (MusicBrainz), 출처 표시·비상업

- `listenbrainz/catalog.parquet`: 시연용 곡 카탈로그 (133만 곡). `duration_sec`(null 이면 길이 모름, `duration_status` 에 사유), `tags`(아티스트 상위 5 태그), `valence`/`energy`/`acousticness`/`mood_confidence`(아티스트 태그 기반 **대리지표**, null = 추정 불가), `S_a`/`n_eff`/`prior_status`, `n_users`(비정상 의심 제외 청취자 수). 추천 후보는 보통 `duration_sec`·`energy` 가 있고 `prior_status='observed'` 인 곡(약 47만 곡).
- `w3/mb_artist_match.parquet`: 우리 artist_key ↔ MusicBrainz MBID, `match_status`(mbid / name_unique / name_ambiguous / name_not_found / mbid_not_found).
- `w3/artist_tags.parquet`: 아티스트별 태그(`tag`, `votes`, `source`=genre/tag).
- `w3/artist_tag_vectors.parquet`: TF-IDF 태그 벡터 long 포맷(`artist_key`, `tag`, `weight`, `version`), 아티스트별 L2=1. W4 개인 취향 P 입력.
- `w3/tag_vocab.parquet`, `w3/artist_mood.parquet`: 어휘(df, idf)와 아티스트 무드 추정.
- 결과 해설: [w3_results.md](w3_results.md)

### W4 산출물 (`scripts/run_w4.py build`, ListenBrainz 폴더) — 태그 파생물이라 CC BY-NC-SA 3.0

| 파일 | 내용 |
| --- | --- |
| `profiles.parquet` | user_id, as_of, profile_version(`taste_eval_v1` 평가용 / `taste_demo_v1` 시연용), profile_vec(list<float32>, 태그 어휘 순서), n_valid_artist_days, coverage 등 |
| `user_known_items.parquet` | user_id, as_of, artist_key, track_key, n_listens, last_day — user_id 정렬. 한 사용자만 읽을 때는 `filters=[("user_id","==",u)]` |

### 기타

- `quality_report.json`: 행 수, 분포 분위수, 매핑 비율, 연도별 청취 수 등 전체 품질 수치
- `mapping_review_sample.csv`: 매핑 수기 검수용 표본 (병합·분리된 이름 예시)

## 4. 읽는 방법

**ListenBrainz `events`는 1억 행이라 pandas로 통째로 읽으면 메모리가 부족합니다.** DuckDB로 필요한 부분만 읽으세요.

```python
import duckdb
EV = "data/processed/listenbrainz/events.parquet"
US = "data/processed/listenbrainz/user_stats.parquet"

# 비정상 사용자 제외 후 월별 청취 수
duckdb.sql(f"""
    SELECT date_trunc('month', e.day_utc) AS m, count(*) AS n
    FROM '{EV}' e JOIN '{US}' u USING (user_id)
    WHERE NOT u.flag_abnormal_rate
    GROUP BY 1 ORDER BY 1
""").df()

# 필요한 열만 pandas로
df = duckdb.sql(f"SELECT user_id, day_utc, artist_key FROM '{EV}' WHERE user_id = 'lb_1234'").df()
```

Last.fm-1K는 열 몇 개만 고르면 pandas로 읽어도 됩니다 (`pd.read_parquet(path, columns=[...])`).

## 5. 주의할 점

1. **비정상 사용자:** ListenBrainz 91명이 청취의 약 27%이고, 상위 아티스트가 BTS·멤버 솔로로 쏠립니다. 집계 전에 `flag_abnormal_rate`로 거를지 꼭 정하세요.
2. **ListenBrainz 발견 시점:** 2023년 이전 기록은 없으므로, 2023년 초에 "처음 들은" 아티스트는 실제로는 예전부터 듣던 것일 수 있습니다. 첫 180일(2023 상반기)은 과거 기록용으로만 쓰는 걸 권장합니다.
3. **진(Jin)·V 같은 이름은 `ambiguous_name`으로 분리**돼 있습니다. 동명이인 가능성 때문입니다.
4. **곡 키는 아티스트 키에 의존**합니다. 매핑 규칙이 바뀌면 track_key도 바뀌니 결과물에 데이터 버전을 함께 적으세요.
5. **Last.fm 데이터는 팀 밖으로 공유 금지**입니다 (공개 링크·GitHub 금지).

## 6. 직접 다시 만들기

드라이브 공유가 빠르지만, 직접 만들 수도 있습니다 (README 참고). 걸리는 시간: Last.fm 약 1분, ListenBrainz 다운로드 약 25분 + 추출 약 20분 + 정제 약 50분.
결과가 같은지는 `quality_report.json`의 `fingerprint`(행 수·해시 합)로 비교합니다.
