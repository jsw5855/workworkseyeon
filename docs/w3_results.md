# W3 결과: 태그·무드·곡 카탈로그 (1차, PROPOSED)

모든 수치는 [results/w3_results.json](results/w3_results.json) 에서 왔다. 재현: README 의 "W3 실행".
태그·장르 출처: MusicBrainz (JSON 덤프 20261223-001001), **CC BY-NC-SA 3.0**. 이 데이터로 만든 파일은 git 에 넣지 않는다.

## 1. 한 줄 요약

ListenBrainz 청취의 **64%**, Last.fm-1K 청취의 **86%** 가 MusicBrainz 태그가 있는 아티스트에서 나온다.
시연용 카탈로그는 133만 곡이고, 그중 **길이·무드·S_a 가 모두 있는 곡이 약 47만 곡(아티스트 1.4만 명)** 이다.
무드는 태그 사전으로 만든 대리지표라 "곡의 실제 분위기"가 아니라 "아티스트 장르의 일반적인 분위기"다.

## 2. 매칭 (결정 T02)

| 매칭 상태 | 뜻 | LB 청취 비중 | LB 태그 있는 아티스트 |
| --- | --- | --- | --- |
| mbid | `mb:` 키, MBID 로 바로 연결 | 63.8% | 27,819 |
| name_unique | `nm:` 키, MusicBrainz 에 같은 이름이 1명뿐 | 14.1% | 70,900 |
| name_ambiguous | 같은 이름이 여러 명 → 붙이지 않음 | 6.6% | 0 |
| name_not_found | MusicBrainz 에 없음 | 15.5% | 0 |
| mbid_not_found | 덤프에 없는 MBID (병합된 옛 ID 추정) | 0.03% | 0 |

- 태그가 있는 아티스트 비율 기준 청취 커버리지: **LB 64.3%, LFM 86.3%**.
- `name_unique` 는 이름이 같은 다른 사람일 위험이 남아 있다. 시연 페르소나에 쓰일 상위 아티스트는 눈으로 확인할 것.
- 태그는 대부분 장르다(행의 71% 가 MusicBrainz 큐레이션 장르). 아티스트당 태그 수 중앙값은 2개로 적다.

## 3. 태그 벡터 (결정 T04)

- 태그 있는 아티스트 124,666명, 서로 다른 태그 21,640개 → df ≥ 5 어휘 **3,550개**, 벡터가 있는 아티스트 122,748명.
- 형식: `w3/artist_tag_vectors.parquet` (artist_key, tag, weight, version), 아티스트별 L2 = 1. 사용자 취향 벡터(W4)는 사용자 청취 가중 평균 → 코사인.

## 4. 무드 추정 (결정 T03)

- 사전 `configs/mood_lexicon.yaml`: 태그 250개. 국가·연대·직업 태그는 넣지 않았다.
- 무드가 추정된 아티스트 98,572명. 사전 매칭 비율(confidence) 중앙값 0.86.
- 분포(p10 / p50 / p90): valence 0.23 / 0.51 / 0.68, energy 0.40 / 0.70 / 0.90, acousticness 0.05 / 0.23 / 0.85.
  energy 가 높은 쪽으로 몰려 있다(rock·pop·hip hop 비중). 무드 필터는 절대값보다 **분위수 기준**이 안전하다.

| 아티스트 | 상위 태그 | valence | energy | acousticness |
| --- | --- | --- | --- | --- |
| Radiohead | alternative rock, art rock, rock | 0.46 | 0.64 | 0.25 |
| BTS | k-pop, pop, dance | 0.71 | 0.74 | 0.15 |
| Taylor Swift | pop, country, country pop | 0.62 | 0.54 | 0.50 |
| Billie Eilish | electropop, alternative pop, pop | 0.57 | 0.56 | 0.29 |
| Slowdive | shoegaze, dream pop, ambient pop | 0.42 | 0.50 | 0.26 |
| Norah Jones | vocal jazz, jazz, singer-songwriter | 0.58 | 0.41 | 0.70 |

필터 예시 (길이·무드·S_a 가 있는 곡 기준, 아티스트 예):
- 잔잔 (energy < 0.35): 664명 — Jim Croce, Nick Drake, Liana Flores, Mariya Takeuchi
- 밝고 신남 (valence > 0.65, energy > 0.7): 798명 — Daft Punk, Kylie Minogue, Katy Perry
- 어쿠스틱 (acousticness > 0.7): 1,209명 — Laufey, Johnny Cash, Louis Armstrong
- 어두움 (valence < 0.3): 1,007명 — Deftones, Slipknot, Rammstein

**한계**: 같은 아티스트의 곡은 모두 같은 무드다(발라드와 댄스곡을 구분 못 함). Billie Eilish 처럼 곡마다 분위기 차이가 큰 아티스트는 부정확하다. 설명 문구에서 "장르 기반 추정"이라고 밝힌다.

### 무드 검수 방법 (팀)
1. `configs/mood_lexicon.yaml` 에서 값이 이상한 태그를 고친다(사람 판단).
2. `uv run python scripts/build_catalog.py build` 를 다시 돌린다(약 3분).
3. 위 필터 예시가 상식에 맞는지 확인하고 version 을 올린다.

## 5. 곡 카탈로그 (결정 CA01)

| 항목 | 값 |
| --- | --- |
| 곡 수 (비정상 의심 제외 청취자 3명 이상) | 1,332,990 |
| 길이 있음 | 923,260 (no_duration 216,242 / 기록 부족 173,369 / 불일치 20,119) |
| 태그 있음 / 무드 있음 | 879,356 / 830,208 |
| 길이 + 태그 | 590,410 곡, 아티스트 38,662 |
| 길이 + 태그 + S_a observed | 491,195 곡 |
| 곡 길이 중앙값 | 207초 |

- 파일: `data/processed/listenbrainz/catalog.parquet` (파일 계약 `catalog` 통과).
- 길이가 null 인 곡은 플레이리스트 후보에서 빠진다(평균 대체 금지, §3.6).

## 6. 다음에 할 것

- **W4**: 사용자 취향 벡터(청취 가중 태그 평균)와 P 계산, w = n/(n+k) 의 k 후보(n_u 분위수).
- **에이전트 연결**: `recommend/data.py` 의 `ParquetDataSource` 가 이 파일들을 읽도록 경로를 맞춘다.
- **P1**: Last.fm API 무드 태그로 "sad/chill" 같은 무드 태그 보강(API 키 필요), name_unique 상위 아티스트 수기 검수.
