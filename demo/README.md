# 하모 데모 데이터 묶음

공유 화면(Streamlit Community Cloud)이 돌 수 있도록, 전체 실데이터에서 시연에 필요한 부분만 잘라 낸 작은 묶음(약 4.4MB)입니다.
`scripts/build_demo_bundle.py`로 다시 만들 수 있고, 수치는 `data/manifest.json`에 있습니다. 결정 기록: DS01.

| 파일 | 내용 |
| --- | --- |
| `listenbrainz/catalog.parquet` | 길이 정보가 있는 곡 중 청취자 수 상위 40,000곡 (아티스트당 최대 15곡, 아티스트 12,278명) |
| `listenbrainz/artist_prior.parquet` | 위 아티스트의 지속률 S_a (시연용 `full_all_labeled_*` 버전) |
| `w3/artist_tag_vectors.parquet`, `w3/tag_vocab.parquet` | 위 아티스트의 태그 벡터와 전체 태그 어휘 |
| `listenbrainz/profiles.parquet`, `user_known_items.parquet`, `user_stats.parquet` | 시연 페르소나 3명(기록 많음/보통/적음)의 취향·들은 곡·통계 |

- 페르소나의 `user_id`는 가명(`demo_<해시>`)입니다. 원래 ListenBrainz ID나 사용자명은 들어 있지 않습니다.
- 비정상 의심 사용자는 페르소나로 고르지 않았습니다.
- 추천 품질은 전체 데이터보다 후보가 적은 만큼 다를 수 있습니다.

## 출처와 라이선스

- **청취 기록 파생 데이터:** [ListenBrainz](https://listenbrainz.org) 공개 덤프 (2026-12-15), **CC0 1.0**
- **태그·장르와 그로부터 추정한 무드:** [MusicBrainz](https://musicbrainz.org) JSON 덤프 (2026-12-23), MetaBrainz Foundation,
  **[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)**. 이 묶음의 태그 파생 파일(`w3/*`, `catalog.parquet`의
  `tags`·무드 열)도 같은 조건(저작자 표시·비영리·동일조건변경허락)으로만 쓸 수 있습니다.
- 비상업 연구용 PoC입니다. Last.fm-1K 데이터는 이 묶음에 들어 있지 않습니다.
