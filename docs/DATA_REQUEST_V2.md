# 추가 데이터 요청 v2 — W4 키트 v2 (팀 데이터 담당 영우 님께)

파이프라인 감사(1~3.5차)에서 **데이터가 없어 평가하지 못한 항목**을 풀기 위한 요청이다. 이 파일들을 읽는 코드·데이터 계약·실험 러너는
이미 구현돼 있다(`src/hamo/audit/kit_v2.py`, `scripts/run_kit_v2.py`). 파일을 키트 폴더에 넣으면 **검증 → 가능한 실험 자동 실행** 순서로 돈다.
사용법은 [KIT_V2_README.md](KIT_V2_README.md), 감사 전체 요약은 [PIPELINE_AUDIT_SUMMARY.md](PIPELINE_AUDIT_SUMMARY.md).

## 공통 형식

- **키트 v1 과 같은 가명 순서**: 사용자는 `users.parquet` 의 `group,row`, 후보는 `candidates*.parquet` 의 `col`. 원 user_id·사용자명은 필요 없다.
- 기준 시점 `as_of = 2025-01-01` (UTC 날짜, 반열림 `day_utc < as_of`). 정답 창은 W2 정의(신규 발견 후 31~120일 중 2일 이상).
- valid·test 모두 만들어 주되, 비교·선택은 **valid 로만** 한다(test 는 별도 승인 시 1회, 러너가 기본으로 거부).
- 새 파일은 키트의 `SHA256SUMS.txt` 에 추가(목록에 없으면 러너가 거부). 팀 드라이브로 공유, **공개 저장소 금지**(사용자별 정답 포함).
- 열 이름·자료형은 아래 표 그대로(러너의 계약과 같다). "선택" 열은 없어도 된다.

## 요청 목록

| ID | 우선 | 파일 | 필수 열 / 키 | 선택 열 | 산출 방법 | 여는 실험 |
| --- | --- | --- | --- | --- | --- | --- |
| V1 | ★★★ | `candidates_v2.parquet` | `col`(int), `artist_key`(str), `S_a`(float, 미관측이면 NaN), `pop_users`(float), `has_tag_vector`(bool), `s_observed`(bool) | `artist_name`, `prior_status` | 후보 조건을 "S_a observed ∧ 태그 벡터"에서 **둘 다 빼고** 기준 시점 전 청취자 3명 이상 아티스트 전체로 확장. 태그 없으면 P=NaN, S 미관측이면 S_a=NaN (μ 로 채우지 말 것) | 실제 결측 후보 처리(A~F) 정확도, 지속률 미관측 경로, 후보 정책 비교 |
| V1b | ★★★ | `valid_v2.npz`, `valid_v2_P*.npz` (test 도 같은 이름 규칙) | v1 과 같은 키: `S, POP, known_indptr, known_indices, sus_indptr, sus_indices, disc_indptr, disc_indices`, P | | **V1 후보 순서 기준**으로 정답(지속·발견)도 다시 생성 | 위와 같음 |
| V2 | ★★★ | `users_v2.parquet` | v1 열(`group, row, user, n_valid_artist_days, has_profile`) + `coverage_artist_days`(float), `coverage_listens`(float), `n_artists_pre`(int), `top_artist_share_pre`(float), `artist_entropy_pre`(float) | `n_artist_days_total`, `n_listens_pre` | 기준 시점 전 기록에서: 태그 있는 아티스트의 artist-day 비율 / 청취 수 비율, 청취 아티스트 수, 최다 아티스트 비중, 아티스트 분포 엔트로피 | 커버리지 기반 가중치, 사용자 그룹 격차 요인 |
| V3 | ★★ | `valid_P_recent.npz` | `P_30d, P_90d, P_180d, P_hl30, P_hl90, P_hl180` (사용자×후보 float32, 프로필 없으면 NaN 행), `n_30d, n_90d, n_180d` | | `scripts/build_taste_profiles.py` 와 같은 식: 창은 `[as_of−W, as_of)` UTC 날짜의 log1p(청취일 수), 감쇠는 log1p(Σ 2^(−Δ/h)), Δ=as_of−day(≥1). events 에 이 스크립트를 직접 돌려도 됨 | 최근 취향·장기+최근 결합 |
| V4 | ★★ | `valid_omitted_truth.parquet` | `row, n_sus_outside, n_disc_outside, n_outside_no_tag, n_outside_no_S, n_outside_both` | | 사용자별 기준 시점 이후 새 발견·지속 아티스트 중 **v1 후보 밖**인 것의 개수와 사유(사유 개수는 발견 기준). 아티스트 ID 불필요 | 후보군 누락률, 후보 생성과 랭킹 분리 |
| V5 | ★★ | `prior_eval_alpha.parquet` | `artist_key, n_valid, k_sustained, n_eff, k_eff, global_mu, alpha, version`(`eval_train_users_*`) | `as_of` | W2 `run_w2.py` 평가판 prior(train 사용자, cutoff 이전 라벨, 기여 상한)를 **n_eff·k_eff 포함**으로 저장. 시연판 `full_all_labeled_*` 는 평가에 쓸 수 없어 러너가 거부. 가능하면 W2 valid 라벨(가명 사용자, artist_key, y, status)도 | α 50~2000 의 W2 확률(Brier·ECE)과 W4 랭킹을 분리 평가 |
| V6 | ★ | `valid_track_truth.parquet` | `row, track_key, sustained_track`(bool) | `first_day` | 기준 시점 이후 새로 들은 곡이 31~120일에도 2일 이상 들렸는지 | 곡 단위 서비스 평가 (아티스트 정답을 곡 정답으로 바꾸지 않기 위해) |
| V7 | ★ | 평가 시점 이전 태그 | 2025-01 무렵 MusicBrainz 덤프로 만든 `artist_tag_vectors`·`tag_vocab`, 또는 아티스트별 태그 최초 등록일 | | 기준 시점 이전 태그만으로 후보·P 재생성 | 태그 시점 누출(현재 2026-12-23 덤프) 크기 확인 |
| V8 | ★ | 정제 정책 변형 키트 또는 `events.parquet`·`artist_mapping.parquet` | | | (a) 우세 MBID 0.8·0.95·병합 없음 (b) 비정상 의심 제외 (c) 기여 상한 없음 각각의 S_a·P·정답 | 정제 민감도 (`scripts/run_w2_sensitivity.py`) |
| V9 | ★ | W2 pairs 초기 창 피처 | `init_listens_3d, init_days_3d, init_listens_14d, init_days_14d` (7일은 기존) | | events 에서 t0 기준 0~2일 / 0~13일 집계 | 초기 관찰 3/7/14일 비교 |
| V10 | 승인 | `uv sync --extra gbm` | | | lightgbm 은 uv.lock 에 이미 있음. 설치는 환경 변경 — **W2 학습 데이터(pairs/splits)가 오기 전에는 설치하지 않는다** | LR vs LightGBM |

## 받은 뒤 실행

```powershell
.venv\Scripts\python.exe -B scripts\run_kit_v2.py --kit <키트 폴더> --validate-only   # 검증 + 실행 가능 목록
.venv\Scripts\python.exe -B scripts\run_kit_v2.py --kit <키트 폴더>                   # 검증 + valid 실험 전부
```

검증 실패(열 누락, 자료형, 사용자·후보 순서 불일치, 해시 누락·불일치)면 실험을 돌리지 않고 이유를 출력한다.
현재 v1 키트로 `--validate-only` 를 돌리면 X0·X1 은 실행 가능, X2~X8 은 해당 파일 없음으로 BLOCKED 가 나온다(정상).
