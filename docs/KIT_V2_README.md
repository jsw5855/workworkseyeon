# W4 실험 키트 v2 — 파일 넣는 곳, 실행 방법, 검증 규칙

키트 v1(`hamo_w4_weight_kit_v1`, 팀 드라이브 공유 폴더) 위에 2차 `DATA_REQUEST.md` 의 R1~R5·R9 파일을 더해
3차 실험을 돌리기 위한 안내다. 코드: `src/hamo/audit/kit_v2.py`(계약·검증·로더), `scripts/run_kit_v2.py`(실험).

> 키트와 v2 파일은 **팀 내부용**이다(사용자별 정답 포함). 저장소·공개 링크에 올리지 않는다. 출력도 git 제외 위치
> (`artifacts/pipeline_audit/phase3/kit_v2/`)에 집계만 저장한다.

## 1. 파일 넣는 곳

기본은 **키트 v1 폴더 안에 그대로** 넣는다(키트 위치: `--kit` > 환경변수 `HAMO_W4_KIT` > 홈 폴더의 `Desktop/drive-download-20261225T170706Z-1-001`).
별도 폴더에 두려면 `--v2-dir <폴더>` 를 준다. 어느 쪽이든 **그 폴더의 `SHA256SUMS.txt` 에 v2 파일 해시를 함께 적어야 한다**
(`<sha256>␠␠<파일명>` 한 줄씩, v1 과 같은 형식).

모든 파일은 키트와 **같은 가명 순서**를 쓴다: 사용자 = `users.parquet` 의 `(group, row)`, 후보 = `candidates(_v2).parquet` 의 `col`.
원 user_id·사용자명은 넣지 않는다.

| 요청 | 파일 | 내용 (열 / 키: 형식) |
| --- | --- | --- |
| R1 | `candidates_v2.parquet` | `col`:int (0..N-1 연속), `artist_key`:str (유일), `S_a`:float (S 미관측이면 NaN), `pop_users`:float, `has_tag_vector`:bool, `s_observed`:bool. v1 후보 5,700개를 모두 포함해야 하고 그 행은 `has_tag_vector=s_observed=True` |
| R1 | `valid_v2.npz` + `valid_v2_P1.npz`… | v1 `valid.npz` 와 같은 키(`S`, `POP`, `known_*`, `sus_*`, `disc_*`, CSR)를 **v2 후보 열 기준**으로. 정답도 v2 후보 기준으로 다시 생성. `P`(사용자×후보)는 행 기준으로 나눠도 됨. 태그 없는 후보 열은 P=NaN |
| R2 | `users_v2.parquet` | v1 열(`group,row,user,n_valid_artist_days,has_profile`) + `coverage_artist_days`, `coverage_listens`, `top_artist_share_pre`(float, 0~1, 없으면 NaN), `n_artists_pre`(int), `artist_entropy_pre`(float ≥0). v1 과 같은 row 에 같은 user |
| R3 | `prior_eval_alpha.parquet` | `artist_key, n_valid, k_sustained, n_eff, k_eff, global_mu, alpha, version` (평가판 `eval_train_users_cap0.99`, n_eff·k_eff 포함). `global_mu`·`alpha`·`version` 은 한 값 |
| R4 | `valid_omitted_truth.parquet` | `row, n_sus_outside, n_disc_outside, n_outside_no_tag, n_outside_no_S, n_outside_both` (모두 정수, 개수만). 사유 개수는 **새 발견 전체(n_disc_outside)** 기준으로 해석하며 합이 n_disc_outside 를 넘으면 안 됨. 없는 row 는 0 으로 본다 |
| R5 | `valid_P_recent.npz` | `P_30d, P_90d, P_180d, P_hl30, P_hl90, P_hl180`(float, 사용자×후보; v1 후보 또는 v2 후보 기준) + `n_30d, n_90d, n_180d`(사용자별 ≥0). 일부 키만 있어도 그 변형만 돈다. 최근 기록이 없는 칸은 NaN |
| R9 | `valid_track_truth.parquet` (선택) | `row`:int, `track_key`:str, `sustained_track`:bool. **곡 키만** (아티스트 키를 넣지 말 것 — `mb:` 형식이 대부분이면 오류) |

`valid` 대신 `test` 이름의 파일(`test_v2.npz` 등)도 같은 형식이지만 기본 실행에서는 읽지 않는다(§4).

## 2. 실행

```powershell
$env:PYTHONDONTWRITEBYTECODE=1; $env:OMP_NUM_THREADS=4
.venv\Scripts\python.exe -B scripts/run_kit_v2.py --validate-only        # 검증 + 실행 가능 목록만
.venv\Scripts\python.exe -B scripts/run_kit_v2.py                        # 검증 + 가능한 실험 전부 (valid)
.venv\Scripts\python.exe -B scripts/run_kit_v2.py --v2-dir D:\kit_v2     # v2 파일이 다른 폴더일 때
.venv\Scripts\python.exe -B scripts/run_kit_v2.py --only X4_recent_taste X5_candidate_omission
.venv\Scripts\python.exe -B scripts/run_kit_v2.py --run-id my_run        # 출력 폴더 이름 고정
```

`-B`(바이트코드 없음)로 실행해야 키트 폴더에 `__pycache__` 가 생기지 않는다. 키트 폴더는 읽기만 한다.

출력: `artifacts/pipeline_audit/phase3/kit_v2/<run_id>/`
- `validation.json` — 파일별 존재·해시·계약 오류·경고, 실험별 실행 가능 여부
- `status.json` — 실험별 상태(DONE / PARTIAL / BLOCKED / FAILED), 입력 해시, git HEAD, bootstrap·CV 설정
- `X*.json`, `X*.csv` — 실험 결과(집계만)
- `OUTPUT_SHA256SUMS.txt` — 출력 파일 해시. `LATEST` 에 마지막 run_id

## 3. 실험과 필요한 파일

| 실험 | 필요 | 하는 일 |
| --- | --- | --- |
| X0_integrity | v1 | v1·v2 SHA256, 계약 검증 결과 |
| X1_v1_baseline | v1 | 인기순·S_only·고정 w=0.5 (K=10/20/50). README 기준값(지속 NDCG@50 = 0.0477) 재현 확인 |
| X2_coverage_weights | R2 | `hamo.recommend.confidence.confidence_weight_array` 로 n / coverage / n×coverage 기반 w (k·w_max 격자). 사용자 5-fold CV 로 고른 held-out 값 vs w=0.5, agent.yaml 기본 confidence 설정 vs w=0.5, coverage 구간별 성능 |
| X3_missing_policy_real | R1 | 태그 없는 **실제** 후보에 `hamo.recommend.missing.apply_missing_policy` 6개 정책(s_only, neutral, rescale, interleave, impute, cap_share). 지속/발견 NDCG·Recall, 결측 노출비, 결측 정답 회수율, s_only 대비 bootstrap |
| X4_recent_taste | R5 | 최근 P 로 교체/혼합(λ=0.25/0.5/0.75) vs 전체 P (w=0.5). 5-fold CV 선택 + 변형별 bootstrap |
| X5_candidate_omission | v1 (+R4) | 후보 생성 vs 랭킹 분리(`hamo.audit.candidate_eval`). v1 만으로는 **후보 안 oracle recall 이 정의상 1** 이라는 사실만 보고. R4 가 있으면 후보 밖 정답 수·사유(no_tag/no_S/both/other), 후보 밖까지 포함한 recall@K |
| X6_candidate_generation | R1 | 기존 후보 조건(태그 ∧ S 관측) vs 새 조건(S 관측 전체), 같은 v2 정답에서 후보 단계 포함률·랭킹 지표, new vs old bootstrap |
| X7_alpha_expansion | R3 | `hamo.models.prior.w4_s_vector` 로 α = 파일 α, 200, 500, 1000, 2000 의 S 를 다시 만들어 S_only·w=0.5 랭킹. 파일 α 에서 키트 S_a 재현 확인, CV 선택 + bootstrap |
| X8_track_truth | R9 | 계약만 확인. 키트 점수는 아티스트 단위라 곡 단위 평가는 BLOCKED (곡 단위는 `hamo.audit.service_eval` 의 `TrackTruth` 로 서비스 경로에서만) |

공통 규칙: 비교는 사용자 paired bootstrap **5,000회, seed 42**. 조정 값이 있는 실험(X2, X4, X7)은 **사용자 5-fold CV(seed 42)** 의
held-out 결과만 근거로 쓰고 격자 최댓값은 참고용이다. 아티스트 단위 정답을 곡 단위로 바꾸지 않는다.

## 4. 검증 동작

- **해시**: v1 파일은 키트 `SHA256SUMS.txt` 로 확인하고, 하나라도 다르면 모든 실험이 BLOCKED.
  v2 파일은 해시가 다르면 그 파일 무효. `SHA256SUMS.txt` 에 없는 v2 파일도 기본은 무효("검증 안 됨")이며,
  `--allow-unhashed` 를 주면 경고만 하고 쓴다.
- **계약**: 열 누락, dtype 종류(int/float/bool/str), 값 범위(coverage 0~1, 음수 개수, k_eff ≤ n_eff 등),
  순서(`users_v2` 의 row 별 user·n·has_profile 이 v1 과 같아야 함, `col` 0..N-1 연속), shape(사용자 수 × 후보 수),
  CSR 무결성, 지속 ⊂ 발견, 태그 없는 후보 열에 P 값이 있으면 오류. 정렬만 다르면 경고 후 로더가 정렬한다.
- 무효·누락 파일에 의존하는 실험은 `BLOCKED` 와 이유를 남기고 다음 실험으로 넘어간다. 값을 지어내 채우지 않는다.
- 선택 모듈(`hamo.recommend.confidence`, `hamo.recommend.missing`, `hamo.models.prior`)이 없으면 그 부분만 BLOCKED.

## 5. test 그룹

**기본 실행은 test 를 읽지 않는다.** test 평가는 valid 결과로 선택을 고정한 뒤 한 번만 한다:

```powershell
.venv\Scripts\python.exe -B scripts/run_kit_v2.py --allow-test --selection-manifest selection.json
```

`selection.json` 예: `{"selected": {"X4_recent_taste": "P_hl90|blend0.25", "X7_alpha_expansion": "500"}}` (설정 이름은 valid 출력 CSV 의 이름).
두 인자가 함께 있어야 하며(하나만 주면 거부), 선택된 조정 실험의 그 설정과 기준선만 계산한다. 같은 manifest(해시)로 계산한 test run 이 출력 폴더에 이미 있거나 같은 run_id 폴더가 있으면 거부한다.
manifest 해시는 `status.json` 에 남는다.

## 6. 현재 상태 (v1 키트만 있을 때)

v1 만 있으면 X0·X1 은 DONE, X5 는 PARTIAL(후보 안 oracle = 1 만 보고), 나머지(X2·X3·X4·X6·X7·X8)는 BLOCKED 로 끝난다.
`tests/test_kit_v2.py` 가 작은 합성 키트(tmp_path)로 모든 실험 경로와 검증 실패(스키마·순서·해시·R4 계약)를 확인한다.

## 7. 데모 정책 비교 (참고)

키트가 아닌 데모 묶음(`demo/data`)에서 실제 서비스 경로로 정책을 비교하는 스크립트는 `scripts/run_phase3_compare.py` 다
(출력 `artifacts/pipeline_audit/phase3/results/`). 데모에는 미래 정답이 없어 구조 지표만 낸다.
