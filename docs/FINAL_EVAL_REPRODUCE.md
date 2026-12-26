# 최종 평가(키트 v2) 재현 방법

[FINAL_EVALUATION_REPORT.md](FINAL_EVALUATION_REPORT.md) 의 수치를 다시 계산하는 절차다.

- 키트 v1·v2 는 사용자별 정답이 들어 있어 **팀 드라이브에서만** 받는다. 저장소에는 넣지 않는다.
- 결과는 기본으로 git 에 포함되지 않는 `artifacts/pipeline_audit/final_eval/` 에 저장된다.
- 모든 스크립트는 키트 위치를 실행 인자로 받는다.

## 준비

1. 키트 v1(`hamo_w4_weight_kit_v1`)을 한 폴더에, v2 추가 파일 zip 을 **새 빈 폴더**에 푼다. 두 폴더 모두 읽기 전용으로 쓴다.
2. 환경

```powershell
uv sync --locked
$env:PYTHONDONTWRITEBYTECODE = "1"; $env:OMP_NUM_THREADS = "4"
$KIT = "<키트 v1 폴더>"; $V2 = "<키트 v2 폴더>"
```

`-B` 와 `PYTHONDONTWRITEBYTECODE` 는 키트 폴더에 `__pycache__` 가 생기지 않게 한다.

## 1. 검증

```powershell
.venv\Scripts\python.exe -B scripts\run_kit_v2.py --kit $KIT --v2-dir $V2 --validate-only
.venv\Scripts\python.exe -B scripts\final_eval\check_data.py --kit $KIT --v2-dir $V2       # 사용자 순서·후보 매핑·NaN vs 0·정답 정의
```

기대 결과:
- SHA256 이 v1 15/15, v2 27/27 일치한다.
- X0~X7 이 RUNNABLE, X8 이 BLOCKED(곡 단위 정답 없음)로 나온다.

## 2. 실험 (valid 만)

```powershell
$O = "artifacts\pipeline_audit\final_eval"
.venv\Scripts\python.exe -B scripts\run_kit_v2.py --kit $KIT --v2-dir $V2 --out-root $O\runner --run-id valid_v1space --only X0_integrity X1_v1_baseline X2_coverage_weights X4_recent_taste X5_candidate_omission X7_alpha_expansion
.venv\Scripts\python.exe -B scripts\run_kit_v2.py --kit $KIT --v2-dir $V2 --out-root $O\runner --run-id valid_v2space --only X3_missing_policy_real X6_candidate_generation
.venv\Scripts\python.exe -B scripts\final_eval\extra_eval.py    --kit $KIT --v2-dir $V2      # 같은 정답·같은 사용자 비교 (약 8분, 설정별 저장·재실행 시 건너뜀)
.venv\Scripts\python.exe -B scripts\final_eval\w2_alpha_eval.py --v2-dir $V2                 # α 의 W2 확률 성능
.venv\Scripts\python.exe -B scripts\final_eval\cv_combo.py      --kit $KIT --v2-dir $V2      # 통합 효과 held-out
.venv\Scripts\python.exe -B scripts\final_eval\analyze.py       --kit $KIT --v2-dir $V2      # 비교표·bootstrap·F 비율 CV
.venv\Scripts\python.exe -B scripts\final_eval\group_boot.py    --kit $KIT --v2-dir $V2      # 사용자 그룹별
.venv\Scripts\python.exe -B scripts\final_eval\final_compare.py --kit $KIT --v2-dir $V2      # 후보 누락 vs 랭킹, 신규 발견 지표 분리
```

다른 폴더에 쓰려면 각 스크립트에 `--out-dir <폴더>` 를 준다.
이 방법으로 다시 계산한 결과가 보고서 값과 같음을 확인했다:
- 데이터 검사, α 평가, 통합 CV, F 비율 CV
- 핵심 설정 4개(인기순·기존 W4·현재 서비스·채택)
- 그룹 bootstrap, 최종 비교(valid)

| 스크립트 | 내용 |
| --- | --- |
| `check_data.py` | 러너 계약과 별도의 독립 데이터 검사 |
| `extra_eval.py` | 후보 정책(D0~D3)·결측 정책(A~F, F 상한 배율 m)·발견 예약·통합 설정을 v2 정답·같은 사용자로 평가. K=6/10/20/50, 결측·미관측 노출, 카탈로그 커버리지 |
| `w2_alpha_eval.py` | α 50~2000 의 Brier·ECE·AUC, 사용자 bootstrap, 5-fold 선택 |
| `cv_combo.py` | 최근 취향 × α × 신뢰도 가중치 조합을 train fold 에서 고르고 held-out 평가 |
| `analyze.py` | `compare_table.csv`, 기준선 대비 bootstrap, F 비율 CV, 그룹표 |
| `group_boot.py` | 기록량·커버리지 그룹별 bootstrap |
| `final_compare.py` | 전체 정답 기준 후보 누락률 vs 후보 안 회수율, 신규성·취향 적합·지속성 분리 |

공통 설정: 사용자 paired bootstrap 5,000회, seed 42. 사용자 5-fold CV, seed 42. 정규화 pct_n(오프라인 W4 와 같음).

## 3. test — 다시 계산하지 않는다

- 공개 test 는 [final_eval/SELECTION_MANIFEST.json](final_eval/SELECTION_MANIFEST.json) 으로 고정한 설정 4개만 **1회** 계산했다.
  결과 집계: [final_eval/test_once/](final_eval/test_once/), manifest SHA256 은 `TEST_RUN.json` 에 있다.
- `extra_eval.py --group test --selection-manifest <manifest>` 는 manifest 의 출력 폴더가 이미 있으면 실행을 거부한다.
- 키트 v2 의 test 는 기존 공개 test 와 같은 사용자라 독립 평가 집합이 아니다.
- 새 독립 test 가 생기면 manifest 를 그대로 두고 새 출력 폴더로 1회만 평가한다. 결과로 설정을 바꾸지 않는다.

## 4. 공유 집계 파일 (`docs/final_eval/`, 사용자별 값 없음)

- `SELECTION_MANIFEST.json`: 선택 고정. 원본 그대로이며 해시가 TEST_RUN.json 과 같다.
- `EXPERIMENT_STATUS.json`: 실험별 상태·입력 해시(로컬 경로는 지움).
- `compare_table.csv`: valid 설정별 지표.
- `final_compare.json`, `final_compare_decomp.csv`, `final_compare_discovery.csv`: valid·test 비교, 후보 누락 분리, 신규 발견 지표.
- `test_once/*.json`: test 1회 집계.

## 5. 서비스 확인

```powershell
uv run --locked pytest -q                                            # 448 passed / 1 skipped (review/pipeline-audit)
.venv\Scripts\python.exe -B scripts\run_service_smoke.py default     # 정상 36 / 미충족 6
```

`configs/agent.yaml` 의 `ranking.missing_cap_scale` 을 1.0 으로 바꾸면 최종 평가 이전(3.5차) 동작이다.
