# HAMO 감사·개선 최종 요약 (1~4.5차 + 키트 v2 최종 평가, 2026-12-26)

팀 공유용 첫 문서다. 모든 결정은 팀 검토를 거친 **PROPOSED → 채택** 상태이며 `main` 에는 아직 병합하지 않았다.
통합 브랜치: `review/agent-e2e` (← `review/pipeline-audit` 병합).

| 문서 | 내용 |
| --- | --- |
| [PIPELINE_AUDIT_SUMMARY.md](PIPELINE_AUDIT_SUMMARY.md) | 1~3.5차 추천 파이프라인 감사·개선 |
| [AGENT_E2E_AUDIT_SUMMARY.md](AGENT_E2E_AUDIT_SUMMARY.md) | 4~4.5차 AI 비서 전체 흐름(멀티턴·피드백·기억·LLM·앱) |
| [FINAL_EVALUATION_REPORT.md](FINAL_EVALUATION_REPORT.md) | 키트 v2 실데이터 최종 평가 |
| [FINAL_POLICY_PROPOSAL.md](FINAL_POLICY_PROPOSAL.md) | 채택 정책·미채택 사유·되돌리기 |
| [FINAL_EVAL_REPRODUCE.md](FINAL_EVAL_REPRODUCE.md) · [AGENT_E2E_REPRODUCE.md](AGENT_E2E_REPRODUCE.md) | 재현 절차 |
| [CHANGELOG.md](../CHANGELOG.md) | 변경 이력 |

## 1. 무엇을 했나

| 단계 | 핵심 |
| --- | --- |
| 1차 | W4 재현(valid 64개 값 일치), 고정 w=0.5 가 시험 범위 최선, 인기순과 유의한 차이 없음. 랭커 안전장치·공통 정규화 |
| 2차 | 구조 결함 발견 — 태그 없는 곡 과다 노출, 프로필 없는 사용자 후보 풀 절반, 같은 아티스트 곡 점수 동일, 태그 시점 누출 가능성 |
| 3·3.5차 | 후보 풀 채움, 결측 정책 A~F, 동점 처리, 추천 목적 5종, 장르 추천(카탈로그 태그만), 조건 우선순위, 미충족 안내 |
| 4차 | 멀티턴 조건 유지·되묻기, 피드백 범위, 기억 CRUD·격리·손상 처리, LLM 장애 폴백(MOCK), 앱 UI(AppTest) |
| 4.5차 | 긍정 피드백의 실제 랭킹 반영(제한적 재랭킹, 점수 불변), 기억 저장 동시성 결함 재현·수정 |
| 최종 평가 | 키트 v2 실데이터로 미뤘던 실험 실행 → `ranking.missing_cap_scale: 0.25` 채택, 나머지 기존 유지 |

## 2. 최종 기본 서비스 정책 (`configs/agent.yaml`)

| 영역 | 설정 | 근거 |
| --- | --- | --- |
| 개인 취향 가중치 | fixed w=0.5 | 가변·신뢰도·커버리지 가중치 모두 held-out 개선 없음 |
| 태그 없는 곡 | `missing_p_policy: cap_share` + **`missing_cap_scale: 0.25`** | 현재 서비스(1.0) 대비 지속 NDCG@50 valid +0.0021, 공개 test +0.0018. 숨기지 않음 |
| 지속률 수축 α | 100 | W2 확률 보정 최적 |
| 최근 취향·커버리지 가중치 | 비활성 | 개선 없음 |
| 후보 생성 | `pool_policy: fill`, 지속률 미관측 예약 0 | 단순 확대는 정확도 하락·비용 증가 |
| 동점 처리 | popularity | 결정적 정렬 |
| 긍정 선호 | 이번 대화 0.5 / 장기 0.3 최소 비율 재랭킹 | **잠정 운영 값**(최적화 안 함) |
| 신규 발견 목표 | 취향에 맞고 아직 접하지 않은 음악 중 재청취 지속성이 기대되는 음악 | 평가 주 지표 = 지속 정답·취향 적합성. 새 후보 생성 모델은 개발하지 않음 |

## 3. 통합 테스트 결과 (`review/agent-e2e` 통합 커밋 기준)

| 검증 | 결과 |
| --- | --- |
| 전체 pytest | **736 passed / 1 skipped** (에이전트 717 + 결측 상한 19). 기존 테스트 수정 없음 |
| 210턴 서비스 시나리오 | 210/210 기대 일치, crash 0. 결과 분포(정상 127·미충족 37·정보 30·되묻기 13·실패 3)는 통합 전과 같음. 사용자·탭 격리 통과. 제외 위반·중복·카탈로그 밖·설명 불일치 0 |
| 긍정·부정 피드백 | 긍정 피드백 13상태 검사 15개 항목 모두 통과(저장 후 랭킹 변화 8/8, 삭제 후 원래 추천, 명시 요청 우선 등) |
| 멀티턴·기억·격리 | 관련 테스트 전부 통과(멀티턴 33, 기억 45, 동시성 7, 전체 흐름 19 등) |
| 결측 노출 상한 | 실제 서비스 trace 에서 cap_scale 0.25 적용. 상위 10 의 태그 없는 곡: 기존 규칙 56% → 1.3% (후보의 4.6%) |
| 단발 42개 요청 | 37개 동일, **5개 변경 = 모두 예상된 변경**: 태그 없는 곡이 빠지고 태그 있는 곡으로 대체, 상태 동일. 같은 코드에서 scale 만 1.0 으로 바꾸면 42/42 이전 기준선과 동일 → 의도하지 않은 회귀 0 |
| 서비스 smoke (pipeline-audit) | 정상 36 / 미충족 6 유지, 플레이리스트의 태그 없는 곡 3.6% → 0.8% |

## 4. 검증된 성과

- 서비스 결함 수정
  - 프로필 없는 사용자 후보 절반 문제, 태그 없는 곡 과다 노출(실데이터로 확인).
  - "10분 더 길게" 버그, 손상 데이터·후보 0곡 처리.
  - 기억 갱신 손실(동시 저장), LLM 기억 삭제·태그 주입 차단(MOCK).
- AI 비서
  - 멀티턴 조건 유지와 되묻기, 피드백 범위(곡 하나로 장르를 추론하지 않음).
  - 기억 저장·삭제·격리, 긍정 피드백의 실제 랭킹 반영.
- 추천 정책: 결측 노출 상한 0.25 가 현재 서비스보다 낫다(valid·test·사용자 그룹 모두 CI 가 0 을 포함하지 않음).
- 단발 요청의 추천은 에이전트 개선 전후로 같다. 결측 정책 변경분만 예상대로 바뀐다.

## 5. 검증되지 않은 것

- **채택 정책이 기존 W4(태그 없는 후보 제외)를 능가한다는 것.** 지속 valid −0.0007(유의) / test −0.0003(0 포함), 발견은 기존 W4 가 높다.
- **곡 단위 정확도.** 모든 실데이터 평가는 아티스트 단위다(곡 단위 정답 V6 없음).
- **태그 시점 누출 크기.** 태그 덤프가 평가 기준 시점 이후다(V7 없음). P 를 쓰는 비교는 탐색적이다.
- **실제 Claude(LLM) 경로.** API 키가 없어 실제 호출 0회다. 해석·설명은 규칙 경로와 MOCK 으로만 검증했다.
- **실제 브라우저 화면.** AppTest 와 로컬 서버 기동만 확인했다(수동 절차: AGENT_E2E_REPRODUCE.md §2).
- **여러 프로세스 동시 저장.** 기억 잠금은 단일 프로세스 범위다.
- 긍정 선호 비율(0.5/0.3)과 상황 무드 값은 최적화하지 않은 잠정 값이다.
- test 는 기존 공개 test 의 재사용이다(독립 평가 아님).

## 6. 후보 생성·데이터의 한계

- 실제 정답의 **77.5%(지속)·81.5%(발견)** 가 기존 후보 밖에 있다. 현재 후보 기준으로도 74.7%·79.1% 다.
  밖에 있는 아티스트는 취향 태그·지속률 근거가 없어 후보를 넓혀도 찾지 못한다. 곡·아티스트 메타데이터나 협업 신호 같은 **새 신호**가 필요하다.
- 추천 후보는 지속률이 관측된 인기 아티스트(전체의 3%)뿐이라 롱테일 노출은 0 이다.
- 남은 데이터 요청: V6 곡 단위 정답, V7 기준 시점 이전 태그, V8 정제 변형, V9 초기 3·14일 피처, V10 W2 학습 데이터 + LightGBM 설치 승인.

## 7. 실행·복구·재현

```powershell
uv sync --locked
uv run --locked pytest -q                                                   # 736 passed / 1 skipped
.venv\Scripts\python.exe -B -m streamlit run app\hamo_app.py                # 앱 (HAMO_RUNS_DIR 로 기록 위치 지정 가능)
.venv\Scripts\python.exe -B scripts\run_service_smoke.py default            # 서비스 smoke
.venv\Scripts\python.exe -B scripts\run_agent_scenarios.py --out <폴더>     # 210턴 시나리오
.venv\Scripts\python.exe -B scripts\run_agent_e2e_eval.py --label <이름>    # 단발 42개 비교 (기준선: AGENT_E2E_REPRODUCE.md)
.venv\Scripts\python.exe -B scripts\run_positive_feedback_check.py          # 긍정 피드백 전후
```

키트 v2 실데이터 평가 재현: [FINAL_EVAL_REPRODUCE.md](FINAL_EVAL_REPRODUCE.md).
test 는 다시 계산하지 않는다. 고정 manifest 와 1회 결과는 [final_eval/](final_eval/) 에 있다.

복구 (`configs/agent.yaml`):

| 되돌릴 것 | 설정 |
| --- | --- |
| 결측 상한 (최종 평가 이전) | `ranking.missing_cap_scale: 1.0` |
| 3차 이전 추천 정책 | `pool_policy: legacy`, `missing_p_policy: s_only`, `tie_break: track_key` (PIPELINE_AUDIT_SUMMARY §9) |
| 긍정 선호 재랭킹 끄기 | `preferences.session_share: 0`, `persistent_share: 0`, `apply_persistent_to: []` |
| 상황 무드·수면 키워드 | `context_moods`·`mood_words` 항목 삭제 (AGENT_E2E_AUDIT_SUMMARY §13) |
