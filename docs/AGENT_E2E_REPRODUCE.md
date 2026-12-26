# HAMO AI 비서 E2E 검증 재현 절차 (4차·4.5차)

팀원이 같은 검증을 다시 돌리기 위한 절차다. 결과 요약은 [AGENT_E2E_AUDIT_SUMMARY.md](AGENT_E2E_AUDIT_SUMMARY.md).
모든 러너는 공개 데모 묶음(`demo/data`, 저장소 포함)과 합성 fixture 만 쓴다. 실제 LLM API 를 호출하지 않는다(LLM 꺼짐 또는 MOCK).
기억·trace 는 임시 폴더에 쓰고, 결과는 `artifacts/`(git 에 올리지 않음)에 저장된다. 출력에는 사용자 id 대신 별칭(@sparse/@normal/@rich)을 쓴다.

## 0. 준비

```powershell
uv sync --locked                          # 또는 기존 .venv 사용 (uv 가 없으면 아래 명령의 python 을 .venv\Scripts\python.exe 로)
$env:PYTHONDONTWRITEBYTECODE = "1"
```

## 1. 자동 검증

| 목적 | 명령 | 기대 결과 | 검증 수준 |
| --- | --- | --- | --- |
| 전체 테스트 | `uv run --locked pytest -q` | 717 passed / 1 skipped | SYNTH + REAL_DEMO + MOCK_LLM + AppTest |
| 긍정 피드백 전후 (13상태) | `.venv\Scripts\python.exe -B scripts\run_positive_feedback_check.py` | `positive_feedback_summary.json` 의 checks 가 모두 기대값(아래) | REAL_DEMO + SYNTH |
| 서비스 시나리오 210턴 | `.venv\Scripts\python.exe -B scripts\run_agent_scenarios.py` | 210/210 기대 일치, crash 0 | REAL_DEMO + SYNTH + MOCK_LLM |
| 단발 요청 추천 보존 (42개) | `.venv\Scripts\python.exe -B scripts\run_agent_e2e_eval.py --label X` | 곡 목록 42/42 기준과 동일 | REAL_DEMO |

긍정 피드백 checks 기대값: after_save_changes_ranking = n_after_save(8), raw_PS_unchanged_all = true, R_unchanged_genre_states = true,
R_changed_states = ["6_opposite"](제외로 후보가 빠질 때만), temporary_not_saved·temporary_new_session_identical·repeat_equal_share·
full_delete_identical·full_delete_cache_identical·save_delete_twice_identical·conflict_identical_to_no_memory·conflict_skipped_explicit·
partial_delete_genre_removed_artist_kept = true, opposite_jazz_in_playlist_max = 0. 수치(노출 비율·Jaccard)는 선호 노출이지 정확도가 아니다.

### 기준선 만들기 (시나리오·단발 비교용, 한 번만)

기준선 파일은 `artifacts/agent_e2e/baseline/` 에 있어야 한다(git 에 없음). 기준 커밋 `5fa4eb4` 코드로 만든다.

```powershell
$base = "$env:TEMP\hamo_base_5fa4eb4"; New-Item -ItemType Directory -Force $base | Out-Null
git archive --format=zip -o "$base.zip" 5fa4eb4 src configs scripts demo; Expand-Archive "$base.zip" -DestinationPath $base; Remove-Item "$base.zip"
# ① 결정적 열·지연 기준선: 기준 코드(+같은 데모 묶음)로 서비스 smoke 실행 → 결과를 baseline 이름으로 복사
.venv\Scripts\python.exe -B "$base\scripts\run_service_smoke.py" default
New-Item -ItemType Directory -Force artifacts\agent_e2e\baseline | Out-Null
Copy-Item "$base\artifacts\pipeline_audit\phase3\results\smoke_f2_default.csv"  artifacts\agent_e2e\baseline\service_smoke_default_base.csv
Copy-Item "$base\artifacts\pipeline_audit\phase3\results\smoke_f2_default.json" artifacts\agent_e2e\baseline\service_smoke_default_base.json
# ② 곡 목록 기준선
.venv\Scripts\python.exe -B scripts\run_agent_e2e_eval.py --code-root $base --label base_5fa4eb4
```
이 절차로 다시 만든 기준선이 기존 기준선과 같음(42행, status·곡 수 차이 0)을 확인했다. 지연 시간은 PC·동시 부하에 따라 수십 % 흔들린다. 같은 PC 에서 다른 작업 없이 비교한다.

## 2. 실제 브라우저 수동 확인 (약 10분)

자동으로 확인한 것은 로컬 서버 기동·health(ok)·첫 화면 200 과 AppTest(headless) 화면 경로뿐이다. 실제 브라우저 클릭·렌더링은 사람이 확인한다.

```powershell
$env:HAMO_RUNS_DIR = "$env:TEMP\hamo_manual"     # trace·기억이 저장소 밖에 저장됨
$env:HAMO_LLM_DISABLED = "1"                       # LLM 꺼짐 경로 (API 키 불필요)
.venv\Scripts\python.exe -B -m streamlit run app\hamo_app.py --server.address 127.0.0.1 --server.port 8765
```
브라우저에서 http://127.0.0.1:8765 를 연다. 끝나면 Ctrl+C 후 `$env:TEMP\hamo_manual` 삭제.

| # | 조작 | 기대 결과 |
| --- | --- | --- |
| 1 | 사이드바 사용자 "처음 온 사용자" → "비 오는 퇴근길 30분" | 플레이리스트 + 기록 없음 안내, 오류 없음 |
| 2 | 사용자 "기록 많은 사용자" → "비 오는 퇴근길 30분" → "10분 더 길게" | 길이만 늘고 분위기 조건 유지 |
| 3 | "첫 번째 곡 별로야" | 그 곡만 빠짐, 장르·아티스트 전체를 싫어한다고 보지 않았다는 안내 |
| 4 | "두 번째 곡 좋아" → "10분 더 길게" | 목록 그대로 + "다시 만들 때도 유지", 다음 목록에 그 곡이 남음 |
| 5 | "이번에는 재즈를 더 많이 넣어줘" | 재즈 곡이 앞쪽에 늘되 전부 재즈는 아님, "이번 대화에서 말씀하신 재즈 쪽 곡을 앞쪽에 더 넣었어요" |
| 6 | "나는 재즈를 좋아해" | 사이드바 "좋아하는 장르: 재즈 (평소 추천에서 일부 곡을 앞쪽에 섞어요)" |
| 7 | "대화 새로 시작" → "비 오는 퇴근길 30분" | 추천 이유에 "기억해 둔 좋아하는 재즈 곡을 일부 앞쪽에 섞었어요" (5의 일시 선호는 없음) |
| 8 | "록 위주로 30분" | 록 위주 + "직접 요청하신 조건을 따르느라 … 섞지 않았어요" |
| 9 | "기억한 거 보여줘" → "재즈 좋아하는 건 잊어줘" → "비 오는 퇴근길 30분" | 목록 표시 → 삭제 → 7의 안내가 사라짐 |
| 10 | 사이드바 "기억 모두 지우기" | "기억해 둔 선호를 모두 지웠어요", 사이드바 비어 있음 |
| 11 | 사용자 전환 | 대화·기억이 이전 사용자와 섞이지 않음 |
| 12 | 사이드바 LLM 토글 켜기 (키 없음) | "켰지만 연결 안 됨" 류 표시, 요청은 규칙 해석으로 계속 동작 |
| 13 | "트로트 30분" | 미충족 + "장르 정보가 지금 데이터에 없어" (오류 아님) |
| 14 | 같은 사용자로 탭 2개: 탭 A "앞으로 메탈은 빼줘", 탭 B "앞으로 재즈는 빼줘" → "기억한 거 보여줘" | 메탈·재즈 둘 다 남음 (같은 서버 프로세스 기준) |

확인 포인트: 채팅에 내부 키(`tr:`, `nm:`)·통계 용어·PC 경로가 보이지 않는지, 제안 버튼이 실제로 동작하는지, 좁은 화면에서 깨지지 않는지.
데이터 오류 문구(파일 이름만 표시)는 AppTest 로 확인했다. 수동으로 보려면 `demo/data` 를 임시 폴더에 복사해 파일 하나를 망가뜨린 복사본으로 실행한다(원본은 건드리지 않는다).
