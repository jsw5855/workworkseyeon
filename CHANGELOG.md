# Changelog

감사 브랜치 기준 변경 이력 (1~3.5차 `review/pipeline-audit` ← main `320db56`, 4~4.5차 `review/agent-e2e` ← `5fa4eb4`). main 에는 반영되지 않았다. 모든 결정은 PROPOSED.

## [미배포] 통합 — review/pipeline-audit 최종 평가 → review/agent-e2e (2026-12-26)

- 병합 후 전체 pytest 736 passed / 1 skipped. 210턴 시나리오 210/210, crash 0.
- 단발 42개: 5개가 예상대로 변경(태그 없는 곡이 태그 있는 곡으로 대체). scale 1.0 이면 42/42 이전과 동일.
- 최종 요약 [docs/FINAL_SUMMARY.md](docs/FINAL_SUMMARY.md), `docs/agent_backend.md` 에 결측 상한 규칙 추가.

## [미배포] 최종 평가 — 키트 v2 실데이터, 결측 노출 상한 배율 채택 (2026-12-26, 브랜치 review/pipeline-audit → review/agent-e2e 통합)

요약: [docs/FINAL_EVALUATION_REPORT.md](docs/FINAL_EVALUATION_REPORT.md) · 정책: [docs/FINAL_POLICY_PROPOSAL.md](docs/FINAL_POLICY_PROPOSAL.md).

### 변경
- `ranking.missing_cap_scale` 신규(기본 서비스 값 0.25, 코드 기본 1.0 = 이전 동작).
  - cap_share 결측 상한 = 배율 × 후보 결측 비율.
  - 결측 후보를 뒤로 미룰 뿐 지우지 않는다.
  - 근거: 키트 v2 valid 교차검증 5/5 선택, 현재 서비스 대비 지속 NDCG@50 valid +0.0021 / 공개 test 1회 +0.0018. 기존 W4 대비 우위는 입증되지 않았다.
  - 변경 파일: `hamo.recommend.missing`(`check_cap_scale`, `apply_missing_policy(cap_scale=)`), `hamo.recommend.ranker`(설정 검증·전달), `configs/agent.yaml`.
- 유지: fixed w=0.5, α=100, cap_share. 커버리지 가중치·최근 취향은 비활성, 후보군 단순 확대는 미채택, 태그 결측 후보 완전 제외도 미채택.

### 추가
- `scripts/final_eval/`: 최종 평가 분석 스크립트 7개(데이터 검사, 같은 정답 비교 엔진, α W2 평가, 통합 CV, 집계, 그룹 bootstrap, 최종 비교).
  - 키트 위치는 실행 인자로 받고, 결과는 git 에 포함되지 않는 폴더에 쓴다.
  - test 는 manifest 고정 설정만 1회 가드한다.
- `docs/FINAL_EVAL_REPRODUCE.md`(재현 절차), `docs/final_eval/`(선택 manifest·test 1회·valid 집계, 사용자별 값 없음).
- 신규 발견 목표 결정: 취향에 맞고 아직 접하지 않은 음악 중 재청취 지속성이 기대되는 음악. 평가 주 지표 = 지속 정답·취향 적합성. 새 후보 생성 모델은 개발하지 않음.

### 테스트
- `tests/test_missing_cap_scale.py` 19개: 정상·저결측·결측만·정상 부족·소규모 반올림·명시 요청·실제 플레이리스트 노출·1.0 회귀.
- 429 → **448 passed / 1 skipped**. 데모 서비스 smoke 정상/미충족 36/6 유지, 플레이리스트의 태그 없는 곡 3.6% → 0.8%.

## [미배포] 4.5차 — 긍정 피드백 실제 반영·저장 동시성 (2026-12-26, 브랜치 review/agent-e2e)

요약: [docs/AGENT_E2E_AUDIT_SUMMARY.md](docs/AGENT_E2E_AUDIT_SUMMARY.md) §14, 재현 절차 [docs/AGENT_E2E_REPRODUCE.md](docs/AGENT_E2E_REPRODUCE.md). 노출 변화는 정확도 향상이 아니다.
재랭킹 비율(장기 30%·이번 대화 50%)은 최적값으로 검증하지 않은 **잠정 운영 정책**이다.
기억 동시성 보호는 **단일 프로세스** 범위다.
실제 브라우저는 미검증이다(AppTest·로컬 서버 health 만 확인). LLM 은 MOCK 으로만 검증했다(실제 API 0회).

### 수정
- 긍정 선호가 실제 추천에 반영됨:
  - 장기 선호(좋아하는 장르·아티스트)는 앞 p곡 중 최소 30%, 이번 대화 선호("이번에는 재즈를 더 많이", "이런 스타일 더", "N번째 곡 아티스트 더")는 최소 50% 로 제한적으로 재랭킹한다.
  - 좋아한 아티스트는 후보 풀 상한에서 보완한다.
  - P·S·w·R 점수는 그대로다.
  - 제외 조건과 명시적 현재 요청이 먼저다.
- 범위 구분: 곡 좋아요는 그 곡만 이번 대화에서 유지한다(아티스트·장르로 넓히지 않음). "이 곡과 비슷한"에는 곡 단위 유사도가 없다고 안내한다.
- 캐시 서명에 좋아하는 장르·아티스트를 포함했다. 삭제한 선호가 재사용 랭킹에 남지 않는다.
- 기억·안내 문구를 실제 동작("평소 추천에서 일부 곡을 앞쪽에 섞어요")에 맞췄다.
- 기억 저장 동시성 (재현 후 수정):
  - 사용자별 잠금으로 읽기-합치기-저장을 묶었다.
  - Windows `os.replace` 를 재시도한다.
  - 삭제도 파일 기준으로 합친다(다른 탭 항목 유실 방지).

### 추가
- `scripts/run_positive_feedback_check.py`(긍정 피드백 전후 13상태 러너).
- `docs/AGENT_E2E_REPRODUCE.md`(자동 검증·기준선 재생성·수동 브라우저 절차).

### 테스트
- 691 → **717 passed / 1 skipped** (+`tests/test_positive_feedback.py` 18, `tests/test_memory_concurrency.py` 7, AppTest 긍정 피드백 흐름 1).

## [미배포] 4차 — AI 비서 전체 흐름(E2E) 감사 (2026-12-26, 브랜치 review/agent-e2e)

요약: [docs/AGENT_E2E_AUDIT_SUMMARY.md](docs/AGENT_E2E_AUDIT_SUMMARY.md). 추천 점수·후보 정책은 바꾸지 않았다(단발 요청 42개 곡 목록이 기준 커밋과 동일).

### 수정
- 멀티턴: 후속 요청이 조건을 초기화하던 문제, 상대 표현(더/덜, 숫자 없는 길게·짧게, 템포), 조건 전체·일부 취소, 지시 대상(첫·마지막·N번째·이 곡), 이번 대화 한정 곡·장르 제외, 모순·동명이인·목적 충돌 되묻기, 실패 턴의 상태 오염 방지.
- 기억·피드백: 기억한 장르 제외가 새던 문제(장르 사전·카탈로그 태그 통일), 항목 단위 삭제, 원자 저장·손상 파일 보존, 중복 방지, 기억 조회, 우선순위, "이 아티스트" 해석, 오늘만/앞으로 구분, 좋아하는 장르 저장(4.5차에서 랭킹 반영).
- LLM(MOCK 검증): 턴당 공유 예산, LLM 의 기억 삭제 차단, 구분 태그 무력화, 오류 종류 세분화·지연시간 기록, 설명 근거 검사 강화. 실제 API 호출 0회(키 없음).
- 서비스·UX: 손상 데이터·후보 0곡·0곡 선택을 이유 있는 결과로, 적용 못 한 조건 표시, LLM 꺼짐을 장애로 말하지 않음, 오류 문구 경로 제거, 내부 키·수치 노출 제거, 제안 버튼 상황·분위기(산책·요리·새벽·어쿠스틱·가볍게) 반영, 수면 키워드 '잠깐' 오탐 수정, 앱의 실제 LLM 연결 표시·기억 지우기 버튼.

### 테스트
- 429 passed / 1 skipped → **691 passed / 1 skipped** (+262: 멀티턴·기억·LLM MOCK·실제 앱 AppTest·전체 흐름).

## [미배포] 3.5차 — 최종 통합 보완: 구조 결함 수정의 기본 활성화 (2026-12-26)

**이번부터 기본 설정이 바뀐다.** 기존 정책은 설정값으로 되돌릴 수 있다(`pool_policy: legacy`, `missing_p_policy: s_only`,
`tie_break: track_key`). 실데이터 정확도 개선은 여전히 검증되지 않았다 — 아래 기본 활성화는 구조 결함 수정·서비스 보호 목적이다.

### 기본 활성화
- 후보 풀 채움 `candidates.pool_policy: fill` (프로필 없는 사용자 풀 2,000 → 4,000곡, 데모).
- 결측 후보 노출 상한 `ranking.missing_p_policy: cap_share` — **잠정 서비스 보호 정책**. 데모 실제 경로에서 태그 없는 곡의 플레이리스트 비율:
  새로운 음악 0.67/0.89/0.75 → 0.10/0.25/0.25, 무드 없는 요청 0.50/0.29/0.38 → 0/0.14/0. 추천 곡 수·성공 여부는 기존과 같음.
- 결정적 동점 처리 `ranking.tie_break: popularity` (같은 점수 안에서만 곡 청취자 수 → track_key).
- 후보 단계별 진단, 실제 점수 0 과 결측 구분, 기록 없는 '다시 듣기' 미충족 안내 (3차에서 이미 항상 작동).

### 추가
- 장르 중심 추천 `purpose: genre_focus` — `configs/genre_aliases.yaml`(한글·영문 표현 → MusicBrainz 태그, 46개 장르) +
  `hamo.recommend.genre`. **카탈로그에 실제로 있는 태그만** 쓰고, 없는 장르(예: 트로트)는 만들지 않고 안내한다.
  "재즈 음악 추천해줘", "jazz 위주로 30분", "케이팝 30분", 취향 카드 칩("<태그> 위주로 30분") 모두 같은 경로.
  장르 후보 안에서 개인 취향·지속률 점수는 기존과 같게 계산. 장르는 아티스트 태그 기준(곡별 장르 아님)으로 설명.
  신규 발견·다시 듣기와 함께 쓸 수 있다("새로운 재즈 30분" → 발견 + 장르 조건).
- 조건 우선순위(①사용자 명시 > ②데이터 유효성 > ③재생 시간 > ④목적 목표 > ⑤일반 다양성·신규성 기본값) 적용:
  특정 아티스트 중심 요청은 중심 아티스트에 아티스트당 곡 수·연속 금지를 적용하지 않고(`exempt_seed_diversity`),
  사용자가 신규 비율을 말하지 않았으면 기본 신규 비율을 좇지 않는다(`novelty_default: off`). 사용자가 말하면 그 값이 우선.
  `build_playlist(exempt_artists, novelty_mode)`, `validate_playlist(allow_consecutive)`.
- 설명: 목적·조건 안내 문구(신규 발견/다시 듣기/중심 아티스트/장르/후보 부족), 곡마다 '처음 듣는 곡'/'들어 본 곡'·요청 장르 태그.

### 수정 (발견한 구조 오류)
- 후속 칩 "10분 더 길게"가 10분짜리 플레이리스트를 만들던 기존 오류 → 이전 길이 + 10분 ("5분 줄여" 도 처리).
- 들은 기록이 없는 사용자의 신규 발견 요청에 "이미 들어 본 아티스트는 뺐다"고 잘못 설명하던 문제.
- 다시 듣기 후보 부족 시 쉬운 안내 문구.
- 장르 감지 오탐 방지: '기록'·'팝콘'·'랩탑' 같은 낱말 안의 글자, 영어 단어 일부('popular')는 장르로 보지 않음.

### 커밋 전 검수
- 장르 매핑: 클래식이 rock opera·orchestral pop 을, 인디가 indie game soundtrack 을 묶던 문제 수정(`family` 를 기본 태그로 제한, `exclude`).
- 팀 공유 문서 `docs/PIPELINE_AUDIT_SUMMARY.md`, `docs/DATA_REQUEST_V2.md`(러너 계약과 열 이름 일치), 전체 경로 비교 `scripts/run_service_smoke.py`.
- 미사용 import 정리, 키트 기본 경로를 환경변수·홈 폴더 기준으로 통일.

### 테스트
- 401 passed / 1 skipped → **429 passed / 1 skipped** (+장르·우선순위·기본 활성화·결측 상한 부족 상황·상대 길이).

## [미배포] 3차 — 감사 결과의 코드 반영 (2026-12-26)

**기본 설정은 기존 동작 그대로다.** 새 정책은 모두 옵션이며, 실데이터 정확도 검증 전에는 기본 활성화하지 않는다.
기본 설정에서 후보·랭킹·플레이리스트 결과가 이전과 같음을 회귀 테스트로 확인했다(데모 실데이터 8개 요청 포함).

### 추가 (옵션, 기본 비활성)
- 후보 풀 `candidates.pool_policy: fill` — P 순·인기 순 병합 후 부족분을 `max_pool` 까지 채움. 프로필 없는 사용자 풀이 2,000 → 4,000곡(데모).
- 지속률 미관측 곡 경로 `candidates.unobserved_reserve` — 풀 상한에서 S 없는 곡 자리를 남김. `ranking.unobserved_S_policy: pop_substitute` — S 대신 인기 백분위(“측정값 아님”으로 표시).
- 추천 목적 `RequestSpec.purpose` (everyday / discovery / replay / artist_focus) — 규칙·LLM 해석, 목적별 후보 필터·신규 비율·아티스트당 곡 수(`configs/agent.yaml purposes`). everyday = 기존.
- 태그 결측 후보 정책 `ranking.missing_p_policy` A~F (`hamo.recommend.missing`): s_only(기존)·neutral·rescale·interleave·impute·cap_share. 플레이리스트 결측 상한 `playlist.missing_cap`.
- 곡 동점 처리 `ranking.tie_break: popularity` — 같은 R 안에서만 곡 청취자 수 순(개인 선호 아님).
- 정규화 단위 `ranking.normalization_unit: artist`.
- 신뢰도 가중치 `personal.mode: confidence` (`hamo.recommend.confidence`) — 기록량·태그 커버리지 결합, coverage 없으면 기록량 기반으로 대체하고 상태 표시.
- 최근·감쇠 취향 프로필 `hamo.models.taste_profiles`, `scripts/build_taste_profiles.py` (30/90/180일, half-life 30/90/180, 장기+최근 결합, 신뢰도 정보).
- 평가: `hamo.audit.service_eval`(실제 후보→랭킹→플레이리스트 경로), `hamo.audit.candidate_eval`(후보 포함률·oracle recall, 곡/아티스트 정답 분리), `hamo.audit.kit_v2` + `scripts/run_kit_v2.py`(키트 v2 계약·순서·해시 검증 후 자동 실험), `scripts/run_phase3_compare.py`, `hamo.audit.metrics` 지표 추가.
- 데이터 품질: `hamo.catalog.mapping_audit`(매칭 상태별 누락·MBID 병합 임계값 민감도), `hamo.data.timeline`(시점 누출 검사, strict 모드 중단), `hamo.models.prior` α 확장·평가판 prior 계약, `scripts/run_data_quality.py`, `scripts/run_w2_sensitivity.py`.
- 진단: `CandidateSet.diagnostics`(단계별 후보 수·제외 사유·태그/S 결측 수), `RankedCandidate.missing`·`S_source`, 랭킹 요약의 결측 노출(trace 전용, 화면에 통계 용어 추가 안 함).

### 변경 (기본 동작에 영향)
- 들은 기록이 없는 사용자의 '다시 듣기' 요청은 실패 대신 미충족 + 안내 문구.
- '<장르> 위주로' 처럼 아티스트가 아닌 태그 이름은 "중심 아티스트를 찾지 못함" 오류로 보이지 않음(평소 추천으로 처리, trace 기록).
- artist_focus 요청에서 중심 아티스트 곡을 `seed_share` 비율로 앞쪽에 섞음(새 목적이라 기존 요청엔 영향 없음).
- 1차 감사: 랭커 입력 검사(fixed_w·k·global_mu 유한성), NaN S_a·cosine 결측 처리, 공통 정규화 함수.

### 테스트
- 141 passed / 1 skipped → **401 passed / 1 skipped**.
