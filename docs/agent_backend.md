# 에이전트 백엔드 뼈대 (W5/W6)

상태: **뼈대 + 합성 fixture 검증**. 실제 데이터 통합(W8)·팀 승인 전이며, 모든 수치 설정은 PROPOSED.
fixture 결과는 합성 데이터이므로 추천 성능 주장에 쓰지 않는다.

## 0. v0.2 — 비서형 분할 에이전트 (2026-12-25)

한 에이전트가 모든 일을 하지 않도록 역할별로 나눴다. 진입점은 `ConciergeAgent` 하나이고, 하위 에이전트끼리는 직접 부르지 않는다.

```
사용자 ─▶ RouterAgent ─┬─ music    ─▶ RequestAgent(해석·병합) ─▶ CuratorAgent(후보·점수·구성·검증) ─▶ ExplainerAgent(설명)
   (ConciergeAgent)    ├─ taste    ─▶ TasteAgent (취향 카드: 많이 들은 아티스트·태그·무드)
                       ├─ remember ─▶ MemoryAgent (선호 저장) ─▶ 현재 플레이리스트가 있으면 같은 조건으로 다시 구성
                       ├─ forget   ─▶ MemoryAgent (삭제)
                       ├─ history  ─▶ 세션 스냅샷 (만든 당시 그대로)
                       └─ help     ─▶ BriefingAgent (시간대 인사·제안 칩)
            모든 응답에 다음 행동 제안 칩 (BriefingAgent), 모든 단계 trace 에 agent 이름
```

| 에이전트 | 파일 | LLM | 하는 일 |
| --- | --- | --- | --- |
| Concierge | `agent/concierge.py` | — | 라우팅 결과에 따라 하위 에이전트 호출, `AssistantTurn`(kind, text, response, taste, memory, suggestions, agents) 반환 |
| Router | `agent/router.py` | 선택 (`agents.router.use_llm`, 기본 off) | 규칙으로 의도 6종 분류, 애매하면 music |
| Request | `agent/roles.py` | 예 (구조화 출력, 실패 시 규칙) | 자연어 → `ParsedRequest`, 세션 조건 병합 |
| Curator | `agent/curator.py` | 아니오 | 후보 필터(무드·제외 태그·풀 상한) → R=wP*+(1−w)S* → 플레이리스트(아티스트당 2곡) → 검증 |
| Explainer | `agent/roles.py` | 선택 (다듬기만) | 근거 템플릿 설명, LLM 문장 다듬기(숫자·ID 대조) |
| Taste | `agent/taste.py` | 아니오 | 프로필 상위 태그, 많이 들은 아티스트, 태그 기반 무드 추정, w |
| Memory | `agent/memory.py` | 아니오 (규칙) | "앞으로 X 빼줘 / 기본 N분 / 새 곡 위주" → `runs/memory/<user 해시>.json` → `saved_settings` |
| Briefing | `agent/briefing.py` | 아니오 | 시간대 인사, 상황 제안 칩, 결과 뒤 후속 칩 |

- 역할별 모델/effort: `configs/agent.yaml` 의 `agents.<role>` (비우면 `llm.default_model` = `claude-opus-5-5`). 한 요청의 LLM 호출 수는 역할이 달라도 `CallBudget` 하나로 합산 상한.
- 기억은 사용자에게 무엇을 기억했는지 그대로 보여 주고 "기억 지워줘"로 삭제한다. 파일명은 user_id 해시.
- 실데이터 속도(LLM 끔, 2026-12-25 측정): 데이터 로드 1.3초(1회), 추천 요청 약 2.7초, 취향 요청 0.1~0.3초. 병목이던 아티스트 이름 색인(요청당 약 14초)을 카탈로그당 1회로 캐시했다.
- 기본값 변경(W4 근거): `personal.mode: fixed`, `fixed_w: 0.5` (docs/w4_results.md), `candidates.max_pool: 4000`, `playlist.max_per_artist: 2`, `data.catalog_require_duration: true`.
- UI: `app/hamo_app.py` (Streamlit, `uv sync --extra ui` → `uv run streamlit run app/hamo_app.py`).

## 0b. 4차 — 멀티턴·피드백·기억 규칙 (2026-12-26, PROPOSED)

상세와 근거: [AGENT_E2E_AUDIT_SUMMARY.md](AGENT_E2E_AUDIT_SUMMARY.md).

- **의도:** music / taste / remember / forget / **recall**(기억 조회) / history / help. LLM 라우터는 remember·forget 을 고를 수 없다(기억을 바꾸는 의도는 규칙이 직접 잡은 경우만).
- **수정 요청:** 이전 결과가 있고 변경·지시·피드백·취소 단서가 있으면 수정. 바뀐 조건만 바꾸고 나머지는 유지. 길이 상대 변경 ±10분(최소 5분), 새 곡 비율 상대 변경 ±0.3, 템포 요청은 energy ±0.2 + "템포 데이터 없음" 안내.
- **지시 대상:** `track_refs`(first/last/index:N/current)는 현재 대화의 직전 플레이리스트에서만 찾는다. 못 찾거나 모호하면 되묻고 상태를 바꾸지 않는다. 곡 ID 는 받지 않는다.
- **피드백 범위:** 곡 → 그 곡만(이번 대화), "이 아티스트 빼줘" → 이번 대화, "앞으로 …" → 장기 기억. 곡 하나로 아티스트·장르 비선호를 추론하지 않는다. replace 는 이전 목록 제외, like 는 기록만.
- **우선순위:** 현재 명시 요청 > 이번 대화의 명시 제외 > 장기 기억 > 청취 프로필 > 시스템 기본값. 기억과 현재 요청이 충돌하면 이번 요청만 따르고 알린다.
- **기억 파일:** `runs/memory/<user 해시>.json` 필드 exclude_tags, exclude_genres, exclude_genre_tags, exclude_artist_names, like_genres, like_artist_names, duration_min, novelty. 원자 저장(임시 파일 → 교체) + 사용자별 프로세스 내 잠금으로 읽기-합치기-저장·삭제를 묶음(4.5차, 여러 프로세스에는 효과 없음), 손상 파일은 덮어쓰지 않고 안내, 모르는 필드는 무시(이전 형식 호환).
- **결측 노출 상한 (최종 평가):** `ranking.missing_cap_scale: 0.25` — cap_share 에서 앞 p곡 중 태그 없는 곡 ≤ round(0.25 × 후보 결측 비율 × p). 지우지 않고 뒤로 미루며, 명시한 아티스트·후보 부족은 막지 않는다. 1.0 = 이전 동작. 근거 FINAL_EVALUATION_REPORT.md.
- **긍정 선호 (4.5차, `configs/agent.yaml` `preferences`, PROPOSED 잠정 운영 정책 — 최적값으로 검증하지 않음):** 점수 P·S·w·R 은 그대로. R 순서 목록에서 앞 p곡 중 최소 round(share·p) 곡을 선호 곡으로 채운다(곡을 빼거나 만들지 않음, 할당량 뒤에는 R 순서). 장기(like_genres·like_artist_names) share 0.3 은 평소 추천·새로운 음악에만, 직접 요청한 장르·아티스트 중심·다시 듣기가 있으면 쓰지 않는다. 이번 대화(RequestSpec.prefer_tags·prefer_artist_keys, "이번에는 X 더 많이") share 0.5. 좋아한 곡(prefer_track_keys)은 이번 대화에서 맨 앞에 유지. 후보 풀 보완은 직접 좋아한 아티스트만(장르는 풀을 바꾸지 않음). 제외 조건이 항상 먼저. 캐시 서명에 좋아하는 항목 포함.
- **재시도:** 실패·되묻기·0곡 미충족 턴은 상태와 피드백 기록을 바꾸지 않는다. 상대 변경은 마지막 성공 상태 기준.
- **LLM 예산:** 한 턴(라우터+해석+설명) 공통 상한 `max_llm_calls_per_request`.
- **결과 구분:** 정상 / 미충족(이유 문장) / 되묻기 / 실패(데이터 파일 없음·손상, 파일 이름만 안내). 후보 0곡·0곡 선택은 실패가 아니라 미충족.

## 1. 구조 (추천 파이프라인 단계)

```
자연어 ─▶ parse ─▶ validate/merge ─▶ candidates ─▶ score/rank ─▶ playlist ─▶ validate ─▶ explain ─▶ AgentResponse
          (Claude)   (세션 상태)        (무드 필터)    (R=wP*+(1-w)S*)  (greedy+제약)  (카탈로그 재계산)  (템플릿 [+Claude])
                                 └──────────── 모든 단계 Tracer(JSONL) 기록 ────────────┘
```

| 파일 | 역할 | 로드맵 |
| --- | --- | --- |
| `src/hamo/agent/llm.py` | Claude API 래퍼(`AnthropicLLM`), `LLMClient` Protocol, 요청당 호출 상한 `CallBudget` | §5 |
| `src/hamo/agent/parser.py` | 구조화 출력(JSON schema) → `ParsedRequest` 검증, 1회 재시도, 규칙 기반 폴백 파서 | §5.2 |
| `src/hamo/agent/state.py` | `SessionState`, `validate_merge`(새 명시 > 이전 > 저장 설정 > 기본값), 재실행 단계 `Stage` | §5.1 |
| `src/hamo/agent/orchestrator.py` | `Agent.handle(text, state) -> AgentResponse` 결정적 파이프라인 + trace | §5, §8.2 |
| `src/hamo/agent/settings.py` | `configs/default.yaml` + `configs/agent.yaml` 결합 | |
| `src/hamo/recommend/data.py` | `DataSource` Protocol, `ParquetDataSource`(실데이터 로더), `FixtureDataSource`(합성) | §8.1 |
| `src/hamo/recommend/candidates.py` | 중복·불명확·길이 결측·제외 아티스트 제거, 무드 M 필터·완화 기록 | §4.5 |
| `src/hamo/recommend/ranker.py` | S_a(근거 상태 보존), P=cosine(null 허용), w=n/(n+k), raw/percentile 정규화 | §4.3–4.5 |
| `src/hamo/recommend/playlist.py` | greedy + 길이 ±2분·중복 0·연속 0, novelty 목표/실제/unknown, 마지막 곡 교체 탐색 | §4.6 |
| `src/hamo/recommend/validator.py` | 카탈로그 기준 최종 검증 (ID 존재·중복·연속·제외·길이 재계산·성공 위장) | §4.6 |
| `src/hamo/recommend/explain.py` | 근거 필드 템플릿 설명, Claude 다듬기(숫자·ID·고지 대조), 실패 시 템플릿 | §5.2 |
| `configs/agent.yaml` | 에이전트 전용 설정 (데이터 경로, k, 무드 임계, 상황→무드 사전 등) | |
| `scripts/demo_agent.py` | 한 줄 요청 → 결과·설명·trace | |

`schemas.py`는 수정하지 않았다. 응답 묶음 `AgentResponse`/`TrackView`는 `orchestrator.py`에 정의했다.

### LLM 경계
- LLM 은 `ParsedRequest` (intent·mood·context·길이·novelty·제외 이름·확인 질문)만 만든다. 스키마에 ID·점수 필드가 없고
  `extra="forbid"` 라 다른 필드가 오면 검증 실패 → 재시도 → 규칙 폴백 (T09).
- 설명 다듬기 출력은 템플릿에 없는 숫자·`tr:`/`mb:` ID·'확률' 표현·고지 문구 누락이 있으면 버리고 템플릿 사용 (T10).
- 모델: `HAMO_LLM_MODEL` 환경변수 > `agent.yaml llm.default_model`(`claude-opus-5-5`). `output_config.effort=low`,
  구조화 출력 `output_config.format`, 거절 시 서버측 폴백(`server-side-fallback-2026-07-01`, `fallbacks="default"`; 끄려면
  `llm.server_side_fallback: false`). 호출 상한·타임아웃·재시도 수는 `default.yaml agent` 섹션.
- 자격증명이 없거나 장애면 `parser:rule_fallback(llm_unavailable:<kind>)`, `explain:template` 가 `fallbacks` 에 남고
  status 는 `ok` 가 될 수 없다 (성공 위장 금지). `HAMO_LLM_DISABLED=1` 또는 `--no-llm` 으로 LLM 을 끈다.

### 상태(status)
`ok` | `fallback`(폴백 경로 하나 이상) | `unmet`(하드 제약 미충족을 명시) | `failed`(데이터 없음/계약 위반/검증 실패 — 플레이리스트 미반환) | `clarification`(확인 질문, 이전 조건 보존).

### 재실행 단계
무드·상황·제외 변경 → 후보부터 / 길이·novelty → 구성만(후보·랭킹 재사용, 미충족이면 검색부터 다시) / 설명 요청 → 저장된 근거로 설명만.
지난 결과는 `state.snapshots` 에 생성 당시 그대로 보존.

## 2. 데이터가 들어갈 자리

`ParquetDataSource(PROJECT_ROOT, settings["data"])` 가 읽는 파일 (`agent.yaml data` 섹션):

| 파일 | 생산 | 필요한 열 | 현재 상태 (2026-12-25) | 없을 때 |
| --- | --- | --- | --- | --- |
| `data/processed/listenbrainz/catalog.parquet` | W3 | `contracts.CONTRACTS["catalog"]` 필수 열. 실제 사용: track_key, artist_key, title, artist_name, duration_sec(초, 소수 가능), match_status, tags(list), valence/energy/acousticness(nullable) | W3 세션이 생성 중 (로컬에 존재, 실데이터 스모크 통과) | `DataUnavailableError` → status=failed |
| `data/processed/listenbrainz/artist_prior.parquet` | W2 | artist_key, n_valid, k_sustained, S_a, global_mu, alpha, prior_status, as_of, version. **version 이 `full_all_labeled_` 로 시작하는 한 버전만** 사용 | 있음 | failed |
| `data/processed/w3/artist_tag_vectors.parquet` | W3 | long 형식 artist_key, tag, weight, version(단일) | W3 생성 중 | P 전부 null → `personal:no_tag_space` 폴백 |
| `data/processed/w3/tag_vocab.parquet` | W3 | tag (행 순서 = 벡터 차원 순서) | **아직 없음** (W3 build 단계 산출 예정) | 위와 같음 |
| `data/processed/listenbrainz/profiles.parquet` | **W4 (미착수)** | `CONTRACTS["profiles"]`: user_id, as_of, n_valid_artist_days, tag_vocab_version, profile_vec(list<float>, tag_vocab 순서), coverage, profile_version | 없음 | 사용자별 `personal:no_profile` 폴백 (w=0) |
| `data/processed/listenbrainz/user_known_items.parquet` | **자리표시 (담당 미정)** | user_id, as_of, artist_key, track_key(nullable) — 기준 시점 이전에 들은 곡/아티스트 | 없음 | is_new=None, novelty unknown 으로 집계 |

연결 규칙:
- `profiles.tag_vocab_version` 은 `artist_tag_vectors.version` (W3: `mbtags_<dump>_df<min_df>`) 과 **문자열이 같아야** P 를 계산한다.
  다르면 `personal:tag_vocab_mismatch` 폴백.
- `profile_vec` 은 `tag_vocab.parquet` 행 순서의 dense 벡터. 영벡터·null 이면 P=null.
- n (w 계산) = `n_valid_artist_days` (W01). k 는 `agent.yaml personal.k` (지금 200 은 로드맵 초안 가안; W4 가 분위수로 정함).
- 데모 페르소나(user_id)·as_of 는 아직 정하지 않았다. W4 가 profiles 에 넣는 user_id 를 그대로 쓴다.

## 3. 아직 자리표시인 것 / 결정 필요

| 항목 | 지금 값 | 결정 주체 |
| --- | --- | --- |
| k (w = n/(n+k)) | 200 (근거 없음) | W4 분위수 실험 |
| 정규화 | percentile_rank | W4 raw vs percentile 비교 |
| 무드 임계 M ≥ 0.85, 완화 0.75 → 0.65, pool_factor 1.5 | 가안 | 팀 / 소규모 평가 |
| 상황→무드 사전 (`context_moods`, `mood_words`) | 가안, 규칙 파서 전용 | 팀 평가 |
| 기본 길이 30분, novelty 30%, novelty 허용 ±0.15 | 정책 가안 | 팀 |
| novelty 정의 | 새 곡 비율(is_new_track). 아티스트 기준은 별도 미구현 | 팀 |
| 불명확 매칭 제외 | `exclude_match_status: [ambiguous]` (곡 식별 불명확만). W3 의 match_status 는 태그 매칭 상태라 제외 근거 아님 | W3 와 합의 |
| user_known_items | 파일 정의만 | W4/W8 |
| 아티스트당 곡 수 상한 | 없음 (실데이터 스모크에서 전역 폴백 시 2명 교대로 채워짐) | 팀 (다양성 정책) |
| 성능 | 실 카탈로그 로드+후보 단계 약 18초 (요청마다 pandas 필터) | P1: 카탈로그 사전 필터/캐시 |
| 에너지 곡선(λ), 피드백, 부분 재실행 외 캐시 키 | 미구현 | P1/P2 |

## 4. 실행

```powershell
uv run pytest -q
uv run python scripts/demo_agent.py --no-llm
uv run python scripts/demo_agent.py --no-llm --user u_sparse
uv run python scripts/demo_agent.py --text "비 오는 퇴근길 30분" --then "좀 더 밝게" --then "왜 이 곡들이야?"
uv run python scripts/demo_agent.py --no-llm --data parquet --user <W4 user_id>
```

trace: `runs/agent_trace.jsonl` (git 제외). 단계: input, parse, merge, candidates/reuse, rank, playlist, validate, explain, done.
원문 전체·secret 은 남기지 않는다 (입력은 앞 80자 미리보기만).

실제 Claude 호출 테스트: `HAMO_LIVE_LLM=1` 일 때만 `tests/test_agent_live.py` 실행 (비용 발생).
자격증명은 `ant auth login` 또는 `ANTHROPIC_API_KEY` (`.env` 는 커밋 금지).

## 5. 테스트 대응 (로드맵 §10.2, 합성 fixture, API 호출 없음)

| T | 테스트 |
| --- | --- |
| T01 | `test_agent_pipeline::test_t01_sparse_user_falls_back_to_global` |
| T02 | `test_agent_pipeline::test_t02_rich_user_uses_profile_and_changes_ranking` |
| T04 | `test_agent_pipeline::test_t04_long_request_reports_unmet_honestly` (fixture 규모상 300분 요청으로 후보 부족 재현) |
| T05 | `test_agent_state::*` (이전 길이 유지, 변경 필드만, 재실행 단계) |
| T07 | `test_agent_parser::test_t07_*` |
| T08 | `test_agent_pipeline::test_t08_missing_data_fails_without_fake_results` |
| T09 | `test_agent_parser::test_t09_*` |
| T10 | `test_agent_explain::test_t10_*` |
| T11 | `test_agent_pipeline::test_t11_*` |
| T12 | `test_agent_pipeline::test_t12_*` |
