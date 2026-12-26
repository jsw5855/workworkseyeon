# Decision Log

상태: PROPOSED → (팀 승인) CONFIRMED → (실험 검증) VALIDATED. 미검증 항목을 완료로 표기하지 않는다.
근거 문서: [audit_roadmap_v0.9.md](audit_roadmap_v0.9.md)

| ID | 항목 | 값 | 상태 | 승인자/일자 | 비고 |
| --- | --- | --- | --- | --- | --- |
| C01 | 데이터셋 | Last.fm-1K 단일 우선 | PROPOSED | | §3.1 |
| C01b | 보조 데이터 | ListenBrainz 덤프 2852 앞 10GB, 2023–2025 (CC0). LFM-2b는 공식 배포 중단으로 제외 | PROPOSED | | 최신·스트리밍 시대 외부 검증용. user_id 앞쪽 표본 편향 |
| C02 | 데이터 역할 분담 | Last.fm-1K = 방법 개발·검증(라벨, 모델, α·k 선택, 봉인 테스트). ListenBrainz = 같은 정의·코드로 재현 확인 + 시연용 S_a·카탈로그. 두 데이터의 S_a 는 섞지 않음(LB 근거 없으면 LB μ + '근거 부족') | PROPOSED (2026-12-25 진행 결정) | | W2 3단계: ① LFM 방법 확정 ② LFM 모델을 LB 에 재학습 없이 적용 ③ 공통 아티스트 S_a 순위 비교. 결과 docs/w2_results.md |
| L01 | 라벨 창 | 사전 180일 / 초기 0~6일 / 예측 31~120일 / 2일 이상 | PROPOSED | | §3.4, EDA 후 변경 가능 |
| L03 | 관측 충분성(검열) | UNKNOWN_PRE: 사용자 첫 기록이 t0-180 보다 늦거나 사전 180일 활동일 < 10. UNKNOWN_POST: t0+31~120 사용자 활동일 < 10. 둘 다 주 학습·평가 제외 | PROPOSED | | W2 가안. UNKNOWN_POST 는 미래 관측 기반 표본 선정 → 결과는 활동 유지 사용자에 한정. 파일럿: docs/results/w2_results.json |
| SP01 | 분할 | user_time_v1: md5(user_id) 60/20/20 사용자 배정 + 시간 cutoff(LFM 2008-01-01, LB 2025-01-01). train = train 사용자 & label_end < cutoff, valid/test = 해당 사용자 & t0 ≥ cutoff (사이 구간 purge) | PROPOSED | | §3.5. α·모델 선택은 valid 만, test 는 선택 후 1회 |
| L02 | 일자 단위 | UTC day, half-open | PROPOSED | | §3.2 |
| P01 | prior α 후보 | 5, 20, 50, 100 (검증 Brier로 선택) | PROPOSED | | §4.2. W2 valid 선택: LFM α=50, LB α=100(격자 끝 → 더 큰 값 확장 후보). docs/w2_results.md §2 |
| W01 | n_u 정의 | 유효 태그 artist-day 수 | PROPOSED | | §4.4. W4: eval 사용자 p25/p50/p75 = 257/1,867/5,639 |
| W02 | k 후보 / w 방식 | n_u 분포 25/50/75% 비교 → **고정 w=0.5 채택 제안** | PROPOSED | | W4 valid NDCG@50: 고정 0.5 = 0.0477, 가변 k=257/1867/5639 = 0.0426/0.0411/0.0443. docs/w4_results.md |
| R01 | 랭킹 식 | B: 무드 필터 → wP*+(1-w)S* | PROPOSED | | §4.5. W4 test: 결합 0.0513 ≈ 인기도 0.0520 (우위 주장 불가) |
| R02 | 정규화 | raw vs percentile rank 비교 → percentile 유지 | PROPOSED | | W4 valid: percentile 0.0411 vs raw 0.0354 (k=1,867) |
| PL03 | 아티스트 다양성 | 한 플레이리스트에 아티스트당 최대 2곡 | PROPOSED | | 팀 정책 가안 (configs/agent.yaml playlist.max_per_artist) |
| CA02 | 후보 풀 상한 | 무드 필터 후 4,000곡 초과 시 절반 청취자 수 순 + 절반 개인 취향 P 순 | PROPOSED | | 속도용. 자른 수를 rejected_counts.pool_cap 으로 기록 |
| AG01 | 에이전트 분할 | Concierge → Router / Request / Curator / Explainer / Taste / Memory / Briefing. LLM 은 Request(해석)·Explainer(다듬기)만 기본 사용 | PROPOSED | | docs/agent_backend.md §0 |
| AG02 | 기억(Memory) | 규칙 추출, 사용자에게 저장 내용 표시, '기억 지워줘'로 삭제, runs/memory/<user 해시>.json (git 제외) | PROPOSED | | 개인정보: 원 user_id 를 파일명에 쓰지 않음 |
| PL01 | 길이 허용오차 | ±2분 | PROPOSED | | §4.6 |
| PL02 | novelty 기본 | 30% (정책값) | PROPOSED | | §4.6 |
| I01 | 이름 정규화 | NFC → 소문자 → trim → 연속 공백 1칸 ('the' 제거 등 없음) | PROPOSED | | W1, src/hamo/data/events.py |
| I02 | artist_key | MBID → `mb:`; MBID 없는 이름이 데이터셋 내 유일 MBID면 병합; 여러 MBID면 `nm:` 분리(ambiguous); 그 외 `nm:` | PROPOSED | | 수기 검수 표본: mapping_review_sample.csv |
| I03 | track_key | `tr:` + md5(artist_key + 정규화 곡명)[:16]; 버전/커버 미구분 | PROPOSED | | 이름 수준 한계 |
| I04 | 중복 | 사용자·초단위 시각·원본 필드 완전 동일 → 1건 유지 | PROPOSED | | 반복 청취는 보존 |
| I05 | Last.fm-1K 종료 | 2009-05-05 (제공자 기록) 이후 153,473행 격리 | PROPOSED | | 실제로 ~2009-06 중순까지 약 200명 기록 존재 + 2010/2013 이상치 2건. 사용자 1명(user_000547)은 전 기록이 이후라 제외됨 |
| I06 | 비정상 속도 | 하루 500건 초과일 비율 > 5% 또는 최대 하루 2000건 초과 → flag (삭제 안 함) | PROPOSED | | 처리 방식은 I08(기여 상한). LB: 91명이 전체 청취의 약 27%(2,819만 건) — 팬덤 스트리밍(BTS 멤버 상위권)으로 보임. Last.fm-1K: 4명 |
| I07 | 우세 MBID 병합 | 여러 MBID에 쓰인 이름이라도 한 MBID가 MBID 청취의 90% 이상이면 MBID 없는 행을 그 MBID로 병합 (`name_to_dominant_mbid`, confidence medium). MBID가 붙은 행은 제공값 유지 | PROPOSED (적용됨, 2026-12-25) | | LB: ambiguous 행 1,003만 → 382만, 621만 행 병합 (Radiohead·Kanye West·Linkin Park 단일 키). Jin·V는 분리 유지. Last.fm-1K는 변화 없음(해당 이름에 MBID 없는 행이 없음). 이전 결과: data/processed/*_v1_strict |
| I08 | 사용자별 기여 상한 | 비정상 사용자를 삭제·제외하지 않고 기여에 상한을 둔다. (a) 청취 수 기반 집계(인기도, 상위 목록, B3 기준선): 사용자·일별 청취를 500건으로 상한. (b) S_a·μ: 사용자 가중치 w_u = min(1, C / m_u) (m_u = 해당 사용자의 라벨 가능 신규 아티스트 쌍 수, C = 일반 사용자 m_u의 p99), S_a = (Σw·k + αμ) / (Σw·n + α). 원래 n_a·k_a와 유효 n_a를 함께 보존. (c) 개인 취향 P의 d_{u,a}(청취일 수)는 상한 없음 | PROPOSED (2026-12-25 방향 결정, 수치는 W2에서 확정) | | I06의 처리 방식. 근거: LB 비정상 91명은 청취 26.6%지만 (사용자,아티스트) 쌍은 5.0%. LB 쌍의 12.3%는 아티스트 수 상위 1% 사용자(LFM 6.4%). 일 500건 상한 시 LB 청취 14.6%, LFM 0.2% 잘림. C 후보: n_artists p99 = LFM 4,574 / LB 9,036(대리지표, W2 pairs로 재계산). 상한 전후 S_a 민감도 비교 필수. W2 결과: 상한 걸린 사용자 LFM 4명·LB 14명, valid Brier 차이 약 0.0001 (해롭지 않고 효과 작음) |
| T01 | 태그 소스 | MusicBrainz JSON 덤프 20261223-001001 `artist.tar.xz`의 아티스트 tags·genres (양수 득표만). 태그 파생물은 CC BY-NC-SA 3.0 → git 제외, 팀 드라이브 공유, 출처 표시 | PROPOSED | | W3. Last.fm API 무드 태그 보강은 P1(API 키 필요) |
| T02 | 태그 매칭 | `mb:` 키는 MBID 직접(`mbid`). `nm:` 키는 정규화 이름이 MusicBrainz 전체에서 1명일 때만(`name_unique`), 동명이인(`name_ambiguous`)·미발견은 태그 없음 | PROPOSED | | W3. name_unique 는 오매칭 가능성 있어 수기 검수 권장 |
| T03 | 무드 추정 | `configs/mood_lexicon.yaml` (250 태그 → valence/energy/acousticness 0~1, 사람 판단 사전) 득표 log1p 가중 평균. confidence = 사전 매칭 태그 가중 비율. 미매칭은 null | PROPOSED | | 음향 측정 아님(대리지표). 팀 검수 필요 |
| T04 | 태그 벡터 | TF-IDF: tf=log1p(votes), idf=log(N/df), df≥5, L2 정규화, long 포맷 | PROPOSED | | W4 개인 취향 P 입력 |
| CA01 | 곡 카탈로그 | ListenBrainz, 비정상 의심 제외 후 청취자 3명 이상 곡. duration = duration_ms 중앙값(기록 2건 이상, IQR ≤ 중앙값 5%, 30~1200초), 아니면 null | PROPOSED | | W3. 무드는 아티스트 값을 곡에 복사(mood_source 명시) |
| S01 | 파일 계약 | src/hamo/contracts.py | PROPOSED | | §8.1 |
| S02 | 객체 계약 | src/hamo/schemas.py | PROPOSED | | §8.2 |
| U01 | UI 스택 | Streamlit (가안) | PROPOSED | | W7, 팀 합의 필요 |
| DS01 | 공유 데모 데이터 | ListenBrainz 부분 집합 + MusicBrainz 태그 파생 약 4.4MB(`demo/data/`)를 공개 저장소에 포함. 곡 40,000(아티스트당 ≤15), 페르소나 3명 가명 처리 | PROPOSED | 사용자 요청 2026-12-25 | 팀원 체험·피드백용 클라우드 화면. 태그 파생물은 git 제외 원칙의 예외 — CC BY-NC-SA 3.0 출처 표시(demo/README.md), 비상업. 전체 산출물은 계속 git 제외 |
| AU01 | 파이프라인 감사 (키트 hamo_w4_weight_kit_v1) | 서비스 기본값 유지: personal.mode=fixed, fixed_w=0.5, 정규화 percentile_rank(곡 단위). 공통 정규화 함수 hamo.recommend.normalize 도입(유한값·None 입력에서 출력 동일, 기존 오프라인 W4 코드는 미적용), fixed_w·k·global_mu 유한성·범위 검사, NaN/inf S_a → μ(unobserved), NaN cosine → P 결측 | PROPOSED | | valid 에서 사전 등록 규칙상 도전자(zscore w=0.7, +0.0014, CI [−0.0060, +0.0092]) 미채택. test 1회: w=0.5 0.0513 vs 인기순 0.0520, 차이 CI [−0.0109, +0.0100] (유의한 차이 없음, 동등성 입증 아님). 후속 검토 대상: 태그 없는 후보 과대 순위(데모), 아티스트 단위 정규화. docs/pipeline_audit_report.md |
| AU02 | 3차 감사 반영 (옵션 구현) | 후보 풀 fill·S 미관측 경로·추천 목적 4종·태그 결측 정책 A~F·곡 동점 인기순·아티스트 단위 정규화·신뢰도 가중치·최근 취향 프로필을 **옵션으로만** 구현, 기본값은 기존 동작(pool_policy legacy, missing_p_policy s_only, tie_break track_key, mode fixed). 기본 변경: 기록 없는 '다시 듣기'는 미충족 안내 | PROPOSED | | 데모·합성에서 구조 검증만(실데이터 정확도 미검증). D(interleave)·F(cap_share)는 2차 구조 기준 통과, 채택은 키트 v2(DATA_REQUEST_V2 V1) 평가 후. docs/PIPELINE_AUDIT_SUMMARY.md |
| AU03 | 3.5차 기본 활성화 | pool_policy=fill, missing_p_policy=cap_share(잠정 서비스 보호), tie_break=popularity 를 기본값으로. 장르 중심 추천(genre_focus, 카탈로그 태그만), 조건 우선순위(명시 > 유효성 > 재생 시간 > 목적 > 일반 기본값) | PROPOSED | | 구조 결함 수정·보호 목적이며 실데이터 정확도 개선은 미검증. 기존 값으로 되돌릴 수 있음(legacy/s_only/track_key). docs/PIPELINE_AUDIT_SUMMARY.md |
