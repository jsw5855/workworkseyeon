# HAMO — 설계 감사 결과, 개선안 및 구현 로드맵

- 작성일: 2026-12-25 (KST) | 버전: v0.9, 팀 검토용
- 기준 문서: 하모_서비스_설계_인계서(1).md (2026-12-22), Claude Artifact 목업, 1~5차 설계 감사 대화
- 상태: **조건부 진행 / 설계 권고안**. 실제 원본 청취 로그 EDA, 코드 실행, 모델 학습, API 권한 확인 및 팀 합의는 완료되지 않았다.
- 기존 일정(인계서 기준): 12/26 저녁 기능 동결, 12/28 발표. 현재 개발 진행률과 팀원별 가용 시간은 미확인.
- 역할 배정: **팀원이 최종 결정한다. 이 문서는 담당자 이름을 배정하지 않으며, 작업 패키지·선행 조건·완료 기준만 정의한다.**
- 기존 원본 문서는 변경하지 않고 본 문서를 별도 변경 제안으로 관리한다. 팀이 승인한 항목만 구현 명세에 반영한다.

## 0. 의사결정 요약

| ID | 권고안 | 우선순위 | 승인/검증 조건 |
|---|---|---|---|
| C01 | Last.fm-1K 단일 데이터셋 우선 | P0 | 원본 무결성·EDA·사용 조건 |
| C02 | 사용자-아티스트 단위의 장기 재청취 지속성 | P0 | 신규 관측·예측창·관측 부족 정의 검증 |
| C03 | 전체 지속률과 개인 지속 확률을 별도 계산 | P0 | 일반 추천과 발견 기능의 입력 조건 구분 |
| C04 | 무드 후보 필터 후 전체·개인 점수 가중 결합 | P0 | 기존 곱셈 방식과 비교, 점수 척도 검사 |
| C05 | n의 정의를 유효한 artist-day 수로 변경 제안 | P0 | EDA 및 동일 평가 조건의 비교 |
| C06 | 고정/가변 비중, 수축 강도, 원점수/순위 정규화 실험 | P0 | 검증 데이터로 선택, 테스트 봉인 |
| C07 | Python 주도 Hybrid workflow | P0 | 자연어 요청·도구 실행·출력 검증 E2E |
| C08 | 근거 기반 설명과 trace | P0 | 숫자·곡 ID·조건 검증, 시뮬레이션 표시 |
| C09 | 장기 지속성 모델은 핵심, 별도 발견 카드 UI는 후순위 | P0/P1 | 모델 결과를 기존 화면에도 표시 가능 |
| C10 | 발표는 검증 가능한 연구 PoC로 포지셔닝 | P0 | 경쟁 서비스 및 데이터 한계 명시 |
| C11 | 업무 패키지와 인계 계약 고정, 최종 배정은 팀원 | P0 | 팀 확인 후 담당자·시간 입력 |

**성공 기준:** 실제 데이터 기반 지속성 정보와 개인 취향 정보를 추천 엔진에 연결하고, 비교 실험 및 실행 기록으로 그 작동과 한계를 설명한다. 성능 우위와 사업 효과는 실험 전에 보장하거나 주장하지 않는다.

## 1. 과거 프로젝트에서 회수한 수정 경험

과거 대화 및 인계/감사 기록을 검색하여 회수한 사례이며, 모든 원격 커밋을 재감사한 것은 아니다.

| 프로젝트 | 확인된 수정 경험 | 하모 적용 |
|---|---|---|
| Prism | RSS 수집 → TF-IDF 클러스터링 → 검색어 기반 임베딩 검색·이슈 그룹화로 변경. 유사도·최신성·검색어 포함 여부를 랭킹에 반영. 상위 N개만으로 후보를 채우지 않는 개선 제안. 구체적 최종 가중치 실험 기록은 확인되지 않음. | 수집 단위 명시, 후보 검색과 랭킹 분리, 점수 분포·정규화·가중치 실험, 기존 기준선 보존 |
| Prism | Solar 비교 결과의 항목 누락, 프롬프트 보완, 토큰 확인, retry, 캐시. JS 문법 오류로 뉴스 미표시. | 결과 스키마·개수·누락 검증, 오류 복구, 비용/캐시 기록, 화면까지 E2E |
| TRIALOG | LLM 순차 판단에서 Verified State 중심, 근거 추적·UNKNOWN·검증 gate·증분 재평가·Inspector로 변경. 정답이 드러나는 ID의 누수 위험, 진단 기능이 실제 서비스 판단에 연결되지 않는 문제, 통합 테스트와 제출 SHA 검증의 필요성. | 코드가 공식 상태 결정, 데이터 누수 검사, 상태/근거 로그, 실제 UI 결과 검증, PR 통합 후 재검증 |
| ITDA OCR | 고정 300 평가 표본, 701 라벨 리뷰, NONE 정규화, OCR/Parser 오류 분리, 신규 회귀 확인. 속도 개선 가정이 실측과 다를 수 있었음. Fresh clone과 오프라인 실행 검사. | 라벨 검수, 고정 평가 셋·오류 분해·성능/비용 실측·회귀 검증, 재현 환경 |
| 가이드 프로젝트 | LightGBM/XGBoost 및 하이퍼파라미터 비교. Kaggle balanced accuracy 0.94768→0.95003(과거 프로젝트 결과, 하모 성능과 무관). | 단순 기준선부터 비교, 검증 셋 기준 선정, 복잡도 대비 개선 폭 평가 |
| URP | 선행연구와 예측 단위·기간 차이 확인, 라벨 파일럿 후 조건부 진행. | 연구 질문과 조작적 정의의 일치, 선행연구와 차이점 입증 |

공통 규칙: 원본 보존, 검증 가능한 데이터·라벨, 재현 가능한 기준선, 시간/사용자 누수 방지, 가중치 근거 기록, 변화 사례와 회귀 확인, 모듈 계약과 통합 검증, 오류를 성공으로 위장하지 않음.

## 2. 연구와 서비스 포지셔닝

- RQ1: 초기 청취 행동으로 관측 가능한 장기 재청취 지속성을 예측할 수 있는가?
- RQ2: 전체 사용자에서 추정한 지속성 정보가 개인 취향 기반 추천에 추가 정보를 제공하는가?
- RQ3: 유효한 개인 기록량에 따른 가변 가중치가 고정 가중치 또는 개인/전체 단독보다 우수한가?
- 사용자에게 제공하는 기능: 상황·무드·길이 기반 음악 후보와 플레이리스트, 추천 근거, 개인화 비중. 실제 재생 기능은 범위 밖.
- 관측된 재청취는 심리적인 장기 선호의 대리지표이며, 추천이 사용자 만족이나 장기 선호를 인과적으로 높였다고 주장하지 않는다.
- '최초 발견'은 생애 최초 청취가 아니라 충분한 사전 관측 이후 데이터에 처음 나타난 아티스트를 의미한다.

2026년 Spotify Prompted Playlist는 자연어, 개인 청취 이력, 곡별 이유, 수정 및 신규 발견을 제공한다고 공식 발표했다. YouTube Music Ask Music도 무드/상황 기반 라디오 기능을 제공했다. Discover Weekly 역시 개인화 탐색과 일부 사용자 제어를 제공한다. 기존 서비스가 장기 선호를 고려하지 않는다는 근거는 없으며 내부 구현도 미확인이다. 따라서 자연어 플레이리스트나 설명 자체의 독창성, 경쟁 플랫폼 대비 성능 우위를 주장하지 않는다.

**권고 문구:** 하모는 장기 재청취 지속성을 별도의 예측 목표로 정의하고, 전체 청취자의 지속성 패턴과 개인 취향을 결합하는 데이터 기반 음악 추천 에이전트다.

## 3. 데이터 소스 및 전처리 (1차 감사)

### 3.1 소스 채택

| 소스 | 적용 | 판정 |
|---|---|---|
| Last.fm-1K | 지속성, 취향, 평가 | P0. Zenodo 제공자 기록: 992명, 19,150,868행, 2009-05-05까지, 6열. 672.7MB 압축, 비상업 사용 조건 및 인용 필요. 원본 팀 검증 기록은 인계서에 있으나 현 환경에서 파일을 직접 검증하지 않음. |
| Last.fm API | 태그/메타데이터 | 조건부. 공식 API 안내에서 연구·학술 목적 사전 문의 요청. 권한 및 저장 조건 확인 전 무단 대량 호출 금지. |
| Deezer 메타데이터 | 곡 식별/길이 | 조건부. 인계서 호출 성공 기록은 이용 허가가 아님. 약관/접근/저장/필드 확인 필요. 음원 다운로드/재생 제외. |
| MLHD+, ListenBrainz | 추가 검증/최신성 | 후순위, 자료 접근 및 이용 조건 별도 확인. |
| MTG-Jamendo | 태그/무드 보조 검증 | 선택. 라이선스 확인 및 분석 단위 일치 필요. |
| Melon/Spotify/YouTube API, 날씨/캘린더 | 확장 | MVP 제외. |

과거 로그가 현대의 이용자나 한국 20대의 취향을 대표한다고 주장하지 않는다. 1,915만 행은 독립 사용자 수가 아니며 사용자는 992명이다. 동일 사용자의 관측 의존성을 고려한다. 카탈로그가 더 최신이면 역사적 추천 평가용 카탈로그와 현재 시연 카탈로그를 별도 관리하여 미래 출시곡 및 사후 메타데이터 누수를 방지/한계 표기한다.

### 3.2 데이터 구조 및 식별자

원본: user_id, UTC timestamp, artist_mbid, artist_name, track_mbid, track_name. Profile(성별/나이/국가/가입일)은 분석 필수 아님. 필요시 관측 시작 참고용 가입일만 이용.

- raw는 변경 금지, UTF-8 및 6열 파싱 실패는 격리. 행 수, MD5(제공자 TSV: 64747b21563e3d2aa95751e0ddc46b68), 원본/정제 통계를 기록.
- artist_key 및 track_key는 provider ID와 별개인 정규 식별자. MBID 유효성, 이름 정규화 및 MBID-이름 충돌 기록; MBID 결측 행이 동일 아티스트와 분리되지 않도록 확실한 매칭만 병합. 동명·다대다·불명확 매칭은 격리/별도 키, 불확실 표기. track은 artist_key 포함해 곡명 동명 충돌 방지, 버전/커버 구분. 원문 보존.
- 필수 사용자/시간/아티스트 식별 불가 행만 제외 및 사유 기록. 허용된 MBID 결측은 정상 상태로 보존. 완전 동일 행의 중복 제거 정책 검증; 반복 청취를 삭제하지 않는다. 비정상 반복이나 속도는 분포 기반 점검.
- UTC 일자 단위 또는 정확한 시간 단위를 명시적으로 선택. MVP 기준 UTC 일자(half-open observation window)를 제안. 동일 시간 처리 순서를 고정.
- parquet 등 열 기반 중간 산출물, 메모리 절약을 위해 chunk/streaming 사용. 원본이나 대용량 산출물은 git에 넣지 않고 취득·생성 스크립트·manifest만 관리.
- 사용자 식별자 최소 사용, 실제 이력 연동은 제외. 동의 없이 본인/팀원 이력 추가 금지. API key는 환경변수/secret으로 유지.

### 3.3 EDA gate (G1)

다음 표/JSON/그림을 출력한다. 현 시점에는 전부 미측정이다.

1. 파싱 전후 행 수, 결측/유효 ID/중복/충돌, 제외 사유 및 데이터 fingerprint
2. 사용자별 활동량·활동기간·고유 활동일·고유 아티스트/곡·집중도·분포/분위수
3. 아티스트별 청취자 수, 청취일, 롱테일 및 사용자 활동 공백
4. 통합 artist/track key 매칭 품질, 동일명 충돌, 표본 수기 검수
5. 신규 관측 정의별 유효 쌍 수/사용자 수/아티스트 수 및 제외율
6. 초기 창/장기 창/최소 청취일수 후보별 양성률·음성률·관측부족률, 포함/제외 사용자 특성
7. 유효 태그 및 기존 로그-카탈로그 결합 coverage, 후보 가용성
8. 학습/보정/검증/테스트 분할 수, 사용자 중복 및 시간 창 침범 검사

### 3.4 조작적 라벨 및 검열

단위: (user_id, artist_key), t0 = 해당 아티스트 최초 관측일. 기준 가안: 사전 관측 180일, 초기 관찰 t0+0~6일, 예측 t0+31~120일(양끝 포함), Y=1은 서로 다른 2일 이상 대상 아티스트 청취. 즉 날짜를 UTC 기준으로 정의하고 구간을 코드·문서에서 일치시킨다. EDA 후 변경 가능하며 변경 이력 기록.

- 사전 관측의 길이뿐 아니라 실제 유효 활동(기간 내 활동일/기록 분포)을 확인한다.
- 전체 데이터 종료일뿐 아니라 사용자별 관측 종료 및 예측창 활동 정도를 확인한다. Y=1의 관측 증거 및 공통 표본 적격 조건을 분리해 기록하고, Y=0에는 충분한 관측 기회가 필요하다. 관측부족은 UNKNOWN/검열로 표시하고 주 학습에서 제외; 결측을 0으로 둔 민감도는 별도 비교할 수 있다.
- 활동 유지 조건은 미래 관측을 활용한 표본 선정이므로 사용자 활동을 과거 시점에서 예측할 수 있다고 주장하지 않는다. 선택 편향 및 적용 범위를 보고한다.
- 사전 90/180일, 초기 3/7/14일, 예측 31~90/120일, 1/2/3일 재청취 기준 등 후보로 표본·양성률을 파일럿 비교한다. 전 조합의 모델 성능을 최적화하지 않고 개념적으로 타당한 소수만 선택. 라벨은 AUC가 높다는 이유만으로 선택 금지.
- F06은 초기 관찰 완료 이후에만 예측. 7일 모델로 최초 청취 3일째 확률을 보여주지 않는다. 추후 3일 모델은 별도 학습/평가.

### 3.5 누수 차단

피처마다 as_of, feature window, label window를 정의. train/calibration/validation/test를 구분하고 사용자 일반화와 시간 예측을 별도 평가. 시간 평가에서 학습 라벨 종료일이 검증/테스트 예측 기준 시점을 침범하지 않도록 purge. 같은 사용자의 쌍이 나뉘는 시간 실험과 사용자 홀드아웃을 혼동하지 않는다. 사용자 홀드아웃에서는 학습 집단과 테스트 사용자를 분리하고 테스트 사용자 프로필에는 해당 사용자의 기준 시점 이전 기록만 허용.

인기도, S_a, TF-IDF fitting, 후보 선정·정규화 기준, 프로필, 피처 스케일링, 보정 모두 학습 또는 해당 의사결정 시점 이전의 허용 정보만 사용. 테스트 결과를 보고 α·k·모델·라벨을 수정하면 해당 테스트는 더 이상 봉인된 테스트가 아니다. 시연용 페르소나 기준 시점도 명시.

### 3.6 카탈로그

아티스트 태그 기반 무드 추정은 곡의 실제 음향 특성이 아니라 대리지표. 곡 단위 점수/지속률이라고 거짓 표시하지 않는다. 데이터 소스/수집 시점/매칭 상태/label_method를 저장. 곡 길이 결측은 정확한 길이 제약 서비스에서 제외하고 평균값으로 대체하지 않는다. 소규모 파일럿부터 ID, 음반 버전, 곡명, 태그, 길이, 중복, 커버리지, 상황별 후보 수 검증 후 규모 확대. 목표 곡 수 자체보다 후보 충분성과 정확도가 우선. 권한 미확보 시 허용된 메타데이터만 사용; 합성 데이터는 테스트 전용이며 실제 데이터 성능/추천으로 표현 금지.

## 4. 모델링 및 가중치 (2차 감사)

### 4.1 지속성 예측과 전체 지속률 분리

1. 이미 새로 관측된 아티스트를 7일 등 정해진 기간 관찰한 경우 p_sustain = P(Y=1 | 초기 행동, 사전 사용자 특성) 추정. F06에 사용.
2. 미청취 아티스트 및 일반 추천에는 전체 아티스트 지속률 S_a를 사용. 개인 초기 반응이 없는 아티스트에서 p_sustain을 임의 계산하지 않는다.
3. 곡을 선정할 때 S_a는 아티스트 수준 근거임을 명시. 곡별 지속 확률로 표현하지 않는다.

모델 비교: B0 전체 평균, B1 초기 청취 횟수, B2 초기 청취 일수, B3 시점별 인기도, M1 로지스틱 회귀, M2 LightGBM(시간 여유 시). 초기 청취 횟수/일수, 첫날 횟수, 관측창 내 간격, 사전 90일 기록·다양성 등 허용 피처 사용. 식별자 자체는 모델 입력 제외. 결측 간격 등은 별도 결측 표시/정해진 변환. 인기도와 증가율을 사용한다면 시점 이전 정보만 사용.

평가: ROC-AUC, average precision(PR 계열), Brier, calibration curve, top-decile lift, 양성률/표본 수. 사용자 단위 평균 또는 사용자 수준 bootstrap/군집 표준오차로 의존성 고려(표본 수가 허용될 때). 계수는 연관성이지 인과효과가 아님. AUC +0.05는 기존 가정일 뿐 보장/필수 합격선 아님. 단순 모델과 복잡한 모델이 비슷하면 단순 모델 채택. 보정이 필요한 경우 분리된 보정 데이터에서 sigmoid/isotonic 등을 비교하고 최종 테스트에 적용. 확률 검증이 불충분할 경우 숫자 표시 중단/상대 추천 점수로 명시.

### 4.2 전체 지속성 점수: 수축 추정

S_a = (k_a + α μ)/(n_a + α)

- n_a: 해당 아티스트 신규 관측 중 유효 라벨 사용자 수; k_a: 그중 Y=1 수. 동일 사용자 중복 집계 금지.
- μ: 허용된 학습/기준시점 이전 쌍의 전체 지속률.
- α 후보 5, 20, 50, 100(가안); 검증 Brier 등으로 선택. 충분한 시간/표본 시 베타-이항 사전분포 추정 확장.
- n_a=0이면 μ를 사용하고 unknown prior라는 근거 표시. n_a와 k_a를 UI/trace에 보존. 관측 표본이 적은 아티스트가 과대평가되지 않도록 수축.
- 학습/테스트 사용자 또는 예측 시점 이후 라벨로 S_a 생성 금지. S_a는 인기도·품질·곡 지속확률이 아니다.

### 4.3 개인 취향 P

TF-IDF 태그 벡터(비음수, 버전/단어사전 고정) 기반. 비교: raw count, unique listening day, log count. 권고 가안은 사용자별 아티스트 청취일수 d_{u,a}에 log(1+d_{u,a}) 적용하여 태그 벡터 가중 평균:

v_u = Σ_a log(1+d_{u,a}) v_a / Σ_a log(1+d_{u,a})

P_{u,a} = cosine(v_u, v_a). 후보 곡 태그가 별도로 신뢰성 있게 확보되면 확장 가능. 벡터 영/태그 불가인 경우 P=null(0으로 대체하지 않음), 개인화 비중 0 또는 해당 후보의 검증된 폴백 정책을 기록. 태그가 있는 기록 비율, 아티스트 편중도 확인. 최신 취향 감쇠는 후순위.

### 4.4 가변 가중치의 근거 및 실험

w_u = n_u/(n_u+k). 초안의 k=200은 근거 없는 가안. **n_u 정의가 달라지면 k도 재검증**.

권고 n_u = 기준 시점 이전 유효 태그가 있는 artist-day 수 합(같은 아티스트를 하루 100회 들은 것은 1, 다른 10일에 들은 것은 10). 대안 raw events, 고유 아티스트 수, 최근 고정 기간 artist-days. n=0 또는 프로필 미확보 → w=0. n이 실제 프로필 신뢰도를 대표하는지는 검증 대상. n=유효 tag 기록의 분포 분위수(25/50/75%)를 k 초기 후보로 사용한다(양수, 중복 제거). 필요시 고정값을 추가하되 holdout에서 조정 금지. 지수형 w=1-exp(-ln(2)n/k) 대안은 시간 여유 시 비교. 과도한 튜닝 방지.

비교군: 전체만, 개인만(프로필 없는 사용자 처리 명시), 고정 0.25/0.5/0.75, 가변, 가변+정규화. 동일 사용자·기준 시점·후보·정답 및 동일 평가 규칙 사용. 프로필 없는 사용자군은 공통 폴백 적용하거나 별도 보고. 전체 성능 뿐 아니라 기록량 구간별 NDCG@10/Recall@10·coverage 비교. 가변이 개선하지 못하면 고정 채택/결과 정직 보고. w는 점수 결합 계수일 뿐 최종 리스트 곡의 비중이나 실제 인과적 기여도가 아니다.

### 4.5 스코어 정규화와 무드

S(지속률), P(태그 유사도), M(무드 추정 적합도)는 같은 0~1 범위라도 분포/의미가 다름. 상호 교환 가능한 확률로 해석하지 않는다.

A: 기존 R=M[wP+(1-w)S]
B: M 기반 후보 선별 → R=wP*+(1-w)S* (권고)
C: R=λM+(1-λ)[wP*+(1-w)S*] (추가 파라미터; 후순위)

원점수 vs percentile rank(동일 고정 후보집합, midrank 동점, 모두 동일하면 중립 0.5) 비교. 원점수 분포/범위를 보고, 후보 집합이 바뀔 때 순위 정규화 값이 달라진다는 한계를 명시. 비교 실험에서는 후보 풀 고정, 무드 조건의 효과 비교는 별도 수행. known/unknown prior 상태 보존. 점수를 '좋아할 확률'로 표시 금지. weight config는 버전 관리.

무드 추정: valence, energy, acousticness는 태그 기반 추정이며 측정값이 아니다. 요청에 명시/신뢰성 있게 해석한 차원 J만 사용.
M=1 - Σ_{j∈J} β_j |q_j-x_j| / Σ_{j∈J} β_j
초기 β 동일(정책 가안). J 공집합은 무드 필터 미적용 또는 명시 기본값. 태그/무드 결측은 별도 unknown으로 처리, 완전한 일치로 간주 금지. 후보가 부족하면 사용자 명시 제약을 넘지 않는 범위에서 완화 여부 기록. 과거 청취 로그에 상황 정답이 없으므로 무드 매핑은 팀원/사용자 소규모 평가로 별도 검증; 통계 모델 성능과 혼동 금지.

### 4.6 플레이리스트·취향 다이얼·반응

- 기본: 높은 R 후보 중 길이, 곡 중복 금지, 아티스트 연속 금지, 제외 조건 충족. 길이 목표 ±2분(기존 성공 목표); 가능하지 않을 때 실제 편차와 실패 상태 반환. 최종 검증 전 성공 처리 금지.
- Greedy+제약 검사/교체, 부족할 경우 제한된 넓은 탐색. 마지막 곡 추가 후 상한 검사. 상황별 에너지 곡선은 P1; λ(초안 0.6)는 정책 초기값으로 취급, 실제 후보 score와 에너지 적합도의 정규화/검증.
- novelty는 목표 구성 비율, w는 전체/개인 점수 결합 비중. 서로 연결하지 않는다. is_new_track과 is_new_artist는 별도 판정; unknown 매칭을 새 곡으로 단정 금지. 목표/actual/unknown 수를 반환. 반올림·허용 오차 정책 명시. 기본값 30%는 정책값, 근거 있는 학습값 아님.
- 피드백은 P2. 긍정 프로필 업데이트는 단순 규칙 및 테스트; 스킵은 임시 제외 또는 별도 부정 프로필로 처리하여 비음수 벡터 범위와 코사인 해석 보존. 과거 scrobble을 완주·스킵·좋아요로 간주 금지. 반응 가중치 자동 학습은 제외. 시뮬레이션 표시.

## 5. AI 에이전트 및 실행 구조 (3차 감사)

권고: 단일 LLM의 제한된 행동형 에이전트 + Python의 결정적 workflow. 다중 에이전트, 범용 그래프, 벡터 DB는 현재 규모에서 제외. LLM은 자연어 해석/수정과 선택적 설명 및 오프라인 태그 라벨링만 담당. 후보 ID/순위/지속확률/길이/제약 검사는 코드가 수행. Tool calling은 필요 행동에만 사용하고 순서·검증을 코드가 통제. Claude Code는 개발 도구, Claude API는 런타임; 모델 ID, 지원 기능, 실제 비용은 구현 전 공식 문서/소규모 호출로 검증. 이 문서는 특정 모델 버전의 호출 성공을 보장하지 않음.

```mermaid
flowchart TD
  raw[Raw listening logs] --> clean[Parse quality EDA]
  clean --> pairs[As-of pairs labels split]
  pairs --> model[Sustain model prior evaluation]
  clean --> cat[Catalog and profiles]
  user[User request] --> parse[Claude intent parse]
  parse --> verify[Python validate merge state]
  verify --> search[Candidate filter]
  cat --> search
  search --> score[Personal and sustain score]
  model --> score
  score --> rank[Normalize combine weight]
  rank --> build[Playlist constraints]
  build --> check[Final validator]
  check --> explain[Grounded explanation]
  explain --> ui[UI]
  score -.-> trace[Trace]
  check -.-> trace
  ui --> feedback[Optional feedback]
  feedback --> cat
```

### 5.1 요청 상태/변경

요청 계약 예: intent (recommend|modify_playlist|explain), mood/energy/context/duration_min/novelty, exclude_artist_ids, explicitly_set_fields, requires_clarification. 변경 요청은 변경 필드만 반환 후 이전 검증 상태와 병합. 필드 우선순위: 새 명시 조건 > 이전 유지 조건 > 저장 설정 > 표시된 기본값. 인증/사용자 ID, 기록 ID는 Python 세션이 확정; LLM이 임의 결정하지 않음. 불명확/모순은 질문 또는 명시 기본값. 세션마다 user, as_of, profile_version, request_version, model/data/config version.

변경별 재실행: 무드·상황·에너지→검색부터; 가중치→랭킹; 길이/신규 비율→구성(후보 부족 시 검색 확대); 피드백→프로필/재랭킹; 설명 요청→근거 조회. P0는 전체 결정적 재실행 가능; P1에서 필요한 단계만 재실행. 지난 결과는 생성 당시 snapshot으로 보존. 중복 피드백은 event_id로 idempotent 처리. 캐시 키는 기준 시점/데이터/모델/프로필/요청/config 버전 포함.

### 5.2 검증 실패/폴백

| 상황 | 조치 |
|---|---|
| 파서 스키마 오류 | 검증, 제한 retry(가안 1회), 정형 요청 또는 확인 질문 |
| 모호한 요청 | 조건 칩 확인, 모순은 사용자 질문 |
| 프로필 불가 | 전체 기반, 폴백 표시 |
| prior 미관측 | 전체 평균, missing prior 근거 |
| 입력/모델 스키마 불일치 | 실패 상태, 해당 기능 중단. 임의 예측 금지 |
| 후보/길이/novelty 부족 | 제한 완화 또는 미충족 표시, 사용자의 명시 제외는 완화 금지 |
| 설명 오류 | 템플릿 설명 |
| Claude 장애 | 정형 입력 경로 제공, 성공한 LLM 결과로 위장 금지 |
| 외부 메타데이터 장애 | 사전 검증된 사용 허가 카탈로그로만 운영 |

최종 ID는 카탈로그에 실제 존재해야 함. LLM은 점수, 숫자, 실제 청취 행동을 자유 생성하지 않음. 기본 설명은 템플릿, Claude 표현 개선은 선택; 설명 필드와 대조/실패 시 폴백. 프롬프트/외부 태그는 신뢰하지 않는 데이터로 처리. 허용 enum, 범위/ID, 최대 호출 수, 시간 제한 및 스키마 검사. 음원 다운로드/재생은 범위 밖.

### 5.3 Recommendation Trace (P0 로그, P2 전용 UI)

request_id, request/version/as_of, stage, timestamp/elapsed_ms, input summary, output counts, reject_reason, score raw/normalized, prior n/k/status, P/status, w/alpha/config, ranked_ids, selected_ids, constraints target/actual/pass, fallback, errors/retry, API call/token/cost(측정 가능할 때), data/model/profile versions. 원본 전체 이력/개인식별정보/secret은 저장하지 않는다. JSON/CSV 기반 진단; UI Inspector는 필수 아님. 한 실행을 재현/비교 가능하게 한다.

## 6. 다각도 비판 (4차 감사)

실제 현직자 인터뷰가 아닌 관점별 사전 감사.

| 관점 | 공격 질문 | 보완 근거/검증 |
|---|---|---|
| 통계학자 | 992명인데 독립 샘플 수 과장? 라벨 타당? 결측은 왜 음성? | 사용자 그룹·군집 추론, 검열·민감도, 대리지표 명시 |
| 연구자 | 단순 반복 일수보다 나은가? AUC 향상이 추천 효과인가? | 기준선, 분리 평가, ablation, 동일 후보/분할 |
| 현직 추천 엔지니어 | 2009년 데이터·아티스트 대 곡·노출 편향 | 역사적 PoC, as-of 검증, 아티스트 근거 표시, 최신 데이터 후속 |
| 데이터 엔지니어 | ID 중복/매칭·권한·카탈로그 갱신·장애 | canonical key, 품질 게이트, 오프라인 산출물, 허용 데이터 |
| AI/소프트웨어 엔지니어 | LLM 환각·복잡도·상태·버전·속도 | Python control, schema/trace, retry/fallback, real E2E |
| 음악 이용자/PM | Spotify에 있는데 왜 하모? 새 음악을 못 찾게 되나? | 탐색·활용 균형 가설 검증, 다이얼, 설명/추천 비교, 커버리지 |
| 사업가 | 독립 앱의 마찰/권리/데이터 확보/비용? | 검증 PoC, 향후 보조 큐레이터 또는 B2B 가능성에 한정. 수익 모델/유료 의향 미입증 |
| 심사위원 | 기간·가중치 근거? 자율성? 실제 장기효과 입증? | 가정/실험값 분리, 제한적 에이전트, 중간지표와 장기효과 구분 |

발표 방어: 경쟁 서비스와 동일 기능 인정, 비상업 데이터 조건, 태그 기반 무드 추정, 미관측과 미선호 구분, 모델과 추천의 실험 결과 각각 보고. 사용자 평가가 가능하면 동일 상황의 순서 무작위/블라인드 비교, 설명 유용성, 제어 편의, 추천 적합성 조사. 소표본 탐색적 평가로 표기. 실제 장기 효과는 장기 추적/A-B 시험 필요.

## 7. MVP 기능 우선순위 (5차 감사)

| 등급 | 포함 |
|---|---|
| P0 (핵심) | Last.fm-1K 정제/EDA/라벨/분할, 지속성 모델과 prior, 개인 취향, 가중치 비교, 검증된 카탈로그/후보검색, 자연어 기반 F01+F02 기본 추천/길이, 근거 템플릿, trace, 테스트. F06 모델 및 최소 분석 결과 표시. |
| P1 (P0 후) | F03 다이얼, F06 독립 발견 카드, 후속 수정 요청, 상황별 energy curve, 가중치 시각화, 소규모 사용자 평가. |
| P2 (여유) | F04 축소 긍정 피드백·로그 replay, 주간 요약, Inspector UI, F05 브리핑 목업, MLHD+ 외부 검증, LightGBM/보정 방법 확장 등. |
| P3 (제외) | 실제 계정/음원 재생·저장, 캘린더·날씨 실연동·푸시, 자동 반응별 가중 학습, 멀티 에이전트, ALS/딥러닝/생존분석 확장. |

F06 모델은 P0, 카드 UI는 P1. 개인화 가변 함수는 검증 대상이지 성능에 관계없이 강제할 기능 아님. P0의 검증·안전한 폴백·근거는 생략하지 않는다. 검증 결과에 따라 P0 서비스 표시 범위를 축소하는 것은 가능하되 미구현/미검증 명시.

제외 순서: 외부 연동 → 브리핑/주간 요약 → Inspector UI(로그는 유지) → 실시간 피드백 → 추가 데이터/복잡 모델 → 복잡한 energy 최적화 → 발견 카드 별도 화면(분석 결과 기존 화면에) → 고급 후속 대화. 기본 자연어 신규 요청·추천 계산·제약 검사·E2E는 유지.

## 8. 개발 작업 패키지 (담당자 미배정)

팀원은 실제 가용 시간에 따라 패키지 병합/분할 및 책임자를 정한다. 한 패키지의 완료는 코드 존재가 아니라 입력부터 출력을 재현하고 검증하는 것을 의미한다.

| WP | 작업 | 선행 | 산출물 | 완료 기준 |
|---|---|---|---|---|
| W0 | 원본/권한/환경 확인, repo 준비, schema/config 계약 | 없음 | manifest, README, env.example, 계약 문서 | 파일/버전/사용 조건 확인, 실행환경 명시, 원본/secret git 제외 |
| W1 | 파싱·식별자·EDA | W0 | events.parquet, mappings, quality report | G1 및 행수/매칭/결측/충돌 감사 |
| W2 | 라벨·분할·피처·기준선/모델·prior | W1 | pairs, splits, model, prior, metrics | 관측 부족 분리, as-of 검증, 기준선 대비 결과, 보정/한계 기록 |
| W3 | 카탈로그·태그·무드 | W0, W1의 key mapping | catalog.parquet, artist_mood, mapping audit | 권한 확인, 샘플 매칭 검증, 유효 길이·ID·태그, coverage 보고 |
| W4 | 개인 취향·랭커·가중치 실험 | W1,W2,W3 | profiles, ranker.py, weights config, ranking metrics | 후보 고정 비교, 결측/폴백, 임의 수치 금지 |
| W5 | 기본 플레이리스트 및 validator | W0 계약, W4 출력 | playlist.py, tests | 유효 ID·제약·목표/실제 길이/novelty·실패 이유 반환 |
| W6 | Claude 파서·오케스트레이터·근거 설명 | W0 계약, W4,W5 통합 | agent.py, schemas, prompts, trace | 구조화 요청, 상태, 오류복구, 템플릿 폴백, API 실패 테스트 |
| W7 | 최소 UI | W0 계약(스텁 가능), W6 실제 연결 | app.py 또는 합의 stack | 기본 페르소나/자연어/결과/근거, 실제 trace·점수 연결, mock 표시 |
| W8 | 통합 회귀·평가·시연·문서 | W1~W7 | reports, tests, demo scripts, README | fresh clone, 고정 시나리오, seed/hash/commit, 실제 LLM+데이터 E2E, 발표 주장-증거 일치 |

W2와 W3는 key 계약 후 병렬, W5/W6/W7은 합성 fixture로 조기 개발 가능하지만 실제 통합 완료로 간주 금지. W4는 실제 W2/W3 산출물 필수. 팀원이 책임과 가용 시간 확정. W8 통합 확인 담당도 팀원 배정.

### 8.1 파일 계약 (권고, W0 승인 후 고정)

| 파일 | 필수 열/내용 |
|---|---|
| events.parquet | user_id, ts_utc, day_utc, artist_key, track_key(nullable), original artist/track name, original MBID, mapping_status |
| artist_mapping.parquet | source_id/name, artist_key, mapping_status, method, confidence/검수 상태 |
| pairs.parquet | user_id, artist_key, t0, as_of, observation_end, label_end, y(nullable), eligible/status/reason, feature columns |
| splits.parquet | pair_id or keys, split, cutoff/as_of, split_version (사용자·시간 평가별 명확 구분) |
| artist_prior.parquet | artist_key, n_valid, k_sustained, global_mu, alpha, S_a, as_of, split/version |
| catalog.parquet | track_key, artist_key, title, artist_name, duration_sec, source/source_id, match_status, tags, mood_source, valence/energy/acousticness(nullable), mood_confidence, version |
| profiles.parquet | user_id, as_of, n_valid_artist_days, tag_vocab_version, profile_vec, coverage, profile_version |
| model artifact + manifest | 모델/피처 스키마/학습 및 보정 분할/버전/hash/선정 결과, predict API |
| ranker config + metrics | score formula/version, normalization, n/k/alpha, experiment split, selected/fallback policy |
| trace.jsonl | 실행별 단계·근거·제약·버전·오류 기록 |

새 스키마는 기존 인계서의 artist/name/id 및 preview_url 불일치를 해소하기 위한 권고. preview_url은 제외. nullable은 임의 0 대체 금지. parquet/list dtype 등 구현 합의. 모델 파일은 신뢰된 생성 경로만 load.

### 8.2 Python 인터페이스 가안

```python
parse_request(text, prior_state) -> ParsedRequest
validate_merge(parsed, previous_state, settings) -> RequestSpec
search_candidates(spec, catalog, as_of) -> CandidateSet
score_and_rank(spec, candidate_set, profile, prior, config) -> RankedCandidates
build_playlist(ranked, spec, config) -> PlaylistResult
validate_playlist(result, spec, catalog) -> ValidationReport
explain(result, grounded_evidence) -> Explanation
predict_sustain(features, model_manifest) -> SustainPrediction
```

입출력은 typed/pydantic/dataclass 등 팀 합의. 오류는 status/code/reason. track IDs는 검증된 catalog 결과에서만. RankedCandidates의 필수 근거: track_key, artist_key, S_raw/P_raw/M_raw, S_norm/P_norm, w, R, prior_support, tag_overlap, is_new_track/is_new_artist (nullable), reason/status. PlaylistResult: selected_ids/order, duration_target_sec/actual_sec, novelty_target/actual/unknown, constraints, relaxations, trace_id. 발견 예측 확률은 별도 객체에서만 제공.

## 9. 압축 일정 및 Gate

현재 날짜와 기존 12/26 기능 동결을 기준으로 한 제안이다. 실제 진척 미확인 상태에서 몇 인일이 필요하다고 보장하지 않는다. 이미 완료한 산출물은 매번 재구현하지 말고 Gate 검수 후 재사용한다.

| 단계 | 우선 시점 | 통과 조건 |
|---|---|---|
| G0 계약/현황 | 즉시 | 팀 실제 repo/데이터/권한/가용시간 파악; 스키마·config·MVP 승인 |
| G1 데이터 | 12/25 우선 | W1 EDA 및 라벨/분할 정의 승인, W3 매칭 파일럿·권한 확인 |
| G2 분석 | G1 후 즉시 | 최소 baseline/logistic+prior, 고정/가변 비교, 결과/한계 저장 |
| G3 서비스 통합 | G0 계약 기준 병렬 개발, G2 후 실데이터 연결 | Python CLI부터 E2E; 자연어/기본 플레이리스트/근거/trace |
| G4 기능 동결 | 기존 12/26 저녁 | P0 실데이터·실제 API E2E 및 실패 경로, 미충족 기능 제외 목록 |
| G5 발표 준비 | 12/27 | 시연 리허설, 결과표·한계·출처 확인, fresh clone 제출 SHA 테스트 |
| 발표 | 기존 12/28 | 실제 구현/실험과 주장 일치 |

Gate 실패 시 업무 범위 재협의: 데이터 없으면 합성 테스트만 가능, 실제 실험 또는 서비스 결과라고 주장 금지; 랭킹 실험 미완료면 검증 가능한 baseline 정책으로 동작하되 가변 우위 주장 금지; 모델 보정 실패면 확률 노출 중단; API 불가면 정형 입력 경로만 표시하고 실제 LLM E2E 미검증 명시. 기능 동결 이후 P2/P3 추가 금지, P0 버그만 수정 및 재검증.

## 10. 평가 및 수용 테스트

### 10.1 비교 실험 보고 양식 (전부 미실행)
| 모델 | AUC | AP | Brier | Lift | 사용자 수/쌍/양성률 | 비고 |
|---|---|---|---|---|---|---|
| 전체 평균 / 청취횟수 / 청취일수 / 인기도 | TBD | TBD | TBD | TBD | TBD | 기준선 |
| 로지스틱 회귀 | TBD | TBD | TBD | TBD | TBD | 모델 |
| LightGBM (가능 시) | TBD | TBD | TBD | TBD | TBD | 확장 |

| 정책 | NDCG@10 / Recall@10: 기록부족 | 중간 | 풍부 | 전체 | 후보 coverage/diversity |
|---|---|---|---|---|---|
| 인기도 | TBD | TBD | TBD | TBD | TBD |
| 전체 지속성 | TBD | TBD | TBD | TBD | TBD |
| 개인 취향 | TBD | TBD | TBD | TBD | TBD |
| 고정 비중 후보 | TBD | TBD | TBD | TBD | TBD |
| 가변 비중 후보 | TBD | TBD | TBD | TBD | TBD |
| 가변 + 정규화 | TBD | TBD | TBD | TBD | TBD |

추천 평가에는 as-of 이전에 가용한 동일 후보 universe 사용. 미래 청취 여부는 implicit feedback이므로 미청취를 실제 비선호로 단정 금지. 후보에 없는 미래 positives는 coverage/누락으로 보고, 필요시 카탈로그 조건부 성능과 전체 성능 구분. 새 아티스트 발견과 기존 취향 반복은 별도 평가 가능. 지속적 발견 평가는 충분히 성숙한 발견 후 지속 라벨을 별도 정의하고 노출 정보 없는 역사적 대리지표임을 보고. 무드·사용 만족·장기 서비스 효과는 이 지표로 입증 불가.

### 10.2 핵심 시나리오

| T | 입력/상황 | 검증 |
|---|---|---|
| T01 | 기록 부족 페르소나, 비 오는 퇴근 30분 | 전체 기반/폴백 명시, 유효 곡·길이 검증 |
| T02 | 기록 풍부 페르소나 동일 요청 | 실제 개인 프로필 점수 변화, w 및 근거 trace |
| T03 | 러닝 45분 | 가능한 실제 길이와 다양성/에너지(구현 시) |
| T04 | 집중 120분 | 길이 상한, 후보 부족 명시 |
| T05 | 더 밝게 | 이전 길이 유지, 변경 조건만 적용(P1) |
| T06 | 새 곡 70% | 목표와 실제 비율, unknown 분리(P1) |
| T07 | 아무거나 또는 모순 | 기본값 표시/확인 질문, 명시 조건 보존 |
| T08 | 카탈로그 부족/모델 파일 불일치 | 미충족 상태 또는 중단, 하지 않은 계산 주장 금지 |
| T09 | 프롬프트 주입/무관 요청 | 허용 enum/도구, 없는 ID 추천 금지 |
| T10 | 설명 API 실패 | 근거 템플릿 폴백 |
| T11 | persona no tag, prior unobserved | P=null/전체 폴백, prior support 명시 |
| T12 | 중복 ID, 불명확 매칭 | 부정확 추천 및 중복 방지 |
| T13 | 7일 관찰 미완료 | p_sustain 미표시 |
| T14 | 고정 fixture w/k/alpha 변경 | 예상 점수 및 순위 변화, 회귀 확인 |
| T15 | fresh clone/실제 LLM 호출/오프라인 데이터 로드 | 재현 가능한 설치, 실제 저장소 commit/hash와 E2E 결과 |

합격 조건: 추천 ID 100% 검증 카탈로그, 중복곡 0, 동일 아티스트 연속 0(필수 정책), 사용자 제외조건 위반 0, 숫자 및 설명 근거 일치. 길이 목표 ±2분 달성률은 실제 결과로 보고(불가 시 명시). 추천 단계/실제 API 성공률, 처리 시간 및 비용 기록. 10초 목표는 기존 가정으로 실측시 보고. 테스트 통과 수는 최종 통합 SHA 기준.

## 11. Git/worktree 및 Claude Code 개발 규칙

저장소 URL/현재 branch/상태 미확인; 이 문서 작성으로 repo 생성, worktree 생성, 커밋, push, merge를 수행하지 않았다.

- 원격 URL, 현재 main SHA, 미커밋 변경, 기존 worktree 확인 후 팀원 승인된 새 작업 경로와 branch 사용. 기존 미커밋 변경 강제 삭제/덮어쓰기 금지.
- docs에 원본과 감사 제안, 승인된 decision log/contract/config schema 보존. 패키지 명/PR scope/테스트 명시. 작은 커밋, 변경 전후 비교, 병합 순서 선행 의존성 준수.
- dataset/model/result manifest: checksum, Git SHA, seed, package versions, split/config/version, 생성일 및 실제 파일 경로. API cache에는 허용된 메타데이터만, 키/사용자 원본/음원 금지.
- PR 통합 후 최신 통합 브랜치에서 단위·계약·회귀·E2E 다시 실행. release/demo SHA 및 fresh clone 검증. 기존 출력 덮어쓰기 금지, 실행 ID별 저장.
- Claude Code에는 W0 승인된 계약을 먼저 제공하고 WP 하나씩 구현 요청. 분석 정의/가중치/평가 분할 변경을 자체 확정하지 말고 변경 요청으로 기록. 합성 fixture로 계약 검사 가능, 실제 성능으로 보고 금지.

### Claude Code 공통 지시 (복붙용)

1. 현재 repo/branch/worktree/미커밋 상태와 해당 WP 선행 산출물을 먼저 보고한다. 기존 구현을 덮어쓰거나 대량 리팩터링하지 않는다.
2. 승인된 명세/스키마/시점/분할/config를 검토하고 변경 필요 사항은 근거와 대안을 제시한다. 승인 전 변경 금지.
3. 해당 WP만 구현하고 테스트·실행 명령·입출력·샘플 결과·누락/실패·변경 파일·소요 시간·비용을 보고한다.
4. 실제 데이터/모델/LLM/fixture를 구분한다. 데이터가 없으면 합성 테스트만 하고 실제 실험 결과를 만들어내지 않는다.
5. 결과의 ID·라벨·점수·제약을 코드로 검증한다. 테스트 성공을 실제 통합 성공으로 혼동하지 않는다.
6. 사용자 명시 없이 commit/push/merge/deploy 또는 외부 API 대량 요청하지 않는다. 비밀 값 출력/커밋 금지.

## 12. 팀 합의 요청 목록

- 현재 repo와 개발 진척, 원본 로그 및 태그/카탈로그 접근 권한, 실질적 남은 시간
- 최종 MVP 및 P1/P2 제외 기준
- artist_key/track_key/schema 및 메뉴/시연 기능
- 신규 관측 정의, 관찰/예측창, 관측 부족 기준, 사용자/시간 split
- n의 정의, k/alpha grid, score 정규화 및 선택 지표, 프로필 결측 폴백
- 신규 곡 vs 신규 아티스트 정책 및 길이/다양성 제약
- 모델 보정 및 확률 노출 기준, 발견 카드 표시 범위
- 사용자 평가, 자료 사용/보존 범위 및 발표 문구
- 업무 패키지 담당, 리뷰 담당, 통합 책임, 기능 동결 및 시연 commit

담당자 및 승인 일자는 팀원이 기입한다. 모든 수치 가안은 status=PROPOSED로 유지하며, 승인 후 CONFIRMED, 실험 검증 후 VALIDATED로 기록한다. 미검증 항목을 완료로 표기하지 않는다.

## 13. 변경 이력 (원본 대비)

| 분류 | 원본 | 감사 권고 |
|---|---|---|
| D01–D13 | Last.fm-1K 외 다수 후보, MBID 또는 이름, 전체 종료일 검사 | 단일 dataset 우선, canonical ID, 관측 부족 분리, 누수 방지, 파일럿 카탈로그, 품질 manifest |
| W01 | n=누적 상호작용, k=200 | 유효 artist-day 후보, 데이터 분포 기반 k 실험 |
| W02 | α=20 | prior support 기록, 검증 기반 수축 |
| W03 | 무드 곱셈 가중합 | 무드 필터+가중합 권고, 기존과 비교·정규화 검증 |
| W04 | 지속성 모델 확률/추천 점수 | p_sustain, S_a, R의 의미·입력·표시 분리 |
| W05 | 좋아요/스킵 가중 EMA | 규칙값 명시, 긍정/부정 분리, 후순위 |
| A01–A13 | Claude tool loop | Hybrid, 코드 제어, typed state/근거/trace/fallback·실제 E2E |
| R01–R12 | 장기 선호 중심의 경쟁 차별성 가정 | 현대적 경쟁 기능 확인, 연구 PoC, 인과·일반화·사업성 주장 제한 |
| MVP | 6기능 중 여러 화면 우선 | 분석·검증·기본 추천 P0, 카드/다이얼/고급 UX P1, 기타 축소/제외 |

## 14. 출처 및 확인 범위

- 기준 인계서: 하모_서비스_설계_인계서(1).md, 사용자 제공, 2026-12-22. 목업: https://claude.ai/artifact/9mgUEfmfMfPNMuJAfdYAdE#page-dcb81aee8d83 (공개 artboard 5개 확인; 실구현 아님).
- Last.fm-1K 공식 제공자: https://doi.org/10.5281/zenodo.6090214 (Zenodo; 비상업, 원본 통계와 MD5).
- Last.fm API 사전 문의 안내: https://www.last.fm/zh/api (연구·학술·상업 목적 사전 문의; 약관 전문은 도구 접근 불가로 미검증).
- Spotify Prompted Playlist: https://newsroom.spotify.com/2026-01-22/prompted-playlists-expansion/ , https://newsroom.spotify.com/2026-02-23/prompted-playlist-prompts-to-try/ , https://newsroom.spotify.com/2026-01-28/music-discovery-features/
- Spotify Discover Weekly: https://newsroom.spotify.com/2025-06-30/discover-weekly-turns-10-celebrating-100-billion-tracks-streamed-and-a-decade-of-personalized-discovery/
- Spotify 탐색 연구: https://www.research.atspotify.com/2022/7/the-dynamics-of-exploration-on-spotify
- YouTube Ask Music: https://blog.youtube/inside-youtube/2024-in-youtube-ai/
- 확률 보정 예제: https://scikit-learn.org/stable/auto_examples/calibration/plot_calibration.html
- 사용자 그룹 분할: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
- Jeunen et al. (2018), Fair Offline Evaluation Methodologies for Implicit-Feedback Recommender Systems with MNAR Data: https://adrem.uantwerpen.be/bibrem/pubs/OfflineEvalJeunen2018.pdf
- 과거 프로젝트 사례: Prism v2 PRD/아키텍처 및 과거 대화, TRIALOG 2026-11 통합로드맵·감사·Inspector, ITDA OCR 9월 평가/라벨/제출 기록, 가이드 프로젝트와 URP 대화. 회수된 기록에 근거하며 모든 commit/실험 원문을 직접 재감사하지 않음.
- Deezer 이용 약관·MLHD+ 최신 접근·LLM 모델 ID 및 비용·실제 코드/데이터 진척은 이번 문서에서 독립적으로 확정하지 않음.

**최종 상태: 팀 합의용 설계 감사 및 구현 로드맵. 실험 결과는 TBD, 실제 구현/배정/커밋은 진행하지 않았다.**
