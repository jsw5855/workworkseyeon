# HAMO

장기 재청취 지속성(전체 청취자 패턴)과 개인 취향을 결합하는 데이터 기반 음악 추천 에이전트 — 검증 가능한 연구 PoC.

설계 근거: [docs/audit_roadmap_v0.9.md](docs/audit_roadmap_v0.9.md) · 결정 기록: [docs/decision_log.md](docs/decision_log.md) · 진행 상황: [docs/PROGRESS.md](docs/PROGRESS.md) · 발표 정리: [docs/PRESENTATION.md](docs/PRESENTATION.md)

## 설치

```bash
uv sync
cp .env.example .env   # 키는 .env 에만
uv run pytest
```

## 데이터 (git에 넣지 않음)

1. Zenodo에서 Last.fm-1K 다운로드: https://doi.org/10.5281/zenodo.6090214 (비상업, 인용 필요)
2. 압축 해제 후 `data/raw/` 에 TSV 배치
3. 무결성 확인: `uv run python scripts/verify_raw.py data/raw/userid-timestamp-artid-artname-traid-traname.tsv`
   → `data/raw_manifest.json` (MD5·행 수·6열 파싱 실패 수)

### 보조 데이터: ListenBrainz (CC0, 스트리밍 시대 검증용)

전체 덤프(~107GB)는 사용자 단위로 묶여 있어 날짜로 잘라 받을 수 없다. 앞 10GB만 Range로 받아
사용자 표본(user_id 앞쪽)의 2023-01-01 ~ 2025-12-31 기록을 추출한다.

```bash
curl -L -r 0-10737418239 -o data/raw/listenbrainz/listens-2852-head10G.tar.zst \
  https://data.metabrainz.org/pub/musicbrainz/listenbrainz/fullexport/listenbrainz-dump-2852-20261215-000003-full/listenbrainz-listens-dump-2852-20261215-000003-full.tar.zst
uv run python scripts/extract_listenbrainz.py data/raw/listenbrainz/listens-2852-head10G.tar.zst data/interim/listenbrainz_2023_2025
```

출처·해시: `data/raw/listenbrainz/raw_manifest.json`, 추출 통계: `data/interim/listenbrainz_2023_2025/_manifest.json`

## 구조

```
configs/default.yaml   모든 수치 가안 (status=PROPOSED)
src/hamo/contracts.py  parquet 파일 계약 + 검사기 (§8.1)
src/hamo/schemas.py    런타임 객체 계약 (§5.1, §8.2)
src/hamo/trace.py      Recommendation Trace JSONL (§5.3)
src/hamo/data/         W1 정제·식별자 (events.py)
src/hamo/labels/       W2 신규 발견 쌍·라벨·분할 (pairs.py)
src/hamo/models/       W2 전체 지속률 S_a (prior.py), p_sustain 모델·지표 (sustain.py)
src/hamo/catalog/      W3 MusicBrainz 태그 추출·매칭·TF-IDF·무드(tags.py), 곡 카탈로그(tracks.py)
configs/mood_lexicon.yaml  W3 태그→무드 사전 (PROPOSED, 팀 검수 대상)
scripts/               취득·검증·실행 스크립트
docs/                  로드맵, 결정 기록, 데이터 안내(DATA_GUIDE), 결과(w2_results, w3_results)
data/ artifacts/       산출물 (gitignore)
```

## W2 실행 (지속성 라벨·모델)

W1 정제 결과(`data/processed/<ds>/events.parquet`)가 있어야 한다. 결과 해설: [docs/w2_results.md](docs/w2_results.md)

```powershell
uv run python scripts/run_w2.py build lastfm1k       # 약 5초
uv run python scripts/run_w2.py build listenbrainz   # 약 15초
uv run python scripts/run_w2.py evaluate             # 약 1분, docs/results/w2_results.json 생성
```

## W3 실행 (태그·무드·카탈로그)

MusicBrainz JSON 덤프 `artist.tar.xz`(1.79GB, 20261223-001001)를 `data/raw/musicbrainz/`에 받아야 한다.
태그·장르는 **CC BY-NC-SA 3.0** — 파생 파일은 git에 넣지 말고 출처를 표시한다. 결과 해설: [docs/w3_results.md](docs/w3_results.md)

```powershell
uv run python scripts/build_catalog.py extract   # 약 3~4분, data/interim/mb_artists.parquet
uv run python scripts/build_catalog.py tags      # 약 1분, 매칭·태그
uv run python scripts/build_catalog.py build     # 약 3분, 벡터·무드·catalog.parquet + docs/results/w3_results.json
```

## W4 실행 (개인 취향 P·가중치 실험)

W2·W3 산출물이 있어야 한다. 결과 해설: [docs/w4_results.md](docs/w4_results.md)

```powershell
uv run python scripts/run_w4.py build      # 약 30초, profiles.parquet + user_known_items.parquet
uv run python scripts/run_w4.py evaluate   # 랭킹 비교 → docs/results/w4_results.json
```

## 음악 비서 실행 (에이전트 + UI)

구조: [docs/agent_backend.md](docs/agent_backend.md), 화면 기능: [docs/PROGRESS.md](docs/PROGRESS.md) 4장. 데이터는 있는 것만 「설정」에 나온다: 실데이터(`data/processed/`, 이 PC에만 있음) → 데모 데이터(`demo/data/`, 저장소에 포함된 4.4MB 묶음, [demo/README.md](demo/README.md)) → 합성 데이터. 클론만 해도 데모 데이터로 바로 써 볼 수 있다.

```powershell
uv sync --extra ui
uv run streamlit run app/hamo_app.py
```

Claude 연결은 「설정」의 토글(기본 꺼짐). 켜려면 `ant auth login` 또는 `ANTHROPIC_API_KEY` 가 필요하다.

### 공유 화면 (Streamlit Community Cloud)

팀원이 설치 없이 링크로 써 보고 피드백을 남기는 용도. 데모 데이터로 돈다.

1. https://share.streamlit.io 에 GitHub 계정으로 로그인 → **Create app** → *Deploy a public app from GitHub*
2. Repository `jsw5855/workworkseyeon`, Branch `main`, Main file path `app/hamo_app.py`
3. Advanced settings에서 Python 3.11 선택 → Deploy (의존성은 `app/requirements.txt`)
4. (선택) Claude 연결: Advanced settings → Secrets 에 `ANTHROPIC_API_KEY = "..."` — 공개 앱이라 누구나 호출할 수 있으니 사용량 한도를 걸어 둔 키만 쓴다.

화면 안에서: 「설정」 → **피드백**에 의견을 적고 **GitHub 이슈로 보내기**(내용이 채워진 이슈 작성 화면이 열림).
기억("메탈은 빼줘")은 데모·합성 데이터에서는 브라우저 세션마다 따로 저장되고, 클라우드 앱이 다시 시작되면 사라진다.

## 작업 패키지 (담당자는 팀이 결정)

| WP | 작업 | 선행 |
| --- | --- | --- |
| W0 | 원본/권한/환경, 계약 | — (이 골격) |
| W1 | 파싱·식별자·EDA → events.parquet (완료, PROPOSED) | W0 |
| W2 | 라벨·분할·모델·prior (1차 완료, PROPOSED) | W1 |
| W3 | 카탈로그·태그·무드 (1차 완료, PROPOSED) | W0, W1 key |
| W4 | 개인 취향·랭커·가중치 실험 | W1–W3 |
| W5 | 플레이리스트 + validator | W0, W4 |
| W6 | Claude 파서·오케스트레이터·설명 | W0, W4, W5 |
| W7 | 최소 UI | W0, W6 |
| W8 | 통합 회귀·평가·시연 | W1–W7 |

W5–W7은 합성 fixture로 먼저 개발 가능하나 실제 통합 완료로 간주하지 않는다.
