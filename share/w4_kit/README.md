# HAMO W4 가중치 실험 키트

추천 점수 **R = w·P\* + (1−w)·S\*** 의 가중치 w와 결합 방식을 직접 바꿔 보며 추천 성능을 비교하는 키트입니다.
원본 청취 기록(수 GB) 없이, W4 실험에 들어간 중간 재료만 담았습니다 (약 22MB).

> **팀 내부용입니다.** 공개 저장소·공개 링크에 올리지 마세요. 사용자는 가명이지만 사용자별 청취 결과(정답)가 들어 있습니다.

## 시작하기

```powershell
pip install numpy pandas pyarrow jupyter matplotlib
```

```powershell
jupyter notebook w4_kit_example.ipynb
```

HAMO 저장소의 `uv` 환경을 쓰면 numpy·pandas·pyarrow 는 이미 있습니다. 노트북은 이 폴더 안에서 열어야 `import kit_lib` 가 됩니다.

```python
import kit_lib as kl
g = kl.load("valid")
kl.evaluate(kl.combine(g, w=0.5), g)      # 지속 NDCG@50 = 0.0477 이면 정상
```

## 파일

| 파일 | 내용 |
| --- | --- |
| `w4_kit_example.ipynb` | 예시: 기존 결과 재현 → w 바꿔 보기 → 가변 w → 새 결합식 → test 확인 |
| `kit_lib.py` | 불러오기(`load`), 결합(`combine`, `baseline`, `matrices`), 평가(`evaluate`, `table`) |
| `valid.npz`, `test.npz` | 그룹별: S(후보별 S_a), POP(후보별 청취자 수), 이미 들은 아티스트, 정답 |
| `valid_P1~P4.npz`, `test_P1~P4.npz` | P(사용자×후보 취향 코사인)를 사용자 행 기준 4개로 나눈 것 (업로드 한도 때문). 모두 같은 폴더에 있어야 함 |
| `users.parquet` | 가명 사용자(`v0001`, `t0001`…), 기록량 `n_valid_artist_days`, 프로필 유무 |
| `candidates.parquet` | 후보 아티스트 5,700개: 열 번호, MusicBrainz ID, 이름, S_a, 청취자 수 |
| `manifest.json`, `SHA256SUMS.txt` | 버전·크기·체크섬 |

## 실험 정의 (scripts/run_w4.py evaluate 와 같음)

- **데이터:** ListenBrainz 2023–2025. 기준 시점 2025-01-01 이전 기록으로 취향 프로필과 S_a 를 만듦.
- **후보:** S_a 근거가 있고 태그 벡터가 있는 아티스트 5,700개. 사용자가 기준 시점 전에 이미 들은 아티스트는 제외.
- **정답(주 지표):** 2025-01-01 이후 새로 발견해 31~120일에도 계속 들은 아티스트 (`rel_sustained`). 보조로 새로 발견한 모든 아티스트(`rel_discovered`).
- **지표:** 상위 50개 NDCG@50(주), Recall@50, Hit@50. 정답이 없는 사용자는 평균에서 빠짐.
- **정규화:** 기본은 사용자별 백분위(`norm="pct"`). 원값은 `norm="raw"`.
- **프로필 없는 사용자:** w=0 (S 만), `P_only` 는 S 로 대체.

## 규칙

1. **valid 로 비교·선택, test 는 마지막에 고른 설정만 한 번.** test 를 보며 고르면 결과가 부풀려집니다.
2. 새 설정이 좋다고 말하려면 같은 표 형식으로 valid 와 test 를 함께 보고하고, 인기순(`popularity`)과 비교하세요. 현재 test 에서는 고정 w=0.5(0.0513)가 인기순(0.0520)과 비슷합니다.
3. 결과를 팀 결정 기록(`docs/decision_log.md`)에 남길 때 키트 버전(`manifest.json` 의 `kit`)을 함께 적어 주세요.

## 검증

키트로 다시 계산한 W4 결과 24개 수치(valid 8개 설정 + test 4개 설정 × 지속/발견)가 `docs/results/w4_results.json` 과 모두 일치함을 확인했습니다.

## 출처·라이선스

- 청취 데이터: ListenBrainz (MetaBrainz Foundation), CC0
- 태그: MusicBrainz 아티스트 태그, CC BY-NC-SA 3.0 — 이 키트의 P(취향 점수)와 후보 선정에 쓰였습니다. 비상업 용도, 출처 표시, 같은 조건으로만 재공유.
- 만든 스크립트: HAMO 저장소 `scripts/build_w4_kit.py`
