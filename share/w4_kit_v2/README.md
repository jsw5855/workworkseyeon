# HAMO W4 키트 v2 추가 파일 (팀 내부용)

팀원 데이터 요청(`docs/DATA_REQUEST_V2.md`, `review/pipeline-audit` 브랜치)의 V1·V1b·V2·V3·V4·V5 에 대한 응답이다.
**키트 v1(`hamo_w4_weight_kit_v1`) 위에 얹어 쓰는 파일**이라 v1 폴더도 필요하다. 사용자 순서(`group,row`)와
v1 후보 순서(`col` 0..5699)는 v1 과 같다. 원 사용자 ID·청취 날짜는 없다.

> 사용자별 정답이 들어 있다. 팀 드라이브로만 공유하고 공개 저장소·공개 링크에 올리지 않는다.
> 태그에서 나온 값은 MusicBrainz 태그(CC BY-NC-SA 3.0) 파생물이다. 청취 데이터는 ListenBrainz(CC0).

## 실행 (팀원 러너)

```powershell
.venv\Scripts\python.exe -B scripts\run_kit_v2.py --kit <v1 폴더> --v2-dir <이 폴더> --validate-only
.venv\Scripts\python.exe -B scripts\run_kit_v2.py --kit <v1 폴더> --v2-dir <이 폴더>
```

## 파일

| 요청 | 파일 | 내용 |
| --- | --- | --- |
| V1 | `candidates_v2.parquet` | 기준 시점(2025-01-01) 전 청취자 3명 이상 아티스트 전체(240,013개). **v1 후보 5,700개가 col 0..5699 에 같은 순서**로 있고, 나머지는 artist_key 순. `S_a` 는 `s_observed`(W2 평가판 prior 의 `prior_status == observed`)일 때만 값, 아니면 NaN(μ 로 채우지 않음). 선택 열: `artist_name`, `prior_status`(observed / low_support / unobserved), `in_v1` |
| V1b | `{g}_v2.npz`, `{g}_v2_P1..P8.npz` | v1 과 같은 키(`S, POP, known_*, sus_*, disc_*`)를 v2 후보 열 기준으로. 정답 정의는 v1 과 같음(지속 = LABELED·y=1, 발견 = 기준 시점 이후 새로 들은 아티스트 전체). `P` 는 태그 없는 열·프로필 없는 행이 NaN, 앞 5,700열은 v1 P 와 같은 값. 사용자 행 기준 8조각 |
| V2 | `users_v2.parquet` | v1 열 + `coverage_artist_days`(태그 있는 아티스트의 artist-day 비율), `coverage_listens`(청취 수 비율), `n_artists_pre`, `top_artist_share_pre`(최다 아티스트 청취 비중), `artist_entropy_pre`(청취 수 분포 엔트로피, 자연로그). 선택 열: `n_artist_days_total`(전체 기록량), `n_listens_pre`, `n_valid_listens_pre`(유효 태그 청취 수). 유효 태그 artist-day 는 v1 `n_valid_artist_days` 와 같다. 기준 시점 전 기록이 없으면 비율·엔트로피 NaN |
| V3 | `{g}_P_recent.npz` | **v1 후보 5,700개 기준** `P_30d, P_90d, P_180d, P_hl30, P_hl90, P_hl180` + `n_30d, n_90d, n_180d`(기간 안 유효 태그 artist-day). 식은 `hamo.models.taste_profiles` 를 그대로 사용(창 `[as_of−W, as_of)`, 감쇠 Σ2^(−Δ/h)). 같은 모듈의 full 프로필이 v1 P 와 일치하는 것을 확인함 |
| V4 | `{g}_omitted_truth.parquet` | 사용자별 **v1 후보 밖** 정답 수 `n_sus_outside, n_disc_outside` 와 발견 기준 사유 `n_outside_no_tag`(태그 없음, S 관측) / `n_outside_no_S`(태그 있음, S 미관측) / `n_outside_both`. 세 사유 합 = `n_disc_outside`. 추가 열: `n_sus_inside, n_disc_inside`, `n_*_outside_in_v2`(v1 밖이지만 v2 후보 안) |
| V5 | `prior_eval_alpha.parquet` | W2 평가판 prior `eval_train_users_cap0.99` 전체(449,390 아티스트): `n_valid, k_sustained, n_eff, k_eff, S_a, global_mu, alpha(=100), as_of, version, prior_status`. 다른 α 는 `(k_eff + α·μ)/(n_eff + α)` |
| V5 | `w2_valid_labels.parquet` | W2 valid 정답: `user`(키트 가명, 키트에 없는 사용자는 `w0001`…), `row`(키트 valid row, 없으면 −1), `artist_key, status, y(LABELED 만 값), flag_abnormal` |

`manifest.json` 에 개수·규칙·파일 크기, `SHA256SUMS.txt` 에 해시가 있다. 만든 코드: `scripts/build_w4_kit_v2.py`.
