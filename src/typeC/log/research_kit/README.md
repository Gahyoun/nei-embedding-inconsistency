# Type C 재현 묶음

## 바로 실행하기

1. 폴더에 압축을 풀고 `python -m pip install -r requirements.txt`를 실행한다.
2. 그 폴더에서 `jupyter lab`을 열고 `TypeC_Data_and_Analysis.ipynb`를 위부터 실행한다. `CERTIFY_SIZES`에서 다시 검증할 크기를 고른다. 그대로 실행하면 여섯 크기를 확인한다. `list(range(4,101))`로 바꾸면 전체 구간을 확인한다.
3. `TypeC_Figures.ipynb`를 실행한다. 앞 노트북이 만든 `typec_generated/typec_measurements.json`을 우선 사용한다. 앞 노트북 없이 열면 `data/typec_measurements.json` 또는 내장 자료를 사용한다. 그린 결과는 `figures/`에 PNG와 PDF로 저장한다.

## 파일과 출처

- `docs/tailed_cycle_proof.md`는 잎 한 점이 붙은 고리의 방정식, 증명 개요, 범위를 정리했다. 첨부 Markdown은 원본 경로에서 다시 읽을 수 없어 이 정리본을 제공한다.
- `original/TypeC_verify.py`와 `original/TypeC_stress_intervals.csv`는 사용자 제공 정수 산술 인증기와 바깥 반올림 응력 구간이다. 원본의 SHA-256과 일치한다. 파일이 없는 곳에서 인증 노트북만 열면 내장한 동일한 인증기와 CSV를 쓴다.
- `data/typec_measurements.json`의 `rank_boundary`, `stress_gap`, `boundary_fit`은 Type C의 고리–꼬리 유한 크기 실험에서 구했다. `chord_threshold`는 고리에 현 하나를 붙인 기존 표다. `chord_sign_checks`의 여섯 값은 세 크기에서 별도로 재계산했다.
- `latent_dimension_counts`와 `swap_jump_counts`는 이전 로그에 기록한 집계값이다. 간선 교환 시도는 크기별 여섯 출발 망에 묶여 있다. `matched_networks`는 실측망 여섯 개와 동일 정점·간선 수의 격자·RGG 비교에서 저장한 결과다.

## 해석과 확장

인증된 고리 계열의 범위는 전체 정점 수 4–100이다. 초입방체의 정확 응력과 Gram rank는 `cube_metric` 및 `cube_checks`에서 확인한다. 4차 모드 분석은 선택한 유한 모드와 고정한 기존 좌표에서의 국소 전개이며, 전역 최적 rank는 별도 인증이 필요하다. `typec_generated/modal_expansion.csv`로 샘플 진폭에서 실제 응력 변화와 전개값을 비교할 수 있다.

원본 좌표나 도판 데이터가 이 묶음에 없었던 기록은 웹 보관 페이지에서 참조한다. 파일 전체는 원래 결과의 모든 재시작 좌표를 포함하지 않는다.

[Type C 본문](https://gahyoun.github.io/Project-NEI/typec.html#c-dimension-summary) · [이전 자료와 검증 기록](https://gahyoun.github.io/Project-NEI/typec-archive.html)
