# Type C 지름길의 수직 곡률

`curvature.jsonl`은 정사각 격자, Type A 실측망, RGG에서 계산한 세 단계의 수직 곡률이다. Python, NumPy, SciPy, NetworkX, Matplotlib, Jupyter가 필요하다. 두 노트북에서 계산과 시각화를 각각 실행할 수 있다.

## 수치와 출처

- `c0`, `c_fixed`, `c_relaxed`는 기존 최저 수직 모드의 세 단계 곡률을 정점 수 `n`으로 나눈 값이다.
- `direct`, `relax`, `delta`는 거리 단축 직접항, 평면 재배열항, 두 항의 합이다. `relax_unchanged`는 최단거리가 유지된 쌍의 재배열항이다.
- `lambda1`은 재최적화 배치의 새 최소 수직 고유값을 `n`으로 나눈 값이다. `lambda_delta`는 이 값에서 `c0`를 뺀 값이다. `alignment`는 두 최저 모드 내적의 절댓값이다.
- `grad`는 각 단계의 최대 평면 기울기 성분을 `n * mean(D)`로 나눈 값 중 큰 값이다. `balance`는 쌍 합으로 계산한 변화량과 항별 합의 차이다. `valid`가 참인 결과에서 `delta < -1e-8`을 연화로 기록했다.
- `sources.json`은 Type A에서의 정점·간선 수, 공개 파일에서 다시 센 값, 해당 파일 URL과 SHA-256을 기록한다. Type A 수치와 일치한 자료를 사용했다. 비용은 모두 단위로 통일했다. USAir97은 Type A와 비용 정의가 다르다.
- `scope=subset`은 무작위 시작점 BFS의 유도 연결 부분망이다. 같은 `name, seed`의 부분망은 크기별로 중첩될 수 있다. `scope=whole`의 두 지름길은 같은 초기 배치를 공유한다.
- `rgg_rule=log-degree` 두 모형은 같은 크기별 간선 수를 사용한다. `fixed-degree`는 별도 MST 대조군이며 `N=36`의 일부 표본을 로그 차수 표본과 공유한다.

## 다시 계산

공개 원본은 `sources.json`의 항목을 이용해 `typec_multiscale_sources/<name>.zip`에 둔다. 일치하지 않은 네 파일의 계산은 코드에서 건너뛴다. 기존 Type C 카탈로그의 일곱 망은 `typec_atlas_catalog.json`에 들어 있다.

아래 명령을 압축을 푼 폴더에서 실행한다. BLAS를 한 스레드로 제한하면 여러 실험을 동시에 실행하기 편하다.

```text
python typec_multiscale_curvature.py grid grid.jsonl
python typec_multiscale_curvature.py rgg-mst mst.jsonl --n 36 64 100 196 400 625 1024 --repeats 8
python typec_multiscale_curvature.py rgg-radius radius.jsonl --n 36 64 100 196 400 625 1024 --repeats 8
python typec_multiscale_curvature.py rgg-fixed fixed.jsonl --n 36 64 100 196 400 625 1024 --repeats 6
python typec_multiscale_curvature.py real-whole empirical.jsonl
python typec_multiscale_curvature.py real-subset small.jsonl --repeats 2
python typec_multiscale_curvature.py real-subset-wide large.jsonl --repeats 3
python typec_multiscale_plot.py curvature.jsonl --output TypeC_Multiscale_Figure.pdf
```

보고서와 그림을 같은 폴더에 둔 뒤 `tectonic TypeC_Multiscale_Curvature.tex`로 다시 컴파일할 수 있다. 한글 글꼴로 Malgun Gothic, Noto Sans CJK KR, Apple SD Gothic Neo를 순서대로 사용한다.
