# Type C · RGG 대조와 실측망 분석 파이프라인

## 연구 질문

같은 그래프에서 원래 홉 거리와 최단거리 섭동의 크기가 같은 지름길 두 개를 비교할 때, 어떤 위치가 임베딩의 재현성을 더 떨어뜨리는가. RGG에서는 생성 좌표를 이용해 공간적으로 가까운 끝점과 먼 끝점을 대비한다. 실측망에서는 원래 그래프에서 고정해 둔 커뮤니티 분할을 이용해 블록 내부 링크와 블록 간 링크를 대비한다. 두 경우 모두 같은 초기 좌표를 사용하고 \(p=2\) raw stress의 종점 거리를 분석한다.

## 1. 입력을 고정한다

- Type A/B의 도로망 제외 목록과 일치하는 연결 단순 무향 그래프 7개를 시작점으로 삼는다. 접촉망 1개, 이메일망 1개, 같은 생태계의 계절 먹이망 2개, 효소 그래프 3개다. 카탈로그는 연속된 정수로 재라벨링한 간선, 원래 \(n,m\), 삼각형 수, 차수열, 분할을 담는다.
- 원자료 출처, 라이선스, 원래 방향·가중치, 컴포넌트 선택, 예상 \(n,m\)과 실제값을 남긴다. 주 비교는 비가중 무향 표현이다. 예상 \(n,m\)와 다른 협업망·피질망 입력은 불일치로 표시한다. 원래 방향·가중치 표현은 별도 민감도 분석에 쓴다.
- 파일럿은 ENZYMES-g296와 이메일망에 적용했다. 본 실험에서는 계절 먹이망끼리와 효소망끼리를 같은 자료원으로 취급한다.

## 2. NEI를 보기 전에 지름길을 고른다

- 같은 그래프에서 원래 홉 거리 \(h\)가 같은 비간선 두 개를 고른다. RGG에서는 생성 좌표상 두 끝점 거리의 대비를 최대화한다. 실측망에서는 하나가 고정 블록 내부, 하나가 블록 사이이고, 바뀐 쌍의 비율이 가장 비슷한 쌍을 택한다. 동률에서는 높은 공통 도달 강도를 우선한다. 큰 그래프의 후보 제한은 홉 거리와 블록 조건별 균등 표집으로 적용한다.
- 비용 \(w\ge1\)을 역산해 \(\eta=\|D-D_e\|_2/\|D\|_2\)를 0.06과 0.12에 맞춘다. \(\phi\)는 거리 단축이 생긴 쌍의 비율이다. 두 강도 모두에서 링크 간 \(\phi\) 차이가 0.04 이하여야 한다. 최대 강도에 도달할 수 없는 경우와 조건을 만족하는 링크 쌍이 없는 경우를 각각 기록한다.
- 공통 지지가 부족한 밀집망은 0.005·0.01의 별도 저강도 실험으로 다룬다. 각 강도의 대상·도달·제외 수와 결과를 독립적으로 보고한다.

## 3. 자료원마다 반복 대조망을 만든다

- 각 실측망에서 \(n,m\)를 맞춘 연결 ER, 차수열 보존, 차수열과 삼각형 수 보존, SBM, DC-SBM, 2D RGG–MST를 생성한다. 블록 비교에는 실측망의 라벨을 대조망에도 고정한다. SBM은 블록쌍 간선 수, DC-SBM은 블록쌍 간선 수와 차수열을 보존한다. 차수열과 삼각형 수를 함께 고정하면 전역 transitivity도 보존된다.
- 초기 8개 실현으로 도달률과 실행 범위를 보고, 확인 단계에서 자료원별 독립 생성 시드를 늘린다. 보존량, 원본과 간선 중복, 연결 표집 방식, 스위치 수락 건수를 남긴다. 적은 수락과 큰 간선 중복은 혼합을 점검할 근거다. 결과는 유한한 표집에 조건부다.
- RGG의 새 실험은 MST에 짧은 간선을 보태는 방식과, 좌표에서 짧은 \(m\)개를 택한 뒤 연결성에 조건을 거는 방식으로 비교했다. 두 방식의 \(n,m\)은 같고 좌표는 독립이다. 두 번째 방식의 유효 반지름은 실현마다 달라진다. [연속공간 RGG의 정의](https://academic.oup.com/book/9064)

## 4. 같은 초기값으로 종점을 비교한다

- 첫 실행은 24개 시작값, 확인은 새 64개 시작값이다. 한 그래프 안에서 무개입 기준과 두 링크의 모든 강도에 같은 시작 좌표를 사용한다. 수치 허용치는 \(\|\nabla F\|_\infty/(n\,\overline D)\le10^{-5}\)이며 초과에는 품질 상태를 붙인다.
- 주 측정량은 \(\eta=0.12\)에서 먼 링크와 가까운 링크의 NEI 차이, 또는 실측망의 블록 간·블록 내부 NEI 차이다. 각 링크의 \(\Delta\mathrm{NEI}\)는 같은 무개입 기준에서의 변화다. 라벨 거리 종점을 군집화해 NEI의 군집 내·군집 간 상대분산을 얻는다. 최저 관측 stress, 도달률, 사영 곡률은 별도로 저장한다. 군집 허용치와 자동사상 몫의 효과는 별도 민감도 평가에 기록한다.
- RGG 구간은 생성 방식별로 그래프 전체를 재표집하고 합동 평균에는 두 방식의 가중치를 같게 준다. 실측망에서는 계절 스냅샷과 같은 자료원 그래프를 한 묶음으로 재표집한다. 그래프 사이 불확실성과 한 그래프 안에서 초기값을 바꿀 때의 불확실성을 따로 보고한다.

## 5. 곡률과 분기를 가른다

- 같은 정점쌍을 \(p=3\)에서 다시 최적화한다. 독립 확인에서 부호가 크게 갈리는 실측망과 RGG에 대해 거리, 끝점 차수, 블록 쌍 차이를 기록한다.
- 분지를 비용 방향으로 추적하며 라벨 거리벡터, 정지 잔차, 사영 Hessian을 비교한다. 두 최소가 양의 사영 곡률을 가진 채 응력 순위가 바뀌면 순위 교차다. 하나의 곡률이 0으로 갈 때는 최단경로 활성 구간 안의 영모드 방정식과 최소·안장 쌍을 확인한다. 이 단계는 실행기의 종점 비교에 추가하는 후속 검증이다.
- 결과는 도달 지지, 위치별 응답, 검증 수준을 붙인 메커니즘 순으로 정리한다. NEI 해석은 비교한 강도와 초기화·최적화 규약에 조건부다. [Raw stress와 stress majorization](https://graphviz.org/documentation/GKN04.pdf)

## 실행과 산출물

Python 3.12, NumPy, SciPy, NetworkX, Matplotlib를 쓴다. BLAS 스레드는 작업자당 하나를 권장한다. 다음 명령은 이 디렉터리에서 실행한다.

    python typec_rgg_pipeline.py rgg_screen.jsonl --mode rgg --n 36 --m 84 --draws 18 --cap 0 --restarts 24 --diagnostics --workers 7
    python typec_rgg_pipeline.py rgg_confirm.jsonl --mode rgg --n 36 --m 84 --draws 18 --cap 0 --restarts 64 --fit-seed 946391 --diagnostics --workers 7
    python typec_rgg_pipeline.py real_smoke.jsonl --mode real --catalog real_catalog.json --cohorts ENZYMES-g296 ia-radoslaw-email --cap 32 --restarts 6 --diagnostics --workers 2
    python typec_rgg_pipeline.py real_screen.jsonl --mode real --catalog real_catalog.json --draws 8 --restarts 24 --diagnostics --workers 6
    python typec_rgg_pipeline.py real_confirm.jsonl --mode real --catalog real_catalog.json --draws 8 --restarts 64 --fit-seed 946391 --diagnostics --workers 6
    python typec_rgg_report.py rgg_screen.jsonl rgg_confirm.jsonl real_smoke.jsonl rgg_summary.json --figure TypeC_RGG_Matched_Links.png

출력 JSONL은 간선과 생성 시드, 후보 수, 선택 링크, 비용, \(\eta,\phi\), NEI와 응력, 품질 상태를 보존한다. 확인용 시작 시드만 교체하면 같은 링크와 비용을 재사용한다. TypeC_RGG_Analysis.ipynb는 두 RGG 실행의 표와 그림을 재현한다. [실측망 자료 출처](https://networkrepository.com/) · [ENZYMES 데이터 형식](https://chrsmrrs.github.io/datasets/docs/datasets/)
