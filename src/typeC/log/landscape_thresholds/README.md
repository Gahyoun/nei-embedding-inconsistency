# 링크 보강에 대한 Type C 응답

## 그래프와 대조군

- 격자·대칭 기준망 8개는 고리, 두 열린 사각 격자, 토러스, 삼각 격자, 벌집 격자, 3차원 입방 격자, 5차원 초입방체다. 그중 열린 \(6\times6\), 삼각 격자, 초입방체에 정점·간선 수를 맞춘 ER과 공간 모형을 붙였다.
- Type A/B의 non-road 목록과 정점·간선 수가 일치하는 연결 단순 무향 그래프 7개를 사용했다. 접촉망 ia-infect-hyper, 이메일망 ia-radoslaw-email, Florida Bay의 건기·우기 먹이망, ENZYMES-g295·g296·g297이다. 모든 그래프에서 간선의 원래 방향과 가중치를 제거했다. 목록 대비 (81,119)와 (193,213)이어야 하는 협업망 및 시각피질망은 확보한 원본에서 (86,124), (193,214)가 나와 비교에서 제외했다. 계산에 쓴 처리된 간선 목록은 카탈로그를 참조한다. [Network Repository](https://networkrepository.com/) · [ENZYMES 원자료와 형식](https://chrsmrrs.github.io/datasets/docs/datasets/)
- 각 실측망에 정점·간선 수가 같은 대조군을 하나씩 생성했다. ER은 연결 \(G(n,m)\), degree는 차수열 고정, degree+T는 차수열과 삼각형 수를 고정한다. 여기서 보존되는 군집계수는 **전역 transitivity**다. SBM은 실측망에서 고정한 Louvain 분할과 블록 간 간선 수를, DC-SBM은 여기에 차수열까지 보존한다. 공간 모형 RGG–MST는 2D 균등 좌표에 유클리드 최소신장트리를 먼저 놓고 가까운 정점쌍부터 추가한다. 제약 스왑과 연결성 조건부 간선 재배치의 유한 샘플은 카탈로그에 생성 방법과 실측망과의 간선 중복을 기록했다. 대조군 결과는 각 실현에 조건부다. [미시정준 SBM](https://arxiv.org/abs/1112.6028)

## 링크와 연속화

기존 홉 거리가 가장 짧은 비간선과 상위 홉 거리 대역에서 각각 최대 32개를 무작위 표집했다. 단위 비용에서 목표거리 변화량이 가장 큰 링크를 대역별 하나 선택했다. 가능한 곳에서는 최대 변화량의 25%, 50%, 75%, 100%에서 \(p=2\)를 직접 재시작했다. 실측망과 대조군에 공통으로 실현 가능한 \(\eta=\|D-D_e\|_2/\|D\|_2\) 한 지점을 추가했다. 노름은 모든 무순서 정점쌍에서 계산한다.

비간선 \(e=(u,v)\)의 비용을 \(w\)로 정했을 때 \(D_e\)는 기존 최단경로와 이 간선을 방향별로 사용하는 두 경로 중 최솟값이다. 어떤 쌍이 새 경로를 쓰기 시작하는 비용은 기존 거리에서 새 간선 비용을 뺀 대체 경로의 길이를 빼면 정확히 얻어진다. 같은 활성 쌍을 유지하는 비용 구간에서는 목표거리 벡터가 구간별 일차식이다.

네트워크당 같은 16개 초기 배치로 1차 탐색했다. 계열마다 NEI 증가가 가장 큰 탐색 구간을 골라 독립 초기 배치 96개와 7개 강도값으로 재검증했다. 작은 섭동에서의 실측망 후보와 열린 사각 격자의 이른 증가 구간도 추가했다. 좁은 범위의 격자 및 공간 모형 추적에는 별도 128개 초기 배치를 사용했다. 격자·대칭 기준망 여덟 개의 선정 링크를 단위 비용에서 96회로도 재검증했다. 같은 쌍의 전후 초기 배치를 함께 재표집해 95% 구간을 구했으며, 최고 탐색값과 튜닝된 구간은 탐색·검증을 구분해 읽는다. \(p=3\)은 선택 구간 끝점의 대조다.

NEI는 같은 라벨을 가진 쌍의 거리 분산을 그 거리의 재시작 평균 제곱으로 정규화하고 쌍 전체에서 평균낸 값이다. 최저 도달률은 그 강도의 표본에서 관측한 최저 stress에 대한 빈도다. 기존 최소를 중심으로 한 복귀 실험은 강체 방향을 뺀 좌표에서 무작위 방향을 취하고, 현재 목표거리 RMS를 기준으로 변위를 부여한 뒤 같은 거리 모양으로 돌아오는 빈도를 잰다. 종점 도달률과 복귀율은 최적화 규약에 조건부다.

## 해석에 중요한 대조

- \(3\times5\) 열린 사각 격자에서는 새 링크 비용 \(w=2.07\to2.04\), \(\eta=16.835\%\to17.097\%\)에서 NEI가 \(0.00385\to0.01519\)로 증가했다. 128회 짝 표집에서 차이는 \(+0.01134\), 구간은 \([0.00555,0.01622]\)였다. 이 구간에서 단축된 쌍은 계속 7개였고, 추가 16쌍은 \(w=2\) 아래에서 짧아졌다.
- 같은 격자의 들뜬 상태에서는 수치적으로 \(w_c=2.06383776\), \(\eta_c=16.888725\%\)에서 saddle-node 분기를 찾았다. 강체 운동을 뺀 좌표의 정지 조건, \(H_\perp v=0\), \(\|v\|=1\)을 동시에 풀었다. 사영 Hessian에 한 영모드가 남았으며 다음 고윳값은 1.581이었다. 비용에 따른 정지식의 영모드 성분과 그 모드의 3차 에너지 계수가 모두 0에서 떨어져 있었다. \(w_c\) 아래의 세 근접 비용에서 최소와 index-1 안장점을 별도로 확인했다. 더 낮은 에너지의 본래 최소는 계속 관측됐다. 임계 비용은 수치 근과 분기 검산 결과다.
- ENZYMES-g296 실측망에서는 \(\eta=9.41\%\to18.82\%\) 사이의 NEI 증가가 \(+0.05164\)였다. 여러 강도에서 누적된 증가다. \(\eta=19.52\%\)의 공통 대조에서 실측망 \(+0.05939\), SBM \(+0.02243\), degree+T \(+0.00768\), ER \(-0.01278\), RGG–MST \(-0.04092\)였다.
- ENZYMES-g295에 맞춘 RGG–MST에서는 \(w\simeq17.90153\), \(\eta\simeq14.310\%\)에서 양의 사영 곡률을 가진 두 최소의 에너지 순위가 교차했다. 비용에 대한 에너지 차이의 기울기는 바뀐 목표거리와 두 최소의 거리 차이로 계산한 \(-0.95275\), 중심 차분 \(-0.95279\)였다. 이 교차와 재시작 NEI가 한 표본점에서 동시에 급등한다는 해석은 128회 추적에서 확인되지 않았다.
- Baydry 먹이망에서는 작은 섭동에서 증가한 듯한 탐색값이 독립 표본에서 재현되지 않았다. 계열별 대표 사례는 가능한 반응과 대조를 보여 주며, 빈도나 크기 극한을 추정하려면 독립 그래프 및 대조군 표본이 필요하다.

## 실행

Python 3.12, NumPy, SciPy, NetworkX, Matplotlib, Jupyter를 사용한다. 카탈로그는 계산에 사용된 실측 입력과 대조군의 간선 및 분할을 고정한다. 보조 생성 스크립트는 원자료에서 이 입력을 만드는 규약을 제공한다.

    python typec_atlas_scan.py typec_atlas_catalog.json typec_atlas_screen_checked.jsonl --workers 6
    python typec_atlas_refine.py typec_atlas_catalog.json typec_atlas_screen_checked.jsonl typec_atlas_refined.jsonl --workers 6
    python typec_atlas_lattice_endpoints.py typec_atlas_catalog.json typec_atlas_screen_checked.jsonl typec_atlas_lattice_endpoints.json
    python typec_atlas_matched_confirm.py typec_atlas_catalog.json typec_atlas_screen_checked.jsonl typec_atlas_matched.jsonl --workers 5
    python typec_atlas_zoom.py typec_atlas_catalog.json typec_atlas_refined.jsonl typec_atlas_zoom.json --workers 6
    python typec_atlas_lattice_branch.py typec_atlas_catalog.json typec_atlas_zoom.json typec_atlas_lattice_branch.json
    python typec_atlas_fold.py typec_atlas_catalog.json typec_atlas_zoom.json typec_atlas_fold.json
    python plot_typec_atlas.py typec_atlas_zoom.json typec_atlas_matched.jsonl TypeC_Landscape_Thresholds.pdf --fold typec_atlas_fold.json

분석 노트북은 저장된 궤적·조건부 구간을 읽고 대조군의 보존량을 검사한다. 그림 노트북은 비교 그림과 원하는 그래프·모형의 비용 응답을 다시 그린다.
