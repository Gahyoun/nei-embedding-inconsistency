# Type C 격자 분기의 크기 의존성

## 분기 조건과 탐색 범위

기존 간선의 홉 비용을 1로 둔 열린 정방 격자에서 비간선 지름길 비용을 \(w\)로 낮춘다. 유클리드 \(p=2\) raw stress를 최소화했다. 폭 3의 띠 격자에서 가운데 줄 양 끝, 경계 줄 양 끝, 가운데 줄의 중앙 4홉을 비교했다. 정사각형 크기와 모서리 대각선도 대조로 조사했다. 38가지 크기·위치 조합 중 29가지에서 하나 이상의 분기를 찾았다. 비용과 응력으로 중복을 제거한 수치 분기점은 86개다.

신규 최소와 안장점의 존재는 강체 성분을 제거한 정지식과 \(H_\perp v=0,\ \|v\|=1\)을 풀어 확인했다. 다른 Hessian 고윳값이 양수이고, 비용 방향 미분 계수와 영모드 방향의 3차 응력 계수가 0에서 떨어져 있어야 한다. 정지 분지의 두 상태를 더 강한 링크 쪽의 가까운 두 비용에서 확인했고, 양정치 Hessian을 갖는 최소와 정확히 한 음의 곡률을 갖는 안장점을 요구했다. 해는 같은 최단경로 활성 구간 안에서 찾았다. 기록된 최대 정지·영모드 방정식 잔차는 \(7.2\times10^{-10}\), 가장 가까운 최단경로 전환 비용과의 최소 거리는 0.0116이었다. [비퇴화 saddle-node의 국소 조건](https://arxiv.org/abs/0807.1546)

초기 탐색은 비용 격자에서 무작위 배치와 앞서 찾은 \(3\times5\) 분지의 보간 배치를 함께 사용했다. 추가 탐색은 검색에서 분기를 찾지 못한 \(3\times L\) 조건 및 더 긴 띠에 대해 이웃 크기의 분기 배치와 영모드를 보간해 사용했다. 같은 크기에 여러 분기가 있을 수 있다. 크기별 대표값은 찾아낸 분기 중 가장 큰 \(w_c\)이며 전체 분지에 대한 전수 열거가 필요하면 추가 인증이 필요하다. 원자료에는 대표값 이외의 분기도 남겼다.

## 임계 비용의 유한 크기 경향

가운데 줄 양 끝의 지름길에서는 조사한 13개 \(L=5,\ldots,33\) 크기 모두 분기가 검출됐다. 이 경우 원래 끝점의 홉 거리 \(\ell=L-1\)을 사용해 \(q_c=w_c/\ell\)를 비교한다. 각 크기의 가장 큰 검출 \(q_c\)에 고정된 역크기 보정 \(q_\infty+A/\ell\)을 적용하면

\[
q_c\simeq0.69573-\frac{0.85162}{L-1}.
\]

이 식은 폭 3의 띠와 선정한 분기 대표값에 대한 유한 범위의 기술식이다. 적합에 \(L=29,33\)을 제외하면 두 크기의 \(q_c\) 예측은 0.66445, 0.66821, 실제 검출값은 0.66485, 0.67426이었다. 적합 구간의 하한을 바꾸면 \(q_\infty\)는 약 0.645–0.739로 달랐다. 보정 지수를 자유롭게 하면 3변수 fit의 외삽값이 커졌다. 이 자료는 자유 지수나 2차원 정사각형의 큰 크기 한계를 좁히기에 부족하다.

경계 줄 양 끝과 4홉 내부의 해는 각각 다른 크기 의존성을 보인다. 예를 들어 \(3\times9\)의 검출값은 가운데 줄 양 끝 4.20515, 경계 줄 양 끝 2.19003, 내부 4홉 3.27106이다. 앞의 두 링크는 원래 끝점 홉 거리가 모두 8이다. 정사각형 가운데 줄에서는 \(5\times5\)의 1.08202를 검출했다. 조사한 \(7\times7,9\times9,11\times11\) 가운데 줄 및 \(5\times5,7\times7,9\times9\) 대각선은 사용한 탐색 규약에서 확인된 분기점이 없었다.

## 최단거리 섭동의 정확한 크기 정규화

폭 \(W\), 길이 \(L\)에서 행 \(r\)의 양 끝을 잇는다. 서로 다른 열에 있는 두 정점의 열 간격 \(k\), 행 인덱스 \(i,j\)를 쓰면, 목표 거리의 정확한 단축은

\[
s_{ij}(k)=\left[2k-\ell-w-\bigl(|i-r|+|j-r|-|i-j|\bigr)\right]_+ .
\]

이런 열 쌍은 간격 \(k\)마다 \(L-k\)개다. 원래 거리의 같은 열 항까지 넣은 노름 제곱으로 \(\sum_{i,j,k}(L-k)s_{ij}(k)^2\)를 나누면 \(\eta^2\)다. \(W\)를 고정하고 \(q=w/\ell\)을 일정하게 두면 분모의 선두항은 \(W^2L^4/12\), 분자는 \(W^2L^4(1-q)^4/48\)다. 따라서

\[
\eta\longrightarrow \tfrac12(1-q)^2.
\]

이는 **최단거리 행렬의** 극한이다. 개별 분기 비용은 정지식과 Hessian으로 결정된다. 반대로 링크 길이를 4홉으로 고정해 중앙에 놓고 비용 \(w\)도 고정하면, 단축되는 쌍은 \(O(L^2)\), 쌍당 단축량은 \(O(1)\)이다. \(\eta=O(1/L)\)이며 \(W=3\) 중앙 행에서는

\[
L\eta\ \longrightarrow\ \sqrt{\bigl[7(4-w)^2+2(2-w)_+^2\bigr]/3}
\quad (0<w<4).
\]

정확한 유한 합을 \(L=513\)까지 별도로 검산했다. 이 큰 크기 계산은 최단거리 섭동에 관한 것으로, 가장 큰 분기점 탐색은 \(3\times33\)이다.

## 분기와 재시작 관측량

선정한 9개 사례에서 \(w_c\) 좌우의 비용을 같은 최단경로 활성 구간 안에 두고 새 초기화 192쌍으로 확인했다. 새 최소로 끝난 수는 해당 그래프와 지름길의 반사 대칭을 허용해 합쳤다. \(3\times5\) 중앙 링크의 NEI 증가 \(+0.01232\)와 \(3\times33\)의 \(+0.000484\)는 모두 짝 구간이 양수였지만, \(3\times21\)은 구간이 0을 포함했다. \(3\times9\) 경계 링크의 새 분지에는 63/192회 도달했으며 전체 NEI 변화의 구간은 0을 포함했다. 링크와 분지의 변화는 재시작 수, 비용 간격, 선택한 분기에 조건부다.

## 실행

    python typec_grid_fold_sweep.py typec_atlas_fold.json typec_grid_fold_sweep.jsonl --restarts 22 --levels 10 --workers 8
    python typec_grid_fold_transfer.py typec_grid_fold_sweep.jsonl typec_grid_fold_transfer.jsonl --restarts 28 --workers 8
    python typec_grid_fold_transfer.py typec_grid_fold_sweep.jsonl typec_grid_fold_extended.jsonl --supplement typec_grid_fold_transfer.jsonl --restarts 16 --workers 6
    python typec_grid_fold_scaling.py typec_grid_fold_scaling.json typec_grid_fold_sweep.jsonl typec_grid_fold_transfer.jsonl typec_grid_fold_extended.jsonl
    python typec_grid_fold_validation.py typec_grid_fold_scaling.json typec_grid_fold_validation.jsonl --restarts 192 --workers 7
    python plot_typec_grid_scaling.py typec_grid_fold_scaling.json TypeC_Grid_Fold_Finite_Size.pdf

분석 노트북은 수치 분기점, 위치별 적합과 검증용 두 크기, 새 초기화 결과를 읽는다. 시각화 노트북은 같은 데이터로 비교 그림을 만든다. 필요한 라이브러리는 NumPy, SciPy, NetworkX, Matplotlib, Jupyter다.
