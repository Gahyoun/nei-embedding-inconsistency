# Type C §2f 평면 응력 검산

2026-12-04 KST · 로컬 연구 자료

세 그래프 모두 비가중 최단거리 $D$에 대해 $F(X)=\sum_{i<j}(\lVert x_i-x_j\rVert-D_{ij})^2$를 쓴다. 응력은 모든 정점 쌍에 대한 합이다. 그래프 사이의 상대 효과를 비교하려면 완전 붕괴 배치의 응력 $C=\sum_{i<j}D_{ij}^2$로 나눌 수 있다.

## 사례와 자료

- 열린 $8\times8$ 격자와 64정점 Erdős–Rényi 그래프는 §2f의 `gamma=0` 행을 재현했다. ER은 $G(64,8/63)$ 생성 시드 0의 한 표본이다. 두 사례의 평면 재시작은 기존과 같은 12개 시드를 썼다. 원자료에 좌표가 없어 `core.py`와 `run2.py`로부터 좌표를 다시 계산했다. [§2f 변경 기록](https://github.com/Gahyoun/Project-NEI/commit/66829caf9d62c68f8a16746651ee549ebaa47e8f)
- 단위 비용 $P_{12}+(0,5)$는 Type C의 소형 rank 3 대조군이다. 평면 초기값을 64개 썼다. 고차원 좌표에는 강체 운동을 고정하고 Newton 보정한 뒤 별도의 구간 인증도 적용했다. [Type C 차원별 정확해](https://gahyoun.github.io/Project-NEI/typec.html#c-dimension-summary)
- `results.json`에는 재시작 결과, 투영과 재최적화 결과, 인증값, 원자료 대조값과 사용 환경이 있다. `*.npz`에는 목표 거리행렬과 검산에 사용한 좌표가 있다. JSON 인증값의 분수 문자열은 하한을 아래로, 상한을 위로 $10^{-12}$ 간격에 맞춰 저장한 정확한 수다.

## 실행

```sh
python -m pip install -r requirements.txt
python typec_projection_audit.py --output . --verify-only
python typec_projection_audit.py --output rerun
```

첫 번째 Python 실행은 저장 좌표에서 유리수 상·하한과 rank 인증을 다시 계산한다. 두 번째 실행은 원래 시드에서 최적화를 다시 시작한다. BLAS나 수치 라이브러리 차이에 따라 새 좌표와 인증 구간 끝값은 달라질 수 있다.

## 상한과 하한

1. 고차원 좌표의 상위 두 Gram 방향에 직교투영한다. 투영 거리 $r$에 $a=(\sum Dr)/(\sum r^2)$를 곱해 응력을 낮춘 후 평면에서 SMACOF와 L-BFGS로 재최적화한다. 투영, 재스케일, 재최적화, 무작위 재시작에서 얻은 좌표는 각각 평면 응력 상한을 준다. `up_planar`는 그중 가장 작은 인증 상한이다.
2. 중심 Gram 행렬 $G$의 쌍 거리 $q_{ij}>0$를 기준으로 $H$의 쌍 거리 $r_{ij}$에 대해 다음 항등식을 쓴다. $\Omega=\sum_{i<j}(1-D_{ij}/q_{ij})(e_i-e_j)(e_i-e_j)^\top$이다.

   $$
   F(H)=\sum_{i<j}(D_{ij}^2-D_{ij}q_{ij})+
      \langle\Omega,H\rangle+
      \sum_{i<j}\frac{D_{ij}}{q_{ij}}(r_{ij}-q_{ij})^2.
   $$

3. 거리의 유리수 구간으로 계수를 아래로 반올림한 정수 Laplacian을 만든다. 대각 이동 후 Bareiss 소거의 피벗 부호로 $\Omega\succeq-\epsilon I$를 인증한다. 최적 스케일에서 $\operatorname{tr}H=(C-F(H))/n\le C/n$이므로 첫 두 항의 합이 차원 제약 없는 응력 하한을 준다. [전차원 Gram 정식화](https://arxiv.org/html/2407.16645v1#S2)
4. 유효한 평면 상한 $U_2$에서 삼각부등식과 Cauchy–Schwarz로 각 최적 거리의 상한 $\bar r_{ij}$를 구한다. 마지막 항은 $\beta\sum_{i<j}(r_{ij}^2-q_{ij}^2)^2$ 이상이며 $\beta$는 $D_{ij}/[q_{ij}(\bar r_{ij}+q_{ij})^2]$의 유리수 하한이다. 중심 Gram에서는 이 제곱거리 합이 $2\lVert H-G\rVert_F^2$ 이상이다. Rank $p$를 요구하면 $G$의 $p+1$번째부터 고윳값 제곱을 합친 값이 Frobenius 거리 제곱의 하한이다. 이 항을 더해 $L_2$를 얻고, 같은 부등식으로 더 높은 후보 rank도 배제한다. §2f의 RMS 부등식은 재시작 평균의 응력을 기준으로 삼는다.

## 정확한 rank 상한

유리수 시험 좌표의 열공간에 대한 직교투영을 $P$, 아래로 반올림한 Laplacian을 $\Omega_-$라 놓는다. $S=(I-P)(\Omega_-+\epsilon I)(I-P)$는 양의 준정부호이고 $SG=0$이다. 위 응력 항등식을 제한 없는 최적 Gram $H_*$에 적용하면 다음을 얻는다.

$$
  2\beta\lVert H_*-G\rVert_F^2
    \le -\langle \Omega,H_*-G\rangle
    \le \lVert \Omega-S\rVert_F\lVert H_*-G\rVert_F .
$$

$\Omega-S$의 노름은 계수 반올림 오차, $\epsilon\sqrt n$, $3\lVert\Omega_-X\rVert_F/\sigma_{\min}(X)$의 합으로 제한했다. 이 반경으로 최적 제곱거리의 하한을 구한 뒤 최적 Laplacian의 양의 고윳값 개수를 정수 소거로 아래에서 센다. 최적 Laplacian은 중심 최적 좌표를 영공간에 두기 때문에 양의 고윳값 개수가 rank 상한을 준다. 세 예에서 상·하한은 각각 4, 17, 3으로 일치했다.

## 해석 범위

ER에서는 투영 직후의 응력은 컸지만 평면 재최적화로 기존 12회 재시작 최선보다 약 1.78056 낮은 해를 얻었다. 최신 좌표의 평면 응력에 대한 인증 상한은 1244.023376이고, 전역 평면 최저가 그 상한과 같은지는 확인되지 않았다. 이 표의 ER 결과는 지정된 한 표본에 대한 결과다.

지름길 대조군에서는 이 묶음의 공통 방법으로 양의 간극 $3.950535\times10^{-6}$ 이상을 독립적으로 확인했다. 이전 노트에 적힌 $4.68\times10^{-5}$ 하한에는 별도 검산이 필요하다.
