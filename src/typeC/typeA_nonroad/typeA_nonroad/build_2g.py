"""Build section 2g (plain HTML) for typec.html from the result tables, plus the reproduction ZIP."""
import os, io, json, base64, zipfile
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(H, '..', 'fds')
TA = pd.read_csv(f'{H}/typeA_nonroad_psat_N2000.csv', index_col=0).sort_values('n')
M = pd.read_csv(f'{H}/typeA_nonroad_certgap_60.csv', index_col=0)
TS = pd.read_csv(f'{H}/typeA_nonroad_tests.csv')
FIT = pd.read_csv(f'{F}/psat_fits.csv', index_col=0)
S5 = pd.read_csv(f'{F}/psat_scan_165.csv')
X = json.load(open(f'{H}/extra.json'))
TT = pd.concat([pd.DataFrame(json.load(open(f'{F}/trees_4_5_6_7_8_9_10_11_12_13_14_15.json'))).assign(src='all'),
                pd.DataFrame(json.load(open(f'{F}/trees_random.json'))).assign(src='random')])
TT = TT[TT.leaves > 2]; TT['eq'] = TT['rank'] == TT.leaves - 1; TT['above'] = TT['rank'] > TT.leaves - 1
NL = {'gnm': '$G(n,m)$', 'deg': 'degree 보존', 'psbm': 'SBM', 'sbm': 'DC-SBM'}
def pf(p):
    if p < 1e-6: return '&lt;10<sup>−6</sup>'
    if p < 0.01:
        a, b = f'{p:.1e}'.split('e'); return f'{a}×10<sup>−{int(b[1:])}</sup>'
    return f'{p:.2f}'
def rows_for(q, label):
    out = []
    for k, m in enumerate(('gnm', 'deg', 'psbm', 'sbm')):
        r = TS[(TS.q == q) & (TS.null == m)]
        if not len(r): continue
        r = r.iloc[0]; fm = (lambda v: f'{v:.0f}') if q == 'rank' else ((lambda v: f'{v:.1f}') if q == 'pr' else (lambda v: f'{v:.3f}'))
        out.append(f'<tr><th scope="row">{label if not out else ""}</th><td>{NL[m]}</td><td>{int(r.n)}</td><td>{int(r.real_gt)} : {int(r.real_lt)}</td><td>{fm(r.med_real)} / {fm(r.med_null)}</td><td>{pf(r.p)}</td></tr>')
    return out
rows = (rows_for('gap', '실제 간극 $(\\bar F_2-F_\\infty^\\star)/\\bar F_2$') + rows_for('capture', '포착 비율') + rows_for('rank', '포화 차원 $p_{\\rm sat}$')
        + rows_for('pr', '참여비 차원 $d_{\\rm PR}$') + rows_for('cert_gap', '2d 인증 간극') + rows_for('NEI', 'NEI'))
fam_lab = {'rgg2': 'RGG, $d=2$', 'rgg3': 'RGG, $d=3$', 'er': 'ER', 'tree': '균일 무작위 트리'}
fit_rows = ''.join(f'<tr><th scope="row">{fam_lab[f]}</th><td>{int(S5[(S5.fam == f) & (S5.N == 512)]["rank"].median())}</td><td>{FIT.loc[f, "slope"]:.2f} [{FIT.loc[f, "lo"]:.2f}, {FIT.loc[f, "hi"]:.2f}]</td><td>{FIT.loc[f, "pr512"]:.1f}</td><td>{FIT.loc[f, "pr_slope"]:.2f} [{FIT.loc[f, "pr_lo"]:.2f}, {FIT.loc[f, "pr_hi"]:.2f}]</td></tr>' for f in ('rgg2', 'rgg3', 'er', 'tree'))
def trow(Ns, lab):
    d = TT[TT.N.isin(Ns)]; fe = d['eq'].mean(); na = int(d['above'].sum())
    return f'<tr><th scope="row">{lab}</th><td>{len(d):,}</td><td>{fe:.3f}</td><td>{na}</td></tr>'
tree_rows = trow(range(4, 16), '4–15 (전수)') + trow([16, 18, 20, 24, 28, 32], '16–32 (크기마다 150개)') + trow([40], '40 (150개)') + trow([48], '48 (150개)')
S5t = S5[S5.fam == 'tree']
for N_ in (64, 128, 256, 512):
    d = S5t[S5t.N == N_]; tree_rows += f'<tr><th scope="row">{N_} (8개)</th><td>{len(d)}</td><td>{(d["rank"] == d.leaves - 1).mean():.3f}</td><td>{int((d["rank"] > d.leaves - 1).sum())}</td></tr>'
g = lambda v: '—' if not np.isfinite(v) else f'{v:.0f}'
f3 = lambda v: '—' if not np.isfinite(v) else f'{v:.3f}'
per_rows = ''.join(f'<tr><th scope="row">{nm}</th><td>{int(r.n)}</td><td>{int(r["rank"])}</td><td>{g(r.get("rank_gnm", np.nan))}</td><td>{g(r.get("rank_deg", np.nan))}</td><td>{g(r.get("rank_psbm", np.nan))}</td><td>{g(r.get("rank_sbm", np.nan))}</td><td>{r.pr:.1f}</td><td>{r.gap50:.3f}</td><td>{f3(r.cert50)}</td><td>{f3(r.capture50)}</td><td>{r.NEI50:.3f}</td><td>{int(r.leaves)}</td></tr>' for nm, r in TA.iterrows())
nA = len(TA); nB = int(M.cert50.notna().sum())
def img(p): return 'data:image/png;base64,' + base64.b64encode(open(p, 'rb').read()).decode()
sec = f'''<section class="hn-mod content-row" id="c-typeA-nonroad">
<div class="row-body">
<h4 class="row-title">2g. Type A 비도로 실측망과 네 null에서의 포화 차원과 2d 하한 <span class="c-sm-tag">SM</span></h4>
<p>2d의 실측망 bridge와 2f의 네 망을 Type A census의 비도로 실측망 전체로 넓힌다. census 저장소는 읽기만 했다. 그래프는 census loader와 census의 edge 길이(가중망 포함)로 만들고, 비교군은 census의 네 null, 곧 $G(n,m)$, degree 보존, SBM, DC-SBM을 같은 seed로 다시 생성했다. 다시 만든 null 그래프는 저장된 null endpoint의 stress를 모든 자리까지 재현한다. endpoint는 census가 저장한 2D 배치(실측망 500개, null 그래프마다 50개)다. dimension 제약 없는 전역 최저 $F_\\infty^\\star$는 $L_\\omega\\succeq0$으로 인증했고, 그 Gram matrix의 rank를 <strong>포화 차원</strong> $p_{{\\rm sat}}$라 부른다.</p>
<p><strong>2D에서 고차원으로 갈 때 사라지는 stress의 비율은 실측망과 네 null에서 거의 같다(약 90%). 그러나 실측망에서는 그중 restart 퍼짐으로 드러나는 몫이 작아서, 2d 하한이 간극을 덜 잡는다.</strong> 이 차이는 대부분 community 구조에서 온다. 포착 비율은 $G(n,m)$·degree 보존 null(0.68, 0.63)보다 확실히 낮지만, 블록 구조를 보존한 SBM·DC-SBM null(0.50, 0.51)과의 차이는 유의하지 않다($p=0.10$). NEI는 네 null 모두보다 낮다. 실측망의 최적 배치는 $G(n,m)$ null보다 더 많은 좌표를 쓰지만, 분산은 더 적은 방향에 모여 있다.</p>
<figure class="typec-figrow"><div class="typec-figure-media"><img alt="실측망과 네 null에서 평균 2D stress 가운데 2d 하한이 인증한 몫과 실제 간극" decoding="async" loading="lazy" src="{img(f'{H}/fig_gap_split.png')}"/><button class="figure-open" type="button">그림 크게 보기</button></div><figcaption class="fine">망마다 다섯 막대는 위에서부터 실측망, $G(n,m)$, degree 보존, SBM, DC-SBM null이다(null은 그래프별 중앙값). 채운 부분은 2d 하한이 인증한 감소 $(\\bar F_2-F_{{\\rm cert}})/\\bar F_2$, 테두리만 있는 부분은 실제 간극 $(\\bar F_2-F_\\infty^\\star)/\\bar F_2$의 나머지다. 색은 범주, 막대의 진하기는 비교군이다. 실측망은 앞의 50개 endpoint로 null과 같은 $M=50$에 맞췄다. 블록이 하나인 망에는 SBM null이 없다.</figcaption></figure>
<div class="tablewrap"><table><thead><tr><th scope="col">양</th><th scope="col">비교군</th><th scope="col">망 수</th><th scope="col">실측 &gt; null : 실측 &lt; null</th><th scope="col">중앙값 실측 / null</th><th scope="col">$p$ (Wilcoxon)</th></tr></thead><tbody>
{chr(10).join(rows)}
</tbody></table></div>
<p class="fine">앞의 네 양은 $F_\\infty^\\star$를 인증한 실측망({nA}개, $N\\le2000$)과 그 null(그래프별 중앙값; $N\\le500$은 5개, $500&lt;N\\le1100$은 3개)의 짝 비교다. 2d 인증 간극과 NEI는 $F_\\infty^\\star$ 없이 endpoint와 거리표만으로 계산되므로 저장 endpoint가 있는 실측망 60개 전체에서 비교했다. 모든 비교는 같은 endpoint 수 $M=50$이다. $d_{{\\rm PR}}=(\\sum_k\\sigma_k^2)^2/\\sum_k\\sigma_k^4$은 최적 Gram 고윳값의 참여비다. 2d의 기호를 따라 $\\bar F_2$는 endpoint 평균이며, 이 간극은 2D 전역 최적 간극 $\\Delta_2$가 아니다.</p>
<h5 id="c-typeA-nonroad-degree">포화 차원은 도수열을 따른다</h5>
<p>실측망의 $p_{{\\rm sat}}$는 degree 보존 null과 순위상관이 $\\rho_S={X["rho_deg"]:.2f}$이고 비의 중앙값은 {X["ratio_deg"]:.2f}다. $G(n,m)$ 대비 비 $\\log(p_{{\\rm sat}}/p_{{\\rm sat}}^{{G(n,m)}})$은 차수 1 정점의 초과 비율 $(\\ell-\\ell_{{G(n,m)}})/N$과 함께 움직인다($\\rho_S={X["rho_leaf"]:.2f}$, $p={X["p_leaf"]:.1e}$, $n={X["n_leaf"]}$). 아래 트리 결과($p_{{\\rm sat}}\\le\\ell-1$)와 같은 방향이지만, 망 사이의 상관이지 원인 분해가 아니다. 잎이 없는 econ-mbeacxc($p_{{\\rm sat}}=135$)처럼 잎으로 설명되지 않는 경우도 있다.</p>
<h5 id="c-typeA-nonroad-families">합성 그래프족·격자·트리의 포화 차원</h5>
<p>네 족을 $N=32$–$512$에서 크기마다 8개씩 풀었다(사전 등록, 165개 모두 인증). 여기의 $p_{{\\rm sat}}$는 고윳값 문턱 $10^{{-8}}\\sigma_1^2$의 인증된 rank이고, 2f의 effective rank(문턱 $10^{{-3}}$, 크기마다 한 표본)와는 다른 양이다.</p>
<div class="tablewrap"><table><thead><tr><th scope="col">족</th><th scope="col">$p_{{\\rm sat}}$ 중앙값, $N=512$</th><th scope="col">$p_{{\\rm sat}}\\propto N^a$의 $a$ [95% CI]</th><th scope="col">$d_{{\\rm PR}}$, $N=512$</th><th scope="col">$d_{{\\rm PR}}$의 지수 [95% CI]</th></tr></thead><tbody>
{fit_rows}
</tbody></table></div>
<p>ER에서는 $p_{{\\rm sat}}$와 $d_{{\\rm PR}}$이 모두 대략 $N^{{1/2}}$로 커진다. 공간 그래프와 트리에서는 $p_{{\\rm sat}}$가 커져도 $d_{{\\rm PR}}$은 2–4에 머문다. 좌표 수는 늘지만 분산은 거의 두세 방향에 있다. 정사각 격자 $L\\times L$의 인증된 $p_{{\\rm sat}}$는 $3\\le L\\le19$에서 4, $20\\le L\\le64$에서 6이고, 셋째·넷째 좌표는 $u^2-v^2$, $|u|+|v|$ 꼴이다(상관 0.997, 0.96–0.98). 2f의 직사각 격자 $8\\times16$, $16\\times32$는 같은 방법으로 5가 인증된다.</p>
<div class="tablewrap"><table><thead><tr><th scope="col">트리 크기 $N$</th><th scope="col">트리 수</th><th scope="col">$p_{{\\rm sat}}=\\ell-1$인 비율</th><th scope="col">$p_{{\\rm sat}}&gt;\\ell-1$인 수</th></tr></thead><tbody>
{tree_rows}
</tbody></table></div>
<p>$\\ell$은 잎(차수 1 정점)의 수이고 잎이 둘뿐인 경로는 뺐다. 정점 15개 이하에서는 예외 없이 $p_{{\\rm sat}}=\\ell-1$이고, 큰 트리에서는 등호가 깨지지만 $\\ell-1$을 넘은 경우는 없다. 확인한 608개 트리 모두에서 최적 배치는 잎들의 아핀 껍질 안에 놓였다(잔차 $\\le1.2\\times10^{{-15}}$). 이것이 일반적으로 성립하면 $p_{{\\rm sat}}\\le\\ell-1$이 따른다. 아직 증명하지 않은 관찰이다.</p>
<p><strong>범위.</strong> $F_\\infty^\\star$를 인증한 실측망은 $N\\le2000$의 {nA}개다. US airports(2010, $N=1572$)는 40단계 안에 인증되지 않아($\\lambda_{{\\min}}/\\max|\\lambda|=-8.7\\times10^{{-3}}$) 뺐다. ENZYMES-g295·g296과 ca-sandi auths는 census endpoint가 저장되어 있지 않아 $p_{{\\rm sat}}$만 구했다(각각 7, 7, 22). 저장 endpoint의 스케일 정지 잔차는 최대 $5\\times10^{{-5}}$이고, 모든 endpoint를 최적 배율로 다시 축척해도 실측망 60개의 인증 간극은 $4\\times10^{{-8}}$ 이하로 바뀐다. 2d bridge가 요구한 재스케일 검사에 해당한다. $p_{{\\rm sat}}$는 고윳값 문턱 $10^{{-8}}\\sigma_1^2$의 수치 rank다. 실측망·null 429개 중 76개에서 이 값이 $L_\\omega$의 영공간 차원과 1–8만큼(rank 대비 상대 차이 중앙값 1.7%, 최대 10.2%: bn-mouse-kasthuri-v4의 $G(n,m)$ null) 달랐으며, 큰 쪽이 문턱 근처의 작은 고윳값이다. SBM·DC-SBM null의 인증 간극과 NEI는 $N\\le2100$이면서 블록이 둘 이상인 망에서만 계산했다. 쌍 가중치는 $w_{{ij}}=1$($\\gamma=0$)만 다뤘다.</p>
<details class="research-fold" id="c-typeA-nonroad-tables"><summary>실측망별 수치와 재현 코드</summary><div class="fold-content">
<div class="tablewrap"><table><thead><tr><th scope="col">망</th><th scope="col">$N$</th><th scope="col">$p_{{\\rm sat}}$</th><th scope="col">$G(n,m)$</th><th scope="col">degree</th><th scope="col">SBM</th><th scope="col">DC-SBM</th><th scope="col">$d_{{\\rm PR}}$</th><th scope="col">실제 간극</th><th scope="col">인증 간극</th><th scope="col">포착 비율</th><th scope="col">NEI</th><th scope="col">$\\ell$</th></tr></thead><tbody>
{per_rows}
</tbody></table></div>
<p class="fine">null 열은 null 그래프들의 $p_{{\\rm sat}}$ 중앙값이다. 간극·포착 비율·NEI는 실측망 앞의 50개 endpoint로 계산했다. <a download="typec-typeA-nonroad.zip" href="ZIPDATA">계산 코드와 결과 ZIP</a></p>
</div></details>
</div></section>
'''
buf = io.BytesIO()
with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in ['fds.py', 'run_scan.py', 'grid_sweep.py', 'trees_exhaustive.py', 'trees_random.py', 'PREREG.md', 'psat_scan_165.csv', 'psat_fits.csv', 'grid_psat.csv']:
        z.write(f'{F}/{p}', f'typec-typeA-nonroad/synthetic/{p}')
    z.writestr('typec-typeA-nonroad/synthetic/trees_psat.csv', TT[['N', 'leaves', 'diam', 'rank', 'null', 'lmin', 'src', 'g6']].to_csv(index=False))
    for p in ['census_io.py', 'psatA.py', 'certB.py', 'sbmC.py', 'real50.py', 'analyze.py', 'fig2g.py', 'build_2g.py', 'typeA_nonroad_psat_N2000.csv', 'typeA_nonroad_certgap_60.csv', 'typeA_nonroad_tests.csv', 'no_terminal_3.csv', 'fig_gap_split.pdf']:
        z.write(f'{H}/{p}', f'typec-typeA-nonroad/typeA_nonroad/{p}')
    z.writestr('typec-typeA-nonroad/README.txt', 'Type C section 2g.\nsynthetic/: pre-registered p_sat scan (PREREG.md, run_scan.py), square-grid sweep, tree checks.\ntypeA_nonroad/: read-only use of the Type A census store; set NEI_S9 to the store path (graphs, null samplers, X/ stored terminals).\n  psatA.py: certified F_inf + 2d statistics for real, G(n,m), degree nulls (N<=2100); sbmC.py: the same for SBM and DC-SBM nulls;\n  certB.py: 2d statistics only (N>2100); real50.py: matched M=50 and exact rescaling; analyze.py: tables and paired tests; fig2g.py: figure.\n')
sec = sec.replace('ZIPDATA', 'data:application/zip;base64,' + base64.b64encode(buf.getvalue()).decode())
open(f'{H}/sec2g.html', 'w', encoding='utf-8').write(sec)
print(len(sec), len(buf.getvalue()), nA, nB)
