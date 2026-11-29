"""build_tab.py R PASTED_TEX OUT_DIR OUT_TEX [CSV] -- Table tab:module (both table* blocks) with every terminal-dependent entry
the mean over the first R disjoint blocks of M=50 terminals (mod_r5m50.py output), category rows with source citations,
and a caption stating the sampling.  Row order, categories and the partition counts come from PASTED_TEX.
Formats: f_inter 3 d.p.; I_intra/I_inter, rho_mod/rho_all, n_eff^or 3 s.f.; ell_sh 2 d.p.; n_st 1 d.p.; A^or, AMI 3 d.p.
Dashes: whole row = single-block dc partition; ell_sh = no shell with >= 5 pairs of each kind; A^or / AMI = undefined in all
R blocks (A^or needs 1 < n_st < 50; AMI needs that and 1 < k < 50 spectral classes).  A^or and AMI defined in only some of
the R blocks are averaged over those blocks and marked with the number of blocks as a superscript.
Also prints diagnostics (block 0 = the stored first-50 values; R-mean vs block 0; defined-block counts; text summaries)."""
import os, re, sys, json, glob
import numpy as np
R = int(sys.argv[1]); PASTED, OUTD, OUT = sys.argv[2:5]; CSV = sys.argv[5] if len(sys.argv) > 5 else None
WORD = {5: 'five', 10: 'ten'}[R]
CITES = {
    'Social networks': 'nr,rozemberczki2019gemsec,traud2012social,leskovec2010signed,soc-hamsterster,massa2009bowling',
    'Brain networks': 'nr,bock2011network,kasthuri2015saturated,takemura2013visual',
    'Power grids': 'kim2018chile,nr,davis2011university,watts1998collective',
    'Retweet networks': 'nr',
    'Interaction networks': 'nr,isella2011what,michalski2011matching,stehle2011high,eagle2006reality',
    'Biological networks': 'nr,cho2014wormnet',
    'Collaboration networks': 'nr,newman2006finding,batagelj2000some',
    'Web networks': 'nr,adamic2005political',
    'Chemical compounds': 'nr,borgwardt2005protein',
    'Ecological networks': 'nr',
    'Transportation, airport': 'opsahl2011anchorage',
    'Economic networks': 'nr,davis2011university',
    'Infrastructure networks': 'nr',
    'Technological networks': 'nr',
}
CAPTION = (
    r"\caption{Module resolution of the 63 non-road networks, grouped by category (sources cited in the category rows) and ordered by $N$. "
    r"$B$ and $B_{\rm dc}$: numbers of blocks of the plain and degree-corrected partitions; all other columns use the latter, and a row of dashes "
    r"marks a single-block partition (five networks). Every other entry is the mean over " + WORD + r" disjoint blocks of $M=50$ terminal "
    r"configurations of the empirical network, the $R=" + str(R) + r"$, $M=50$ sampling of its null realizations (Sec.~\ref{sec:data}). "
    r"Pair partition: $f_{\rm inter}$, fraction of inter-module pairs; $\mathcal I_{\rm intra}/\mathcal I_{\rm inter}$, Eq.~(\ref{eq:pairsplit}); "
    r"$\ell_{\rm sh}$, the same ratio at equal shortest-path distance (Sec.~\ref{sec:module}; dash: no shell with five pairs of each kind, five networks). "
    r"$\rho_{\rm mod}/\rho_{\rm all}$: median Procrustes residual of the modules with at least ten nodes over that of the whole network. "
    r"Orientation states among the 50 configurations of a block, Eq.~(\ref{eq:orient}): $B'$, modules with at least three nodes; "
    r"$n_{\rm st}$ and $n^{\rm or}_{\rm eff}$, number and effective number of states; $A^{\rm or}$, Eq.~(\ref{eq:adjusted}), defined for $1<n_{\rm st}<50$; "
    r"AMI, adjusted mutual information between the orientation states and the spectral classes at $\epsilon=0.03$ of the same 50 configurations, "
    r"defined when both partitions are nontrivial. $A^{\rm or}$ and AMI are averaged over the blocks in which they are defined, "
    r"with the number of such blocks as a superscript when it is below " + WORD + r"; a dash marks a network with no such block.}")

L = open(PASTED, encoding='utf-8').read().split('\n')
O = {}
for f in glob.glob(os.path.join(OUTD, '*.json')):
    o = json.load(open(f)); O[o['name'].replace('_', ' ')] = o
assert len(O) == 63, len(O)


def f3(x):   # 3 significant figures, no trailing point
    s = f'{x:#.3g}'
    return s[:-1] if s.endswith('.') else s


def agg(o, R):
    bl = o['blocks'][:R]; m = lambda k: float(np.mean([b[k] for b in bl]))
    assert len({b['f_inter'] for b in bl}) == 1 and len({b['B_prime'] for b in bl}) == 1
    rat = [b['I_intra'] / b['I_inter'] for b in bl]; rho = [b['rho_mod'] / b['rho_all'] for b in bl]
    A = [b['A'] for b in bl if b['A'] == b['A']]; AMI = [b['AMI'] for b in bl if b['AMI'] == b['AMI']]
    ell = [b['ell_sh'] for b in bl]; has_shell = all(b['n_shell'] > 0 for b in bl); assert has_shell or all(b['n_shell'] == 0 for b in bl)
    return dict(f_inter=bl[0]['f_inter'], ratio=float(np.mean(rat)), ratio_sd=float(np.std(rat, ddof=1)), ratio_of_means=m('I_intra') / m('I_inter'),
                ell=float(np.mean(ell)) if has_shell else float('nan'), ell_sd=float(np.std(ell, ddof=1)) if has_shell else float('nan'),
                rho=float(np.mean(rho)), rho_sd=float(np.std(rho, ddof=1)), B_prime=bl[0]['B_prime'], n_st=m('n_st'), n_st_sd=float(np.std([b['n_st'] for b in bl], ddof=1)),
                n_eff=m('n_eff'), n_eff_sd=float(np.std([b['n_eff'] for b in bl], ddof=1)),
                A=float(np.mean(A)) if A else float('nan'), nA=len(A), AMI=float(np.mean(AMI)) if AMI else float('nan'), nAMI=len(AMI),
                n_st_all50=sum(b['n_st'] == 50 for b in bl), spec_k=m('spec_k'), spec_neff=m('spec_neff'), I=m('I'))


def num(s, n=None):
    """A number as a table cell: a negative value or a superscript (number of defined blocks) is set in math mode."""
    sup = '' if n is None or n >= R else f'^{{({n})}}'
    return f'${s}{sup}$' if (s.startswith('-') or sup) else s


def cell(a):
    z = lambda x: '0.000' if abs(round(x, 3)) == 0 else f'{x:.3f}'
    amic = '---' if a['nAMI'] == 0 else num(z(a['AMI']), a['nAMI'])
    ac = '---' if a['nA'] == 0 else num(z(a['A']), a['nA'])
    return [f"{a['f_inter']:.3f}", f3(a['ratio']), '---' if a['ell'] != a['ell'] else num(f"{a['ell']:.2f}"), f3(a['rho']), str(a['B_prime']),
            f"{a['n_st']:.1f}", f3(a['n_eff']), ac, amic]


out, rows, AG = [], [], {}
for l in L:
    if l.startswith(r'\caption{Module resolution'):
        out.append(CAPTION); continue
    mcat = re.match(r'(\\multicolumn\{13\}\{@\{\}l\}\{\\mk\w+\{[^}]*\}(?:\{[^}]*\})*\\ \\textit\{)([^}]*)(\}\} \\\\)$', l)
    if mcat:
        out.append(f'{mcat.group(1)}{mcat.group(2)}~\\cite{{{CITES[mcat.group(2)]}}}{mcat.group(3)}'); continue
    if l.startswith(r'\quad '):
        f = [x.strip() for x in l.rstrip().rstrip('\\').rstrip().split('&')]; name = f[0].replace(r'\quad', '').strip()
        o = O[name]; assert int(f[1]) == o['N'] and int(f[2]) == o['B'] and int(f[3]) == o['Bd'], (name, f[1:4], o['N'], o['B'], o['Bd'])
        if o.get('single_block'):
            out.append(l); rows.append((name, None)); continue
        a = agg(o, R); AG[name] = a; rows.append((name, a))
        out.append(r'\quad ' + ' & '.join([name] + f[1:4] + cell(a)) + r' \\'); continue
    out.append(l)
open(OUT, 'w', encoding='utf-8').write('\n'.join(out))
print('wrote', OUT, 'rows', len(rows), 'multi-block', len(AG))
if CSV:
    import csv
    ks = ['f_inter', 'ratio', 'ratio_sd', 'ratio_of_means', 'ell', 'ell_sd', 'rho', 'rho_sd', 'B_prime', 'n_st', 'n_st_sd', 'n_eff', 'n_eff_sd', 'A', 'nA', 'AMI', 'nAMI', 'n_st_all50', 'spec_k', 'spec_neff', 'I']
    with open(CSV, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['name', 'N', 'B', 'B_dc', 'R', 'M'] + ks)
        for name, a in rows:
            o = O[name]; w.writerow([name, o['N'], o['B'], o['Bd'], R, 50] + ([a[k] for k in ks] if a else []))
    print('wrote', CSV)

# ---------------------------------------------------------------- diagnostics
print(f'\n== defined-block counts (R={R}) ==')
print('A^or  : all', sum(a['nA'] == R for a in AG.values()), 'partial', sum(0 < a['nA'] < R for a in AG.values()), 'none', sum(a['nA'] == 0 for a in AG.values()))
print('AMI   : all', sum(a['nAMI'] == R for a in AG.values()), 'partial', sum(0 < a['nAMI'] < R for a in AG.values()), 'none', sum(a['nAMI'] == 0 for a in AG.values()))
print('partial A^or :', {n: a['nA'] for n, a in AG.items() if 0 < a['nA'] < R})
print('partial AMI  :', {n: a['nAMI'] for n, a in AG.items() if 0 < a['nAMI'] < R})
print('n_st = 50 in all blocks:', sum(a['n_st_all50'] == R for a in AG.values()), ' n_st = 1 in all blocks:', [n for n, a in AG.items() if a['n_st'] == 1])
print('ell dash:', [n for n, a in AG.items() if a['ell'] != a['ell']])
print(f'\n== text summaries over the {len(AG)} multi-block networks (R={R} means) ==')
rat = np.array([a['ratio'] for a in AG.values()]); print('I_intra > I_inter:', int((rat > 1).sum()), '/', rat.size, ' median ratio', round(float(np.median(rat)), 2))
ell = np.array([a['ell'] for a in AG.values() if a['ell'] == a['ell']]); print('ell_sh > 0:', int((ell > 0).sum()), '/', ell.size, ' median', round(float(np.median(ell)), 2))
rho = np.array([a['rho'] for a in AG.values()]); print('rho ratio median', round(float(np.median(rho)), 2), ' < 1:', int((rho < 1).sum()), '/', rho.size)
ne = np.array([a['n_eff'] for a in AG.values()]); print('n_eff^or median', round(float(np.median(ne)), 1), ' n_st median', round(float(np.median([a['n_st'] for a in AG.values()])), 1))
sm = {n: a for n, a in AG.items() if O[n]['N'] <= 2000}; lg = {n: a for n, a in AG.items() if O[n]['N'] > 2000}
for lab, g in (('N<=2000', sm), ('N>2000', lg), ('all', AG)):
    am = np.array([a['AMI'] for a in g.values() if a['nAMI'] > 0]); A_ = np.array([a['A'] for a in g.values() if a['nA'] > 0])
    print(f'{lab}: n={len(g)}  AMI defined {am.size} median {np.median(am):.3f} max {am.max():.3f} | A^or defined {A_.size} median {np.median(A_):.3f}' if am.size else f'{lab}: n={len(g)} AMI none')
print('\n== R-mean vs block 0 (the stored first-50 values): entries whose displayed value changes ==')
nchg = 0
for name, a in AG.items():
    b0 = agg(O[name], 1); c0, cR = cell(b0), cell(a)
    d = [(k, x, y) for k, x, y in zip(('f_inter', 'ratio', 'ell', 'rho', "B'", 'n_st', 'n_eff', 'A', 'AMI'), c0, cR) if x != y]
    nchg += bool(d)
    if d:
        print(' ', name, ' | '.join(f'{k}: {x} -> {y}' for k, x, y in d))
print('networks with at least one changed entry:', nchg, '/', len(AG))
print('\n== largest block-to-block spreads (sd / |mean|) ==')
for k, sd in (('ratio', 'ratio_sd'), ('rho', 'rho_sd'), ('n_eff', 'n_eff_sd')):
    cv = sorted(((a[sd] / abs(a[k]) if a[k] else 0, n) for n, a in AG.items()), reverse=True)[:5]
    print(' ', k, [(n, round(c, 2)) for c, n in cv])
print('ratio: mean of ratios vs ratio of means, max relative difference',
      round(max(abs(a['ratio'] / a['ratio_of_means'] - 1) for a in AG.values()), 3))
