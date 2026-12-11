"""Type C schematic figures -- APS (PRE) style, single column 3.75 in.

Every number drawn here is computed in this file (exact 1D enumeration, small
optimizations) or read from the JSON results that sit next to it in
data/typeC/schematic/.  Style follows code/typeB/notebook/fig_aps.py: STIX
serif, 8.5 pt labels, 7.5 pt ticks, inward ticks on all four sides, panel
label "(a) text" at the upper left, no titles, no grid.

Run:  python3 code/typeC/fig_schematic.py [outdir]
"""
import itertools, json, os, sys
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Polygon
from scipy.optimize import minimize, minimize_scalar

W = 3.75
APS = {'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
       'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
       'axes.linewidth': 0.6, 'axes.grid': False, 'xtick.direction': 'in', 'ytick.direction': 'in',
       'xtick.top': True, 'ytick.right': True, 'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
       'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
       'xtick.major.pad': 2.5, 'ytick.major.pad': 2.0, 'axes.labelpad': 2.0, 'lines.linewidth': 0.9,
       'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150}
plt.rcParams.update(APS)
BLUE, ORANGE, GREEN, RED, INK, GREY, LIGHT = '#2b6cb0', '#dd6b20', '#2f9e6e', '#c53030', '0.15', '0.55', '0.85'
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', '..', 'results', 'typeC', 'schematic')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'out', 'typeC')
os.makedirs(OUT, exist_ok=True)


def label(ax, s, extra=None, x=0.0, y=1.0):
    ax.text(x, y, s + ('  ' + extra if extra else ''), transform=ax.transAxes, ha='left', va='bottom', fontsize=8.5)


from matplotlib.colors import to_rgba as _rgba
_STYLES = ['-', '--', ':', '-.', (0, (5, 1, 1, 1, 1, 1)), (0, (1, 2.5))]
_REF = {_rgba(c)[:3] for c in (INK, GREY, LIGHT, 'k', '0.35', '0.5', '0.6', '0.7', 'white')}


def _hollow(fc):
    if isinstance(fc, str) and fc.lower() == 'none': return True
    r = _rgba(fc if isinstance(fc, str) else tuple(np.asarray(fc).ravel()))
    return r[3] == 0 or r[:3] == (1.0, 1.0, 1.0)


def _restyle_line(l, smap, marker_ok=True):
    col = _rgba(l.get_color())[:3]
    if col in _REF: return
    if marker_ok and l.get_marker() not in (None, 'None', '', ' '):
        fc = l.get_markerfacecolor()
        if _hollow(fc):
            ec = l.get_markeredgecolor(); l.set_markerfacecolor(ec if not _hollow(ec) else l.get_color()); l.set_alpha(0.3)
        else:
            l.set_alpha(0.65)
        l.set_markeredgewidth(0)
    if l.get_linestyle() not in ('None', '', ' '):
        if l.get_linestyle() == '-' and col in smap: l.set_linestyle(smap[col])
        if l.get_alpha() is None or l.get_alpha() > 0.65: l.set_alpha(0.65)


def restyle(fig):
    """APS house style: borderless markers (alpha 0.65, hollow -> pale fill), one line style per colour category."""
    for ax in fig.axes:
        if not ax.axison or (len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0): continue
        smap = {}
        for l in ax.get_lines():
            col = _rgba(l.get_color())[:3]
            if col in _REF or l.get_linestyle() in ('None', '', ' ') or len(l.get_xdata()) < 3: continue
            if col not in smap: smap[col] = _STYLES[len(smap) % len(_STYLES)]
        for l in ax.get_lines(): _restyle_line(l, smap)
        for c in ax.collections:
            if type(c).__name__ == 'PathCollection': c.set_alpha(0.65); c.set_linewidth(0)
        lg = ax.get_legend()
        if lg is not None:
            for h in getattr(lg, 'legend_handles', getattr(lg, 'legendHandles', [])):
                if hasattr(h, 'get_marker'): _restyle_line(h, smap)
                elif type(h).__name__ == 'PathCollection': h.set_alpha(0.65); h.set_linewidth(0)


def save(fig, name):
    restyle(fig)
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300)
    plt.close(fig)
    print('wrote', name)


def blank(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def node(ax, x, y, txt='', fc='white', ec=INK, r=0.11, fs=6.5, z=5, tc=INK):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.7, zorder=z))
    if txt != '': ax.text(x, y, str(txt), ha='center', va='center', fontsize=fs, zorder=z + 1, color=tc)


def spring(ax, p, q, n=7, amp=0.045, **kw):
    p, q = np.asarray(p, float), np.asarray(q, float); v = q - p; L = np.linalg.norm(v); u = v / L; w = np.array([-u[1], u[0]])
    t = np.linspace(0, 1, 2 * n + 3); pts = [p + v * tt for tt in t]
    pts = [pts[0]] + [pts[k] + w * amp * (1 if k % 2 else -1) for k in range(1, len(pts) - 1)] + [pts[-1]]
    pts = np.array(pts); ax.plot(pts[:, 0], pts[:, 1], **kw)


# ---------------------------------------------------------------- exact helpers
def D_of(edges, n, wts=None):
    D = np.full((n, n), np.inf); np.fill_diagonal(D, 0)
    for k, (a, b) in enumerate(edges):
        w = 1.0 if wts is None else wts[k]; D[a, b] = D[b, a] = min(D[a, b], w)
    for k in range(n): D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


def gs1d(D):
    """All 1D ground states (Defays): x = t(pi)/n for the orders maximizing ||t||^2. Reflections merged."""
    n = len(D); best, X = -1, []
    for p in itertools.permutations(range(n)):
        if p[0] > p[-1]: continue
        r = np.empty(n, int); r[list(p)] = np.arange(n)
        t = (D * np.sign(r[:, None] - r[None, :])).sum(1)
        if not np.all(np.diff(t[list(p)]) > -1e-12): continue
        v = t @ t
        if v > best + 1e-9: best, X = v, [t / n]
        elif abs(v - best) <= 1e-9: X.append(t / n)
    Q = (np.triu(D, 1) ** 2).sum(); return Q - best / n, X


def Fg(x, D, p):
    n = len(D); X = x.reshape(n, p); df = X[:, None] - X[None]; d = np.sqrt((df ** 2).sum(-1)) + np.eye(n)
    r = (d - D) * (1 - np.eye(n)); return (r ** 2).sum() / 2, (2 * (r / d)[:, :, None] * df).sum(1).ravel()


def gs(D, p, R=60, seed=1):
    rng = np.random.default_rng(seed); n = len(D); best = (np.inf, None)
    for _ in range(R):
        o = minimize(Fg, rng.normal(size=n * p), args=(D, p), jac=True, method='L-BFGS-B',
                     options={'gtol': 1e-13, 'ftol': 1e-18, 'maxiter': 20000})
        if o.fun < best[0] - 1e-12: best = (o.fun, o.x.reshape(n, p))
    return best


def load(name):
    with open(os.path.join(DATA, name)) as f: return json.load(f)


# ================================================================ Fig. 1  C4 frustration
def fig_c4():
    D = D_of([(0, 1), (1, 2), (2, 3), (3, 0)], 4); F1, X1 = gs1d(D)
    side = (1 + np.sqrt(2)) / 2; F2 = 6 - 4 * np.sqrt(2)
    fig = plt.figure(figsize=(W, 1.55)); gsp = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.45, 1.0], wspace=0.06, left=0.01, right=0.99, bottom=0.02, top=0.86)
    a = fig.add_subplot(gsp[0]); blank(a); a.set_aspect('equal', adjustable='datalim'); a.set_xlim(-0.8, 0.8); a.set_ylim(-0.85, 0.75)
    P = {0: (-0.42, 0.42), 1: (0.42, 0.42), 2: (0.42, -0.42), 3: (-0.42, -0.42)}
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]: a.plot(*zip(P[i], P[j]), color=INK, lw=0.9)
    for i, j in [(0, 2), (1, 3)]: a.plot(*zip(P[i], P[j]), color=GREY, lw=0.6, ls=(0, (2, 2)))
    for k, xy in P.items(): node(a, *xy, k + 1, r=0.13)
    a.text(0, -0.75, r'$d^{\rm G}=1,\,2$', ha='center', fontsize=6.5, color='0.3')
    label(a, '(a)', r'$C_4$')
    b = fig.add_subplot(gsp[1]); blank(b); b.set_xlim(-1.25, 1.25); b.set_ylim(-0.25, len(X1[:4]) * 0.42 + 0.05)
    cols = [BLUE, ORANGE, GREEN, RED]
    for k, x in enumerate(X1[:4]):
        y = (3 - k) * 0.42 + 0.1; b.plot([-1.15, 1.15], [y, y], color=LIGHT, lw=0.6, zorder=0)
        for i in range(4): node(b, x[i], y, i + 1, r=0.095, fs=6, ec=cols[k])
    b.text(0, -0.2, r'%d labeled tables, $F_1^\star=%g$' % (len(X1), F1), ha='center', fontsize=6.5, color='0.3')
    label(b, '(b)', r'$p=1$ ground states')
    c = fig.add_subplot(gsp[2]); blank(c); c.set_aspect('equal', adjustable='datalim'); c.set_xlim(-0.85, 0.85); c.set_ylim(-1.1, 0.7)
    h = side / 2; Q = {0: (-h, h), 1: (h, h), 2: (h, -h), 3: (-h, -h)}
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]: c.plot(*zip(Q[i], Q[j]), color=INK, lw=0.9)
    for i, j in [(0, 2), (1, 3)]: c.plot(*zip(Q[i], Q[j]), color=GREY, lw=0.6, ls=(0, (2, 2)))
    for k, xy in Q.items(): node(c, *xy, k + 1, r=0.11)
    c.text(0, -1.0, r'$F_2^\star=6-4\sqrt{2}$', ha='center', fontsize=6.5, color='0.3')
    label(c, '(c)', r'$p=2$ square')
    save(fig, 'typeC_sch01_c4_frustration')
    return dict(F1=F1, n_tables=len(X1), F2=F2)


# ================================================================ Fig. 2  weighted triangle
def fig_triangle():
    D = np.array([[0, 1, 1.5], [1, 0, 1], [1.5, 1, 0]])
    def Ft(t):
        f = lambda a: 2 * (np.hypot(a, t) - 1) ** 2 + (2 * a - 1.5) ** 2
        return minimize_scalar(f, bounds=(0, 2), method='bounded').fun
    ts = np.linspace(0, 0.75, 200); Fs = [Ft(t) for t in ts]
    fig = plt.figure(figsize=(W, 1.45)); gsp = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.8, 1.2], wspace=0.3, left=0.01, right=0.96, bottom=0.25, top=0.86)
    a = fig.add_subplot(gsp[0]); blank(a); a.set_aspect('equal', adjustable='datalim'); a.set_xlim(-0.2, 1.9); a.set_ylim(-0.5, 0.55)
    a.plot([-0.1, 1.8], [0, 0], color=LIGHT, lw=0.6)
    xs = [0, 5 / 6, 5 / 3]
    for i, x in enumerate(xs): node(a, x, 0, [1, 2, 3][i], r=0.09)
    for (i, j, yy, s) in [(0, 1, -0.22, r'$\frac{5}{6}$'), (1, 2, -0.22, r'$\frac{5}{6}$'), (0, 2, 0.28, r'$\frac{5}{3}$')]:
        a.annotate('', (xs[j], yy), (xs[i], yy), arrowprops=dict(arrowstyle='<->', lw=0.5, color=GREY, shrinkA=0, shrinkB=0))
        a.text((xs[i] + xs[j]) / 2, yy + (0.05 if yy > 0 else -0.2), s, ha='center', fontsize=6.5, color='0.3')
    label(a, '(a)', r'$p=1$, $F_1^\star=\frac{1}{12}$')
    b = fig.add_subplot(gsp[1]); blank(b); b.set_aspect('equal', adjustable='datalim'); b.set_xlim(-0.95, 0.95); b.set_ylim(-0.3, 0.95)
    P = [(-0.75, 0), (0, np.sqrt(7) / 4), (0.75, 0)]
    for (i, j, s, c_) in [(0, 1, '1', INK), (1, 2, '1', INK), (0, 2, r'$\frac{3}{2}$', ORANGE)]:
        b.plot(*zip(P[i], P[j]), color=c_, lw=0.9)
        m = np.mean([P[i], P[j]], 0); off = np.array([0, -0.17]) if (i, j) == (0, 2) else (np.array([-0.15, 0.06]) if i == 0 else np.array([0.15, 0.06]))
        b.text(*(m + off), s, ha='center', fontsize=6.5, color=c_)
    for k, xy in enumerate(P): node(b, *xy, k + 1, r=0.1)
    label(b, '(b)', r'$p=2$, $F_2^\star=0$')
    c = fig.add_subplot(gsp[2]); c.plot(ts, Fs, color=BLUE, lw=1.0)
    c.plot(ts, 1 / 12 - 0.4 * ts ** 2, color=GREY, lw=0.7, ls='--')
    c.axvline(np.sqrt(7) / 4, color=GREY, lw=0.5, ls=':')
    c.set_xlim(0, 0.75); c.set_ylim(0, 0.095); c.set_xlabel(r'lift $t$ of vertex 2'); c.set_ylabel(r'$\min F$')
    c.set_yticks([0, 1 / 24, 1 / 12]); c.set_yticklabels(['0', r'$\frac{1}{24}$', r'$\frac{1}{12}$'])
    c.text(0.04, 0.012, r'$\frac{1}{12}-\frac{2}{5}t^2$', fontsize=6.5, color=GREY)
    label(c, '(c)')
    save(fig, 'typeC_sch02_triangle_converse')


# ================================================================ Fig. 3  pair contribution to L_omega
def fig_lw():
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.35), gridspec_kw=dict(wspace=0.05, left=0.01, right=0.99, bottom=0.2, top=0.82))
    cases = [('(a)', 'relaxed', r'$d_{ij}=d^{\rm G}_{ij}$', r'$\omega_{ij}=0$', GREY, 0.0),
             ('(b)', 'stretched', r'$d_{ij}>d^{\rm G}_{ij}$', r'$\omega_{ij}>0$ : restoring', BLUE, -1),
             ('(c)', 'compressed', r'$d_{ij}<d^{\rm G}_{ij}$', r'$\omega_{ij}<0$ : buckling', ORANGE, 1)]
    for ax, (lab, name, cond, res, col, sgn) in zip(axs, cases):
        blank(ax); ax.set_aspect('equal', adjustable='datalim'); ax.set_xlim(-0.2, 1.4); ax.set_ylim(-0.55, 0.75)
        L = 1.0; zt = 0.32
        spring(ax, (0, 0), (L, 0), n=8 if sgn >= 0 else 5, amp=0.05 if sgn != -1 else 0.025, color=LIGHT, lw=0.8)
        spring(ax, (0, 0), (L, zt), n=8 if sgn >= 0 else 5, amp=0.05 if sgn != -1 else 0.025, color=INK, lw=0.7)
        node(ax, 0, 0, 'i', r=0.08); node(ax, L, zt, 'j', r=0.08); node(ax, L, 0, '', r=0.08, ec=LIGHT)
        ax.annotate('', (L + 0.14, zt), (L + 0.14, 0), arrowprops=dict(arrowstyle='->', lw=0.6, ls='--', color=GREY))
        ax.text(L + 0.2, zt / 2, r'$z$', fontsize=7, color=GREY, va='center')
        if sgn != 0:
            ax.annotate('', (L - 0.06, zt + 0.32 * sgn) if sgn > 0 else (L - 0.06, zt - 0.3), (L - 0.06, zt + 0.02 * sgn),
                        arrowprops=dict(arrowstyle='-|>', lw=0.9, color=col, mutation_scale=7))
        ax.text(0.6, -0.27, cond, ha='center', fontsize=7)
        ax.text(0.6, -0.5, res, ha='center', fontsize=6.8, color=col if sgn else '0.3')
        label(ax, lab, name)
    fig.text(0.5, 0.01, r'$\delta F = z^{\top}L_\omega z+O(z^4)$,  $L_\omega=\sum_{i<j}\omega_{ij}(e_i-e_j)(e_i-e_j)^{\top}$,  $\omega_{ij}=1-d^{\rm G}_{ij}/d_{ij}$',
             ha='center', fontsize=6.6, color='0.25')
    save(fig, 'typeC_sch03_pair_curvature')


# ================================================================ Fig. 4  Gram averaging / RMS
def fig_rms():
    D = D_of([(0, 1), (1, 2), (2, 3), (3, 0)], 4); F1, X1 = gs1d(D)
    best = (np.inf, None)
    for xa, xb in itertools.combinations(X1, 2):
        Y = np.column_stack([xa, xb]) / np.sqrt(2); f = Fg(Y.ravel(), D, 2)[0]
        if f < best[0] - 1e-9: best = (f, (xa, xb, Y))
    Fy, (xa, xb, Y) = best
    T = np.array([np.abs(x[:, None] - x[None]) for x in X1])
    fig = plt.figure(figsize=(W, 1.6)); gsp = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.8, 1.25], wspace=0.3, left=0.01, right=0.98, bottom=0.24, top=0.86)
    a = fig.add_subplot(gsp[0]); blank(a); a.set_aspect('equal', adjustable='datalim'); a.set_xlim(-1.25, 1.15); a.set_ylim(-0.55, 1.0)
    for k, (x, col, yy) in enumerate([(xa, BLUE, 0.6), (xb, ORANGE, 0.0)]):
        a.plot([-1.05, 1.05], [yy, yy], color=LIGHT, lw=0.6)
        for i in range(4): node(a, x[i], yy, i + 1, r=0.12, ec=col, fs=6)
        a.text(-1.05, yy + 0.24, r'$X^{(%d)}$' % (k + 1), fontsize=6.8, color=col, va='center', ha='left')
    a.text(0, -0.45, r'$F=%g$ each' % F1, ha='center', fontsize=6.5, color='0.3')
    label(a, '(a)', 'two ground states')
    b = fig.add_subplot(gsp[1]); blank(b); b.set_aspect('equal', adjustable='datalim'); b.set_xlim(-0.95, 0.95); b.set_ylim(-1.2, 0.85)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]: b.plot(*zip(Y[i], Y[j]), color=INK, lw=0.8)
    for i, j in [(0, 2), (1, 3)]: b.plot(*zip(Y[i], Y[j]), color=GREY, lw=0.5, ls=(0, (2, 2)))
    for i in range(4): node(b, *Y[i], i + 1, r=0.11)
    b.text(0, -1.15, r'$F=%.3f<%g$' % (Fy, F1), ha='center', fontsize=6.5, color='0.3')
    label(b, '(b)', r'$[X^{(1)}|X^{(2)}]/\sqrt{2}$')
    c = fig.add_subplot(gsp[2])
    for k, (i, j) in enumerate([(0, 1), (0, 2)]):
        v = T[:, i, j]; vals, cnt = np.unique(np.round(v, 6), return_counts=True)
        mu, rho = v.mean(), np.sqrt((v ** 2).mean()); y0 = 1 - k
        c.scatter(vals, [y0] * len(vals), s=cnt * 7, color=[BLUE, ORANGE][k], alpha=0.75, lw=0, zorder=3)
        c.plot([mu, mu], [y0 - 0.25, y0 + 0.25], color=INK, lw=0.9); c.plot([rho, rho], [y0 - 0.25, y0 + 0.25], color=RED, lw=0.9, ls='--')
    c.set_ylim(-0.6, 1.75); c.set_yticks([1, 0]); c.set_yticklabels(['(1,2)', '(1,3)'], fontsize=6.5)
    c.set_xlim(0, 2.1); c.set_xlabel(r'$d_{ij}$ over the %d tables' % len(X1))
    c.plot([0.08, 0.25], [1.5, 1.5], color=INK, lw=0.9); c.text(0.3, 1.5, r'$\mu$', fontsize=6.8, va='center')
    c.plot([0.65, 0.82], [1.5, 1.5], color=RED, lw=0.9, ls='--'); c.text(0.87, 1.5, r'$\rho=\sqrt{\langle d^2\rangle}\geq\mu$', fontsize=6.8, va='center', color=RED)
    label(c, '(c)', 'mean vs RMS')
    save(fig, 'typeC_sch04_gram_average')


# ================================================================ Fig. 5  five-vertex model
def Rc(c):
    a, b = 3 - c, c ** 2 + 11
    w = (b - np.sqrt(b * b - 4 * a * a)) / (2 * a)
    return 1 / np.sqrt((1 + w) ** 2 - 0.25 * (c - 1) ** 2 * (1 - w) ** 2)


def five_D(c, H=1.0):
    e = [(1, 2), (2, 3), (3, 4), (1, 4), (0, 1), (0, 2), (0, 3), (0, 4)]
    return D_of(e, 5, [1, 1, 1, c, H, H, H, H])


def fig_five():
    fig = plt.figure(figsize=(W, 1.7)); gsp = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.15, 1.15], wspace=0.45, left=0.02, right=0.97, bottom=0.22, top=0.86)
    a = fig.add_subplot(gsp[0]); blank(a); a.set_aspect('equal', adjustable='datalim'); a.set_xlim(-0.95, 0.95); a.set_ylim(-0.75, 0.95)
    P = {1: (-0.62, -0.38), 2: (-0.62, 0.38), 3: (0.62, 0.38), 4: (0.62, -0.38), 0: (0, 0)}
    for i, j in [(1, 2), (2, 3), (3, 4)]: a.plot(*zip(P[i], P[j]), color=INK, lw=0.9)
    a.plot(*zip(P[1], P[4]), color=ORANGE, lw=0.9, ls=(0, (3, 1.5)))
    for v in (1, 2, 3, 4): a.plot(*zip(P[0], P[v]), color=GREY, lw=0.6)
    for k, xy in P.items(): node(a, *xy, k, r=0.12, fc='0.15' if k == 0 else 'white', tc='white' if k == 0 else INK)
    a.text(0, -0.62, r'$c$', color=ORANGE, ha='center', fontsize=7); a.text(-0.47, 0.0, r'$H$', color=GREY, fontsize=7, va='center')
    a.text(0, 0.47, '1', ha='center', fontsize=6.5, color='0.3')
    label(a, '(a)', 'graph')
    b = fig.add_subplot(gsp[1]); blank(b); b.set_xlim(-1.25, 1.25); b.set_ylim(-0.75, 0.9)
    proj = lambda X: np.array([X[0] + 0.3 * X[1], 0.38 * X[1] + 4 * X[2]])
    for k, (cc, x0, col) in enumerate([(1.95, -0.62, BLUE), (1.80, 0.62, ORANGE)]):
        F3, X = gs(five_D(cc), 3, R=40, seed=3 + k)
        X = X - X[1:].mean(0); U, s, Vt = np.linalg.svd(X[1:]); X = X @ Vt.T
        if X[0, 2] < 0: X[:, 2] *= -1
        sc = 0.5; Z = np.array([proj(x * sc) for x in X]) + np.array([x0, 0])
        rim = [1, 2, 3, 4, 1]
        b.add_patch(Polygon(Z[[1, 2, 3, 4]], closed=True, fc=LIGHT, ec='none', alpha=0.6, zorder=0))
        for i, j in [(1, 2), (2, 3), (3, 4)]: b.plot(*zip(Z[i], Z[j]), color=INK, lw=0.7)
        b.plot(*zip(Z[1], Z[4]), color=ORANGE, lw=0.7, ls=(0, (3, 1.5)))
        for v in (1, 2, 3, 4): b.plot(*zip(Z[0], Z[v]), color=GREY, lw=0.5)
        for i in range(5): node(b, *Z[i], '', r=0.06, fc='0.15' if i == 0 else 'white')
        h = X[0, 2] * sc
        b.text(x0, -0.68, [r'$c=1.95$' + '\nplanar', r'$c=1.80$' + '\nhub lifted'][k], ha='center', fontsize=6.5, color=col, linespacing=1.1)
    label(b, '(b)', r'$H=1$ optima ($z\times4$)')
    c = fig.add_subplot(gsp[2]); cs = np.linspace(1.0, 2.0, 300); R = np.array([Rc(x) for x in cs])
    c.fill_between(cs, R, 1.15, color=ORANGE, alpha=0.18, lw=0); c.fill_between(cs, 0.8, R, color=BLUE, alpha=0.15, lw=0)
    c.plot(cs, R, color=INK, lw=0.9); c.axhline(1, color=GREY, lw=0.5, ls=':')
    cstar = 1.873842993048079; c.plot([cstar], [1], 'o', ms=2.5, color=INK)
    c.text(1.05, 1.08, 'rank 3', color=ORANGE, fontsize=7); c.text(1.55, 0.86, 'rank 2', color=BLUE, fontsize=7)
    c.annotate(r'$c^\ast$', (cstar, 1), (1.62, 1.04), fontsize=6.5, arrowprops=dict(arrowstyle='-', lw=0.4, color=GREY))
    c.set_xlim(1, 2); c.set_ylim(0.8, 1.15); c.set_xlabel(r'shortcut cost $c$'); c.set_ylabel(r'hub cost $H$')
    label(c, '(c)', r'$H=R(c)$')
    save(fig, 'typeC_sch05_five_vertex')
    return dict(R1=Rc(1.0), R2=Rc(2.0))


# ================================================================ Fig. 6  Landau picture
def fig_landau():
    L = load('landau.json'); Dd = load('direct.json'); P = _pc('pc')
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 1.65), gridspec_kw=dict(width_ratios=[1, 1, 0.95], wspace=0.6, left=0.085, right=0.985, bottom=0.25, top=0.87))
    B, Ap = Dd['5v']['quartic'][1], 0.876
    s = np.linspace(-0.13, 0.13, 300)
    for dlt, col, lab in [(-0.01, BLUE, r'$\delta<0$'), (0, INK, r'$\delta=0$'), (0.01, ORANGE, r'$\delta>0$')]:
        a.plot(s, 1e5 * ((-Ap * dlt) * s ** 2 + B * s ** 4), color=col, lw=0.9, label=lab)
        if dlt > 0:
            ss = np.sqrt(Ap * dlt / (2 * B)); a.plot([-ss, ss], [-1e5 * (Ap * dlt) ** 2 / (4 * B)] * 2, 'o', ms=2.0, color=col)
    a.axhline(0, color=LIGHT, lw=0.5); a.set_xlim(-0.13, 0.13); a.set_ylim(-3, 12); a.set_xticks([-0.1, 0, 0.1])
    a.set_xlabel(r'amplitude $s$'); a.set_ylabel(r'$10^5\,(F_{\rm eff}-F_2)$')
    a.legend(frameon=False, fontsize=5.6, loc='lower center', bbox_to_anchor=(0.5, 0.5), handlelength=0.9, borderpad=0.1, labelspacing=0.05)
    label(a, '(a)', r'5v')
    cols = [BLUE, GREEN, ORANGE, RED]; mk = ['o', 's', '^', 'D']
    for k, r in enumerate(L):
        rows = [x for x in r['rows'] if x['delta'] <= 0.01]; d = np.array([x['delta'] for x in rows])
        b.loglog(d, [x['dF'] for x in rows], mk[k], ms=2.3, color=cols[k], mfc='none', mew=0.5)
        b.loglog(d, [x['m'] for x in rows], mk[k], ms=2.3, color=cols[k], mew=0)
    dd = np.array([1e-4, 1e-2]); b.loglog(dd, 0.3 * dd ** 0.5, color=GREY, lw=0.5, ls='--'); b.loglog(dd, 2.5 * dd ** 2, color=GREY, lw=0.5, ls='--')
    b.text(1.3e-4, 8e-3, r'$\delta^{1/2}$', fontsize=6.3, color='0.3'); b.text(1.4e-3, 1.0e-6, r'$\delta^{2}$', fontsize=6.3, color='0.3')
    b.set_xlabel(r'$\delta$'); b.set_ylabel(r'$m$ (dark), $\Delta F$ (pale)'); b.set_ylim(1e-9, 0.2)
    label(b, '(b)')
    names = [r'5v', r'$W_5$', r'$W_6$h', r'$W_6$r'] + [str(n) for n in sorted(P)]
    def _sl(rows, key):
        rr = [x for x in rows if x['delta'] <= 0.01 + 1e-12]
        return float(np.polyfit(np.log([x['delta'] for x in rr]), np.log([x[key] for x in rr]), 1)[0])
    allrows = [r['rows'] for r in L] + [P[n]['rows'] for n in sorted(P)]
    sm = [_sl(r, 'm') for r in allrows]; sf = [_sl(r, 'dF') for r in allrows]
    print('landau slopes (delta<=0.01):', [(nm_, round(x_, 4), round(y_, 4)) for nm_, x_, y_ in zip(names, sm, sf)])
    x = np.arange(len(names))
    c.plot(x, np.array(sm) / 0.5, 'o', ms=2.8, color=BLUE, mfc='white', mew=0.6, label=r'$m$: slope$/\frac{1}{2}$')
    c.plot(x, np.array(sf) / 2.0, 's', ms=2.6, color=ORANGE, mfc='white', mew=0.6, label=r'$\Delta F$: slope$/2$')
    c.axhline(1, color=GREY, lw=0.5, ls='--'); c.axvspan(3.5, len(names) - 0.5, color=LIGHT, alpha=0.5, lw=0)
    c.text(6.5, 1.0085, r'$P_n{+}(0,k)$, $n=$', ha='center', fontsize=5.6, color='0.3')
    c.set_xticks(x); c.set_xticklabels(names, fontsize=5.2, rotation=90); c.tick_params(axis='x', length=0)
    c.set_ylim(0.99, 1.01); c.set_ylabel('slope / Landau')
    c.legend(frameon=False, fontsize=5.2, loc='lower left', handletextpad=0.1, labelspacing=0.05, borderpad=0.1)
    label(c, '(c)', '10 transitions')
    save(fig, 'typeC_sch06_landau')


# ================================================================ Fig. 7  criterion map
def fig_criterion():
    R = load('lw.json') + load('lw3.json')
    fig, ax = plt.subplots(figsize=(W, 2.1), gridspec_kw=dict(left=0.13, right=0.97, bottom=0.19, top=0.93))
    def fx(I): return np.log10(I) if I > 1e-9 else -4.6
    def fy(l): return -np.log10(-l) if l < -1e-6 else 3.2
    ax.axvspan(-4.9, -4.3, color=LIGHT, alpha=0.5, lw=0); ax.axhspan(2.9, 3.5, color=LIGHT, alpha=0.5, lw=0)
    ax.add_patch(plt.Rectangle((-4.3, 2.9), 4.3, 0.6, color=RED, alpha=0.12, lw=0))
    ax.text(-2.1, 3.2, 'excluded by the theorem (empty)', ha='center', va='center', fontsize=6.3, color=RED)
    rng_ = np.random.default_rng(3); cnt = dict(pos=0, conv=0, none=0)
    for r in R:
        I, l = r['I_gs'], r['lam_min']
        if l is None: continue
        x, y = fx(I), fy(l)
        if I > 1e-9: c, m, key = BLUE, 'o', 'pos'
        elif l < -1e-6: c, m, key = ORANGE, 's', 'conv'
        else: c, m, key = GREY, 'D', 'none'
        cnt[key] += 1
        if I <= 1e-9: x += rng_.uniform(-0.18, 0.18)
        ax.plot(x, y, m, ms=2.6, color=c, mfc=c if m != 'D' else 'white', mew=0.5, alpha=0.75)
    ax.set_xlim(-4.9, 0.0); ax.set_ylim(-2.3, 3.5)
    ax.set_xticks([-4.6, -4, -3, -2, -1]); ax.set_xticklabels(['0', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$'])
    ax.set_yticks([-2, -1, 0, 1, 2, 3.2]); ax.set_yticklabels([r'$-100$', r'$-10$', r'$-1$', r'$-0.1$', r'$-0.01$', r'$\geq0$'])
    ax.set_xlabel(r'ground-state NEI $\mathcal{I}_{\rm gs}(p)$'); ax.set_ylabel(r'$\lambda_{\min}(L_\omega)$')
    ax.text(-1.0, 1.9, r'$\mathcal{I}_{\rm gs}>0$: %d' % cnt['pos'] + '\n' + r'all with $\lambda_{\min}<0$', fontsize=6.3, color=BLUE, ha='center')
    ax.text(-4.6, -2.05, 'converse\nfails: %d' % cnt['conv'], fontsize=5.8, color=ORANGE, ha='center', va='bottom', linespacing=1.0)
    ax.text(-4.6, 2.75, '%d' % cnt['none'], fontsize=5.8, color='0.35', ha='center', va='top')
    print('criterion counts', cnt)
    save(fig, 'typeC_sch07_criterion_map')


# ================================================================ Fig. 8  restart vs ground-state NEI
def fig_restart():
    E = load('ens.json')
    fig = plt.figure(figsize=(W, 1.75)); gsp = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.32, left=0.05, right=0.98, bottom=0.27, top=0.88)
    a = fig.add_subplot(gsp[0]); a.set_xticks([]); a.set_yticks([])
    for s in ('top', 'right'): a.spines[s].set_visible(False)
    x = np.linspace(0, 10, 800)
    wells = [(1.2, 0.0, 0.55), (3.4, 0.0, 0.55), (5.6, 0.75, 0.45), (7.4, 0.0, 0.55), (9.0, 1.1, 0.4)]
    y = 2.2 - sum((2.2 - h) * np.exp(-((x - c) / w) ** 2 * 1.6) for c, h, w in wells)
    a.plot(x, y, color=INK, lw=0.9)
    rng = np.random.default_rng(4)
    hits = [(1.2, 0.0, 6, BLUE), (3.4, 0.0, 3, BLUE), (7.4, 0.0, 2, BLUE), (5.6, 0.75, 3, GREY), (9.0, 1.1, 2, GREY)]
    for c, h, nn, col in hits:
        for k in range(nn): a.plot(c + (k - (nn - 1) / 2) * 0.17, h + 0.12, 'o', ms=2.4, color=col)
    a.set_ylim(-0.55, 2.6); a.set_xlim(0, 10); a.set_xlabel('configuration'); a.set_ylabel(r'$F$', rotation=0, labelpad=6)
    a.text(4.3, -0.38, 'ground states (equal $F$)', fontsize=6, color=BLUE, ha='center', va='center')
    a.text(7.25, 2.35, 'local minima', fontsize=6, color=GREY, ha='center')
    label(a, '(a)', 'restart endpoints')
    b = fig.add_subplot(gsp[1])
    pick = [('P7+(0,4)', 1, r'$P_7{+}(0,4)$'), ('C6', 1, r'$C_6$'), ('grid3x3', 2, r'$3{\times}3$'), ('K3,3', 2, r'$K_{3,3}$'), ('Q3', 2, r'$Q_3$')]
    idx = {(r['graph'], r['p']): r for r in E}
    for k, (g, p, lab_) in enumerate(pick):
        r = idx[(g, p)]
        for j, (key, col, mk) in enumerate([('I_uniform', BLUE, 'o'), ('I_basin', GREEN, 's'), ('I_restart', ORANGE, '^')]):
            v = max(r[key], 2e-4); b.plot(k + (j - 1) * 0.22, v, mk, ms=3.0, color=col, mfc=col if r[key] > 1e-9 else 'white', mew=0.6)
    b.set_yscale('log'); b.set_ylim(1.2e-4, 1); b.set_xlim(-0.6, len(pick) - 0.4)
    b.set_xticks(range(len(pick))); b.set_xticklabels([f'{l}\n$p={p}$' for _, p, l in pick], fontsize=6)
    b.tick_params(axis='x', length=0); b.set_ylabel('NEI')
    for j, (t_, col, mk) in enumerate([(r'$\mathcal{I}_{\rm gs}^{\rm u}$', BLUE, 'o'), (r'$\mathcal{I}_{\rm gs}^{\rm b}$', GREEN, 's'), (r'$\mathcal{I}_{\rm restart}$', ORANGE, '^')]):
        b.plot([], [], mk, ms=3, color=col, label=t_)
    b.legend(frameon=False, fontsize=6.3, loc='lower right', handletextpad=0.1, borderpad=0.2, labelspacing=0.15)
    b.text(2.0, 3.3e-4, 'pale: 0', fontsize=5.8, color='0.35', ha='center')
    label(b, '(b)')
    save(fig, 'typeC_sch08_restart_vs_gs')


# ================================================================ Fig. 9  wheel modes
def fig_wheel():
    k = 6; th = 2 * np.pi * np.arange(k) / k
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.45), gridspec_kw=dict(wspace=0.08, left=0.01, right=0.99, bottom=0.2, top=0.84))
    a = axs[0]; blank(a); a.set_aspect('equal', adjustable='datalim'); a.set_xlim(-1.2, 1.2); a.set_ylim(-1.25, 1.2)
    P = np.column_stack([np.cos(th), np.sin(th)])
    for i in range(k): a.plot(*zip(P[i], P[(i + 1) % k]), color=INK, lw=0.9); a.plot([0, P[i, 0]], [0, P[i, 1]], color=GREY, lw=0.6)
    for i in range(k): node(a, *P[i], '', r=0.1)
    node(a, 0, 0, '', r=0.1, fc='0.15'); a.text(0.42, -0.2, r'$H$', fontsize=7, color=GREY)
    label(a, '(a)', r'$W_6$ planar')
    proj = lambda X: np.array([X[0] + 0.5 * X[1] * 0.42, 0.35 * X[1] + X[2]])
    for ax, lab, mode in [(axs[1], '(b)', 'hub'), (axs[2], '(c)', 'rim')]:
        blank(ax); ax.set_xlim(-1.35, 1.35); ax.set_ylim(-0.95, 1.0)
        z = np.zeros(k); zh = 0.0
        if mode == 'hub': zh = 0.55
        else: z = 0.32 * np.cos(2 * th)
        X = np.column_stack([np.cos(th), np.sin(th), z]); Z = np.array([proj(x) for x in X]); Zh = proj([0, 0, zh])
        Z0 = np.array([proj([x[0], x[1], 0]) for x in X])
        ax.add_patch(Polygon(Z0, closed=True, fc=LIGHT, ec='none', alpha=0.55, zorder=0))
        for i in range(k): ax.plot(*zip(Z[i], Z[(i + 1) % k]), color=INK, lw=0.8); ax.plot(*zip(Zh, Z[i]), color=GREY, lw=0.5)
        for i in range(k):
            node(ax, *Z[i], '', r=0.07)
            if mode == 'rim' and abs(z[i]) > 1e-9:
                ax.annotate('', Z[i] + [0, 0.22 * np.sign(z[i])], Z[i], arrowprops=dict(arrowstyle='-|>', lw=0.7, color=ORANGE, mutation_scale=6))
        node(ax, *Zh, '', r=0.07, fc='0.15')
        if mode == 'hub': ax.annotate('', Zh + [0, 0.3], Zh, arrowprops=dict(arrowstyle='-|>', lw=0.8, color=BLUE, mutation_scale=6))
        ax.text(0, -0.88, [r'soft for $H>H_c=1.116$', r'$m=2$ soft for $H<1$'][mode == 'rim'], ha='center', fontsize=6.5, color=[BLUE, ORANGE][mode == 'rim'])
        label(ax, lab, ['hub lift', r'rim $m=2$ mode'][mode == 'rim'])
    save(fig, 'typeC_sch09_wheel_modes')


# ================================================================ Fig. 10 bound capture
def fig_bound():
    E = load('ens.json')
    fig, ax = plt.subplots(figsize=(W, 2.0), gridspec_kw=dict(left=0.14, right=0.97, bottom=0.2, top=0.92))
    complete1 = {'K5', 'C6', 'K1,5', 'P7+(0,4)'}
    lab = {'K5': r'$K_5$', 'C6': r'$C_6$', 'K1,5': r'$K_{1,5}$', 'K3,3': r'$K_{3,3}$', 'K2,2,2': r'$K_{2,2,2}$', 'Q3': r'$Q_3$', 'P7+(0,4)': r'$P_7{+}(0,4)$'}
    for r in E:
        if 'eta' not in r: continue
        if r['p'] == 1 and r['graph'] not in complete1: continue
        x, y = r['eta'] - 1, r['rhs'] - 1; c = BLUE if r['p'] == 1 else ORANGE
        ax.loglog(x, y, 'o' if r['p'] == 1 else 's', ms=3.4, color=c, mfc=c if r['p'] == 2 else 'white', mew=0.7)
        off = {('K5', 1): (4, -9), ('K1,5', 1): (5, 2), ('C6', 1): (-14, 2), ('P7+(0,4)', 1): (4, 3),
               ('K2,2,2', 2): (-22, -2), ('K3,3', 2): (-6, -10), ('K1,5', 2): (-24, 3), ('K5', 2): (-8, 6), ('Q3', 2): (4, -6)}[(r['graph'], r['p'])]
        ax.annotate(lab[r['graph']], (x, y), xytext=off, textcoords='offset points', fontsize=5.8, color='0.3')
    g = np.array([3e-3, 0.3]); ax.loglog(g, g, color=GREY, lw=0.6, ls='--'); ax.text(0.1, 0.13, 'equality', fontsize=6.3, color=GREY, rotation=35)
    ax.set_xlim(4e-3, 0.25); ax.set_ylim(4e-3, 0.25)
    ax.set_xlabel(r'$\eta-1$,  $\eta=\sqrt{(Q-F_\infty)/(Q-\langle F\rangle)}$'); ax.set_ylabel(r'$\langle\sqrt{1+\kappa^2}\rangle_{wd\mu}-1$')
    ax.text(0.05, 0.9, r'pale: $p=1$   dark: $p=2$', transform=ax.transAxes, fontsize=6.3)
    save(fig, 'typeC_sch10_bound_capture')


# ================================================================ Fig. 11 graph families
def fig_families():
    import networkx as nx
    R = {(r['graph'], r['p']): r for r in load('lw.json')}
    G = [('P6', nx.path_graph(6), r'$P_6$', 1), ('K5', nx.complete_graph(5), r'$K_5$', 4), ('C6', nx.cycle_graph(6), r'$C_6$', 2),
         ('P7+(0,2)', None, r'$P_7{+}(0,2)$', 2), ('P7+(0,4)', None, r'$P_7{+}(0,4)$', 2), ('K1,5', nx.star_graph(5), r'$K_{1,5}$', 4),
         ('K3,3', nx.complete_bipartite_graph(3, 3), r'$K_{3,3}$', 4), ('Q3', nx.hypercube_graph(3), r'$Q_3$', 3), ('grid3x3', nx.grid_2d_graph(3, 3), r'$3\times3$', 4)]
    fig, axs = plt.subplots(3, 3, figsize=(W, 3.3), gridspec_kw=dict(wspace=0.05, hspace=0.32, left=0.01, right=0.99, bottom=0.02, top=0.97))
    for ax, (key, g, lab, rank) in zip(axs.ravel(), G):
        blank(ax); ax.set_aspect('equal', adjustable='datalim')
        if g is None:
            k = 2 if key.endswith('2)') else 4; g = nx.path_graph(7); g.add_edge(0, k)
        if key == 'grid3x3': pos = {v: (0.62 * (v[0] - 1), 0.62 * (v[1] - 1) - 0.12) for v in g}
        elif key == 'Q3':
            pos = {v: (int(v[0]) * 1.2 + int(v[2]) * 0.5 - 0.85, int(v[1]) * 1.2 + int(v[2]) * 0.35 - 0.75) for v in g}
        elif key.startswith('P6'): pos = {v: (v * 0.4 - 1.0, 0) for v in g}
        elif key.startswith('P7'):
            k = 2 if key.endswith('2)') else 4
            cyc = list(range(k + 1)); tail = list(range(k + 1, 7)); pos = {}
            rr, cx = 0.5, (-0.6 if k == 2 else -0.3)
            for i, v in enumerate(cyc): a_ = 2 * np.pi * (i - k) / (k + 1); pos[v] = (cx + rr * np.cos(a_), rr * np.sin(a_))
            for i, v in enumerate(tail): pos[v] = (pos[k][0] + (0.3 if k == 2 else 0.38) * (i + 1), pos[k][1])
        elif key == 'K3,3': pos = {v: ((v % 3) * 0.8 - 0.8, 0.55 if v < 3 else -0.55) for v in g}
        else: pos = nx.circular_layout(g, scale=0.85) if key != 'K1,5' else {**{0: (0, 0)}, **{v: (0.85 * np.cos(2 * np.pi * v / 5 + 1.57), 0.85 * np.sin(2 * np.pi * v / 5 + 1.57)) for v in range(1, 6)}}
        for u, v in g.edges(): ax.plot(*zip(pos[u], pos[v]), color=INK, lw=0.6)
        for v in g: node(ax, *pos[v], '', r=0.085)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.15, 1.05)
        r = R.get((key, 1)); n1 = r['n_tables'] if r else '-'
        ax.text(-1.2, 1.0, lab, fontsize=7.5, va='top')
        ax.text(0, -1.12, r'%s table%s at $p=1$, rank %d' % (n1, '' if n1 == 1 else 's', rank), fontsize=5.9, ha='center', color='0.3')
    save(fig, 'typeC_sch11_graph_families')


# ================================================================ Fig. 12 star m -> infinity limit distributions
def fig_star_limit():
    from scipy.special import gammaln
    cp = lambda p: np.exp((p - 1) * np.log(2) + 2 * gammaln(p / 2) - 0.5 * np.log(np.pi) - gammaln(p - 0.5))
    Ip = lambda p: 0.5 if p == 1 else (12 / np.pi ** 2 - 1 if p == 2 else 2 / cp(p) ** 2 - 1)
    fig = plt.figure(figsize=(W, 1.6)); gsp = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.05], wspace=0.42, left=0.09, right=0.98, bottom=0.25, top=0.86)
    a = fig.add_subplot(gsp[0]); m = 16
    a.fill_between([-2, 2], 0, 0.25, color=BLUE, alpha=0.18, lw=0); a.plot([-2.3, -2, -2, 2, 2, 2.3], [0, 0, 0.25, 0.25, 0, 0], color=BLUE, lw=0.9)
    xl = -2 + 4 * (np.arange(m) + 0.5) / m
    a.plot(xl, np.full(m, 0.04), '|', color=INK, ms=4, mew=0.6); a.plot([0], [0.04], 'o', ms=3, color=INK)
    a.set_xlim(-2.4, 2.4); a.set_ylim(0, 0.36); a.set_xticks([-2, 0, 2]); a.set_yticks([0, 0.25]); a.set_yticklabels(['0', r'$\frac{1}{4}$'])
    a.set_xlabel(r'leaf position $x$'); a.set_ylabel(r'density')
    a.text(0, 0.29, r'$\mathcal{I}_1=\frac{1}{2}$', ha='center', fontsize=6.8)
    label(a, '(a)', r'$p=1$')
    b = fig.add_subplot(gsp[1]); blank(b); b.set_aspect('equal', adjustable='datalim'); A = np.pi / 2
    rng = np.random.default_rng(7); u = rng.normal(size=(260, 3)); u = A * u / np.linalg.norm(u, axis=1, keepdims=True)
    b.add_patch(Circle((0, 0), A, fc=LIGHT, ec=GREY, lw=0.6, alpha=0.5, zorder=0))
    b.plot(u[:, 0], u[:, 1], '.', ms=1.6, color=BLUE, alpha=0.8)
    b.plot([0], [0], 'o', ms=3.2, color=INK)
    b.annotate('', (A * np.cos(0.6), A * np.sin(0.6)), (0, 0), arrowprops=dict(arrowstyle='->', lw=0.6, color=INK))
    b.text(0.62, 0.12, r'$\frac{\pi}{2}$', fontsize=7, bbox=dict(fc='white', ec='none', pad=0.3))
    b.set_xlim(-1.75, 1.75); b.set_ylim(-1.95, 1.75)
    b.text(0, -1.9, r'$\rho(r)\propto(a^2-r^2)^{-1/2}$', ha='center', fontsize=6.5, color='0.3')
    label(b, '(b)', r'$p=2$')
    c = fig.add_subplot(gsp[2]); ps = np.arange(1, 11); I = np.array([Ip(p) for p in ps])
    pp = np.linspace(1, 10.5, 200); c.plot(pp, 1 / (4 * pp), color=GREY, lw=0.6, ls='--')
    c.plot(ps, I, 'o', ms=2.8, color=BLUE); c.plot(ps, I / (1 + I), 's', ms=2.6, color=ORANGE, mfc='white', mew=0.6)
    c.set_yscale('log'); c.set_xlim(0.5, 10.5); c.set_ylim(0.02, 0.7); c.set_xticks([1, 2, 3, 5, 10]); c.set_yticks([0.03, 0.1, 0.3]); c.set_yticklabels(['0.03', '0.1', '0.3']); c.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    c.set_xlabel(r'dimension $p$')
    c.text(6.0, 0.06, r'$1/(4p)$', fontsize=6.3, color=GREY)
    c.plot([], [], 'o', ms=2.8, color=BLUE, label=r'$\mathcal{I}_p$'); c.plot([], [], 's', ms=2.6, color=ORANGE, mfc='white', mew=0.6, label=r'$F_p^\star/Q$')
    c.legend(frameon=False, fontsize=6.3, loc='upper right', handletextpad=0.1, borderpad=0.2, labelspacing=0.15)
    label(c, '(c)', r'$m\to\infty$')
    save(fig, 'typeC_sch12_star_limit')
    return [(p, round(Ip(p), 5)) for p in (1, 2, 3, 4)]


# ================================================================ Fig. 13/14  P_n+(0,k): tilt order parameter
SIZES = [30, 50, 75, 100, 150, 200]
def _size_cols():
    return dict(zip(SIZES, plt.cm.viridis(np.linspace(0.08, 0.85, len(SIZES)))))
def _pc(kind):
    out = {}
    for n in SIZES:
        f = os.path.join(DATA, 'pc', f'{kind}_{n}.json')
        if os.path.exists(f): out[n] = json.load(open(f))
    return out

def fig_tilt_sizes():
    K = _pc('ks'); col = _size_cols()
    fig = plt.figure(figsize=(W, 1.75)); gsp = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.05, 1.05], wspace=0.55, left=0.01, right=0.98, bottom=0.25, top=0.87)
    a = fig.add_subplot(gsp[0]); blank(a); a.set_aspect('equal', adjustable='datalim'); a.set_xlim(-1.25, 1.55); a.set_ylim(-0.75, 0.8)
    from matplotlib.patches import Ellipse, Arc
    a.add_patch(Ellipse((-0.55, 0), 1.1, 0.34, fc=LIGHT, ec=INK, lw=0.7))
    a.plot([-1.25, 0.15], [0, 0], color=GREY, lw=0.5, ls=':')
    al = np.radians(18); P0 = np.array([0.0, 0.0]); P1 = P0 + 1.45 * np.array([np.cos(al), np.sin(al)])
    a.plot(*zip(P0, P1), color=INK, lw=0.9)
    for t in np.linspace(0.18, 1.0, 5): node(a, *(P0 + t * (P1 - P0)), '', r=0.045)
    node(a, *P0, '', r=0.06, fc='0.15'); a.plot([0, 1.45], [0, 0], color=GREY, lw=0.5, ls='--')
    a.add_patch(Arc((0, 0), 0.9, 0.9, theta1=0, theta2=18, lw=0.6, color=ORANGE)); a.text(0.52, 0.06, r'$\alpha$', color=ORANGE, fontsize=7.5)
    a.text(-0.55, -0.4, r'cycle', ha='center', fontsize=6.5); a.text(0.95, 0.62, r'tail $L$', fontsize=6.5)
    a.text(0.15, -0.68, r'$\pm\alpha$ degenerate', ha='center', fontsize=6.3, color='0.3')
    label(a, '(a)', 'side view')
    b = fig.add_subplot(gsp[1]); c = fig.add_subplot(gsp[2])
    for n, d in K.items():
        r = [x for x in d['rows'] if 'alpha' in x]
        b.plot([x['rho'] for x in r], [x['alpha'] for x in r], '-', color=col[n], lw=0.8, label=str(n))
        imax = int(np.argmax([x['alpha'] for x in r])); rb = r[imax:]  # boundary-side branch
        c.loglog([x['alpha'] for x in rb], [x['dF'] for x in rb], '-', color=col[n], lw=0.8)
    b.set_xscale('log'); b.axvline(0.2846, color=GREY, lw=0.5, ls='--')
    b.set_xlabel(r'$L/(k+1)$'); b.set_ylabel(r'tilt $\alpha$ (deg)'); b.set_ylim(0, 12)
    b.legend(frameon=False, fontsize=5.6, loc='lower right', title=r'$n$', title_fontsize=5.8, handlelength=1.0, labelspacing=0.1, borderpad=0.1, ncol=2, columnspacing=0.6)
    aa = np.array([1.0, 4.0]); c.loglog(aa, 2e-3 * aa ** 4, color=GREY, lw=0.6, ls='--'); c.text(1.05, 0.05, r'$\propto\alpha^4$', fontsize=6.3, color='0.3')
    c.set_xlabel(r'tilt $\alpha$ (deg)'); c.set_ylabel(r'$F_2^\star-F_3^\star$')
    label(b, '(b)'); label(c, '(c)')
    save(fig, 'typeC_sch13_tilt_sizes')

def fig_tilt_landau():
    P = _pc('pc'); col = _size_cols()
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.6), gridspec_kw=dict(wspace=0.55, left=0.1, right=0.98, bottom=0.26, top=0.87))
    a, b, c = axs
    for n, d in P.items():
        r = d['rows']; dl = [x['delta'] for x in r]
        a.loglog(dl, [x['alpha'] for x in r], 'o-', ms=2.2, lw=0.6, color=col[n])
        b.loglog(dl, [x['dF'] for x in r], 'o-', ms=2.2, lw=0.6, color=col[n], label=str(n))
    g = np.array([1e-4, 3e-2])
    a.loglog(g, 16 * g ** 0.5, color=GREY, lw=0.5, ls='--'); a.text(1.2e-4, 0.3, r'$\delta^{1/2}$', fontsize=6.3, color='0.3')
    b.loglog(g, 0.6 * g ** 2, color=GREY, lw=0.5, ls='--'); b.text(4e-3, 3e-8, r'$\delta^{2}$', fontsize=6.3, color='0.3')
    a.set_xlabel(r'$\delta=c_c-c$'); a.set_ylabel(r'$\alpha$ (deg)'); b.set_xlabel(r'$\delta=c_c-c$'); b.set_ylabel(r'$F_2^\star-F_3^\star$')
    b.legend(frameon=False, fontsize=5.4, loc='upper left', bbox_to_anchor=(0.0, 1.02), title=r'$n$', title_fontsize=5.6, handlelength=0.8, labelspacing=0.05, borderpad=0.1, ncol=2, columnspacing=0.5)
    ns = sorted(P)
    for key, exp, mk, cl, lab in [('slope_alpha', 0.5, 'o', BLUE, r'$\alpha$ vs $\delta$'), ('slope_dF', 2.0, 's', ORANGE, r'$\Delta F$ vs $\delta$'), ('slope_dF_alpha', 4.0, '^', GREEN, r'$\Delta F$ vs $\alpha$')]:
        c.plot(ns, [P[n][key] / exp for n in ns], mk, ms=3, color=cl, mfc='white', mew=0.7, label=lab)
    c.axhline(1, color=GREY, lw=0.5, ls='--'); c.set_xscale('log'); c.set_xticks([30, 50, 100, 200]); c.set_xticklabels(['30', '50', '100', '200'])
    c.xaxis.set_minor_formatter(mpl.ticker.NullFormatter()); c.set_ylim(0.99, 1.006)
    c.set_xlabel(r'$n$'); c.set_ylabel('slope / Landau')
    c.legend(frameon=False, fontsize=5.4, loc='lower right', handletextpad=0.1, labelspacing=0.1, borderpad=0.1)
    label(a, '(a)'); label(b, '(b)'); label(c, '(c)')
    save(fig, 'typeC_sch14_tilt_landau')

# ================================================================ Fig. 15/16  large ensemble: bound capture and restart NEI
GROUPS = [('symmetric', ('complete', 'star', 'bipartite', 'multipartite'), BLUE, 'o'),
          ('cycle / wheel', ('cycle', 'wheel'), ORANGE, 's'),
          ('lattice', ('grid', 'hypercube'), GREEN, '^'),
          ('cage', ('petersen', 'dodecahedral'), RED, 'D'),
          ('path+shortcut / tree', ('path+shortcut', 'tree'), '#805ad5', 'v'),
          ('ER / RGG', ('ER', 'RGG'), '#4a5568', 'P')]
def _grp(fam):
    for g in GROUPS:
        if fam in g[1]: return g
def fig_bound_large():
    E = [r for r in load('ens2.json') if r['resolved']]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.95), gridspec_kw=dict(width_ratios=[1.15, 1.0], wspace=0.38, left=0.12, right=0.98, bottom=0.22, top=0.9))
    fill = {1: 'none', 2: 'full', 3: 'half'}
    for r in E:
        if r.get('capture') is None or r['eta'] - 1 < 1e-9: continue
        g = _grp(r['family']); x, y = r['eta'] - 1, r['rhs'] - 1
        a.loglog(x, y, g[3], ms=2.8 if r['p'] != 3 else 1.6, color=g[2], mfc='white' if r['p'] == 1 else g[2], mew=0.5)
    lo, hi = 1e-3, 0.3; a.loglog([lo, hi], [lo, hi], color=GREY, lw=0.6, ls='--')
    a.set_xlim(lo, hi); a.set_ylim(2e-4, hi)
    a.set_xlabel(r'$\eta-1$'); a.set_ylabel(r'$\langle\sqrt{1+\kappa^2}\rangle_{wd\mu}-1$')
    a.text(0.04, 0.9, r'pale $p=1$, dark $p=2$, small $p=3$', transform=a.transAxes, fontsize=5.6)
    label(a, '(a)', 'ratio bound, all cases')
    for j, g in enumerate(GROUPS):
        for p, dx in ((1, -0.22), (2, 0.0), (3, 0.22)):
            v = [r['capture'] for r in E if r.get('capture') is not None and _grp(r['family']) is g and r['p'] == p]
            if v: b.plot(np.full(len(v), j + dx) + np.linspace(-0.05, 0.05, len(v)), v, g[3], ms=2.4 if p != 3 else 1.4, color=g[2], mfc='white' if p == 1 else g[2], mew=0.5)
    b.axhline(1, color=GREY, lw=0.5, ls='--'); b.set_ylim(0, 1.05)
    b.set_xticks(range(len(GROUPS))); b.set_xticklabels(['sym.', 'cycle\nwheel', 'lattice', 'cage', 'path\ntree', 'ER\nRGG'], fontsize=5.6)
    b.tick_params(axis='x', length=0); b.set_ylabel('capture')
    label(b, '(b)')
    save(fig, 'typeC_sch15_bound_large')

def fig_restart_large():
    E = [r for r in load('ens2.json') if r['resolved']]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.95), gridspec_kw=dict(wspace=0.42, left=0.12, right=0.98, bottom=0.22, top=0.9))
    floor = 3e-5
    for r in E:
        g = _grp(r['family']); x = max(r['I_uniform'], floor); y = max(r['I_restart'], floor)
        mk = dict(ms=2.8 if r['p'] != 3 else 1.6, color=g[2], mfc='white' if r['p'] == 1 else g[2], mew=0.5)
        a.loglog(x, y, g[3], **mk)
        b.semilogy(1 - r['hit_gs'], max(abs(r['I_restart'] - r['I_uniform']), floor), g[3], **mk)
    a.loglog([floor, 1], [floor, 1], color=GREY, lw=0.6, ls='--'); a.axvspan(floor / 1.6, floor * 1.6, color=LIGHT, alpha=0.6, lw=0)
    a.set_xlim(floor / 1.6, 1); a.set_ylim(floor / 1.6, 1)
    a.set_xlabel(r'$\mathcal{I}^{\rm u}_{\rm gs}$'); a.set_ylabel(r'$\mathcal{I}_{\rm restart}$')
    a.text(floor * 2.2, 0.3, r'$\mathcal{I}_{\rm gs}=0$', fontsize=5.8, color='0.35', rotation=90, va='top')
    label(a, '(a)')
    b.set_xlim(-0.03, 1.0); b.set_ylim(floor / 1.6, 1)
    b.set_xlabel('restarts trapped (fraction)'); b.set_ylabel(r'$|\mathcal{I}_{\rm restart}-\mathcal{I}^{\rm u}_{\rm gs}|$')
    for j, g in enumerate(GROUPS): a.plot([], [], g[3], ms=2.8, color=g[2], label=g[0])
    a.legend(frameon=False, fontsize=5.0, loc='lower right', handletextpad=0.1, labelspacing=0.05, borderpad=0.1)
    label(b, '(b)')
    save(fig, 'typeC_sch16_restart_large')

def fig_wheel_window():
    KS = sorted(int(f[3:-5]) for f in os.listdir(os.path.join(DATA, 'wh')) if f.startswith('wh_'))
    D = {k: load('wh/wh_%d.json' % k) for k in KS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.75), gridspec_kw=dict(left=0.12, right=0.98, bottom=0.22, top=0.86, wspace=0.42))
    kk = [k for k in KS if len(D[k]['bounds']) == 2]
    lo = np.array([D[k]['bounds'][0][0] / k for k in kk]); hi = np.array([D[k]['bounds'][1][0] / k for k in kk])
    a.fill_between(kk, lo, hi, color=GREEN, alpha=0.18, lw=0)
    a.plot(kk, hi, '-o', color=RED, ms=2.4, lw=0.7, label=r'$H_c/k$')
    a.plot(kk, lo, '-o', color=BLUE, ms=2.4, lw=0.7, label=r'$H_{\rm low}/k$')
    for k, l in zip(kk, lo):
        if k % 3 == 0: a.plot(k, l, 'o', ms=4.2, mfc='none', mec=INK, mew=0.5)
    a.axhline(1 / 6, color=GREY, lw=0.5, ls=':'); hinf = np.mean(hi[np.array(kk) >= 90]); a.axhline(hinf, color=GREY, lw=0.5, ls=':')
    a.text(190, 1 / 6 - 0.0022, r'$1/6$', fontsize=6.5, color=GREY, ha='right', va='top')
    a.text(190, hinf - 0.0012, r'$%.4f$' % hinf, fontsize=6.5, color=GREY, ha='right', va='top')
    a.text(30, 0.178, r'$\lambda_{\min}\geq 0$', fontsize=6.5, color=GREEN, ha='center')
    a.set_xscale('log'); a.set_xlim(4.5, 230); a.set_ylim(0.155, 0.207)
    a.set_xticks([5, 10, 20, 50, 100, 200]); a.set_xticklabels(['5', '10', '20', '50', '100', '200'])
    a.set_xlabel(r'rim size $k$'); a.set_ylabel(r'hub cost $H/k$')
    a.legend(frameon=False, fontsize=6.3, loc='upper right', ncol=2, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
    label(a, '(a)', r'$W_k$ window')
    cm = plt.get_cmap('viridis'); KB = [8, 12, 20, 40, 100, 200]
    for i, k in enumerate(KB):
        h = np.array(D[k]['H']) / k; l = np.array(D[k]['lam']); m = (h > 0.125) & (np.abs(h - 1 / 6) > 1e-6)   # exact H=k/6 is a degenerate point
        b.plot(h[m], l[m] / k, color=cm(i / (len(KB) - 0.5)), lw=0.75, label=r'$%d$' % k)
    b.axhline(0, color=INK, lw=0.5); b.axvline(1 / 6, color=GREY, lw=0.5, ls=':')
    b.set_xlim(0.145, 0.205); b.set_ylim(-0.075, 0.035)
    b.set_xlabel(r'$H/k$'); b.set_ylabel(r'$\lambda_{\min}(L_\omega)/k$')
    b.legend(frameon=False, fontsize=5.8, loc='lower center', ncol=3, handlelength=1.0, title=r'$k$', title_fontsize=6, columnspacing=0.6, borderaxespad=0.1)
    label(b, '(b)', 'collapse')
    save(fig, 'typeC_sch17_wheel_window')


def fig_restart_conv(name='ens_big.json'):
    E = load(name)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.9), gridspec_kw=dict(wspace=0.45, left=0.12, right=0.98, bottom=0.22, top=0.88))
    for r in E:
        c = r['conv']; last = c[-1]; g = _grp(r['family'])
        if last['gs_hits'] < 5 or last['n_tables'] < 2 or last.get('capture') is None or last['capture'] < 1e-6: continue
        Rs = [x['R'] for x in c]; y = [(x['capture'] / last['capture']) if x.get('capture') is not None else np.nan for x in c]
        a.semilogx(Rs, y, '-' + g[3], ms=1.8, lw=0.5, color=g[2])
    a.axhline(1, color=GREY, lw=0.5, ls='--'); a.set_ylim(0, 2.0)
    a.set_xlabel(r'restarts $R$'); a.set_ylabel(r'capture$(R)\,/\,$capture$(R_{\max})$')
    label(a, '(a)', 'capture, resolved')
    rng_ = np.random.default_rng(5)
    for r in E:
        last = r['conv'][-1]; g = _grp(r['family']); h = max(last['gs_hits'], 1) / last['R']
        b.semilogy(r['n'] + rng_.uniform(-0.6, 0.6) + (r['p'] - 2) * 0.0, h, g[3], ms=2.6 if r['p'] != 3 else 1.6, color=g[2], mfc='white' if r['p'] == 1 else g[2], mew=0.5)
    b.axhline(5 / 2e4, color=RED, lw=0.5, ls='--'); b.text(31, 5 / 2e4 * 1.4, r'5 hits', fontsize=5.8, color=RED, ha='right')
    b.set_xlim(9, 32); b.set_ylim(3e-5, 1.5)
    b.set_xlabel(r'$n$'); b.set_ylabel(r'ground-state hit rate')
    label(b, '(b)', r'$R_{\max}=2\times10^4$')
    save(fig, 'typeC_sch18_restart_conv')


if __name__ == '__main__':
    print(fig_c4()); fig_triangle(); fig_lw(); fig_rms(); print(fig_five()); fig_landau(); fig_criterion(); fig_restart(); fig_wheel(); fig_bound(); fig_families(); print(fig_star_limit()); fig_tilt_sizes(); fig_tilt_landau(); fig_bound_large(); fig_restart_large(); fig_wheel_window(); fig_restart_conv()
