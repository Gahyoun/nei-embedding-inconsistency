# typec-star-limit: K_{1,m}, m -> infinity, all dimensions p

Leading order: F = (m^2/2) J(mu) + O(m), J(mu) = E(|X-Y|-2)^2 over the leaf distribution mu.
After the scale, J* = 4 I/(1+I) with I = Var|X-Y| / (E|X-Y|)^2, so
lim F*_p/Q = I_p/(1+I_p) and the uniform ground-state NEI -> I_p.

| p | optimal leaf distribution (target 2) | I_p | lim F/Q |
|---|---|---|---|
| 1 | uniform on [-2,2] | 1/2 | 1/3 |
| 2 | projection of uniform sphere of radius pi/2 onto the plane, density 1/(2 pi a sqrt(a^2-r^2)) | 12/pi^2-1 | 1-pi^2/12 |
| >=3 | uniform on sphere of radius c_p = 2^(p-1) Gamma(p/2)^2 / (sqrt(pi) Gamma(p-1/2)) | 2/c_p^2-1 (p=3: 1/8) | I/(1+I) |

Files
- radial2d.py      : p=2 direct minimisation over rotation-invariant measures (880 rings, Frank-Wolfe)
- sphere_pot.py    : p>=3 potential check Phi(x) >= Phi on the sphere
- smacof_star.py   : finite-m SMACOF (p=2,3,4; m=25..400), output smacof_star.json
- fig_starinf.py   : figure (a) I_p vs p, (b) F/Q vs 1/m
Needs numpy, scipy, matplotlib.
- hyp_check.py     : p>=3 analytic proof steps (2F1 form of E|x-Y|, tangent at x=1, concavity factor) checked numerically
- om_check.py      : O(m) term, fits of (F - m^2 J*/2)/m = b + c m^-k against beta_p - 2
- rings2d.py       : finite-m 2D optimum, ring occupation vs projected-sphere CDF, L_omega transverse spectrum (rings2d.json)
- posmode.py       : the single non-negative transverse mode at m=25 (center lift)
- big2d.py, big2d_sum.py : large-m 2D restarts (m=100/200/400), summary big2d_summary.json, best configs big2d_m*_s*.npy
- center_check.py  : beta_p - I/(1+I) = (3/2)E|X-Y| - 2E|X|, and V(c) >= V(0) for the centre position (Monte Carlo)
- rs2d.py, rs_sum.py : L-BFGS (analytic gradient) random restarts, m=100 (300) and m=200 (200)
- hop2d.py, hop2d_chain.py : basin hopping chains (move leaves / rotate a ring / jitter, then L-BFGS); m=200 three chains agree, m=400 not
- cfg_stats.py     : ring occupation vs projected-sphere CDF and transverse spectrum of a saved configuration
- lb_check.py      : Fourier lower-bound ingredients (Gaussian diagonal identity, growth of int |mu_p^|^2 e^{-|xi|^2/R^2})
