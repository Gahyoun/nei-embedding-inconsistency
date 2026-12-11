"""wheel_planar_limit.py -- large-k planar wheel, rim fixed as circle of radius r=2/pi^2 (units of k).
f(a;h) = int_0^1 (|a e - r u(t)| - h)^2 dt. Find h* where min_{a>0} f = f(0) (hub jumps outside), and spinodal h=2r.
Also the 3D/planar normalized cost 24 (h - 2/pi^2)^2 at h=0.30."""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
r = 2/np.pi**2; t = (np.arange(20000)+0.5)/20000; u = np.stack([np.cos(2*np.pi*t), np.sin(2*np.pi*t)], 1)
def f(a, h): return np.mean((np.sqrt((a - r*u[:, 0])**2 + (r*u[:, 1])**2) - h)**2)
def best_off(h):
    o = minimize_scalar(lambda a: f(a, h), bounds=(r*1.0001, 3), method='bounded', options=dict(xatol=1e-12)); return o.fun, o.x
g = lambda h: best_off(h)[0] - f(0, h)
for h in (0.30, 0.33, 0.339, 0.34, 0.36, 0.40): print(h, round(g(h), 8), round(best_off(h)[1], 5))
hs = brentq(g, 0.31, 0.40, xtol=1e-12); print('h* =', hs, 'a* =', best_off(hs)[1], ' spinodal 4/pi^2 =', 4/np.pi**2)
print('24(h-2/pi^2)^2 at h=0.3:', 24*(0.3 - r)**2)
