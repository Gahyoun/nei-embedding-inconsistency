"""mu2_exact.py -- planar W_k state (regular k-gon radius rho_2(H), hub at centre). Out-of-plane rim Fourier mode m:
mu_m = sum_{j=1}^{k-1} w_j (1 - cos 2 pi m j/k) + w_h,  w_j = 1 - d_j/(2 rho s_j), w_h = 1 - H/rho, d_j = min(j, k-j, 2H).
Claim checked here: for 3 | k, mu_2(H = k/6) = 0 exactly (50-digit arithmetic)."""
from mpmath import mp, mpf, sin, cos, pi
mp.dps = 50
def mu(k, H, m):
    s = [sin(pi*j/k) for j in range(1, k)]; d = [min(j, k-j, 2*H) for j in range(1, k)]
    rho = (k*sum(2*sj*dj for sj, dj in zip(s, d))/2 + k*H) / (k*sum(4*sj*sj for sj in s)/2 + k)
    return sum((1 - dj/(2*rho*sj))*(1 - cos(2*pi*m*j/k)) for j, sj, dj in zip(range(1, k), s, d)) + 1 - H/rho
for k in (6, 9, 12, 15, 30, 60, 99, 300, 900):
    print(k, mp.nstr(mu(k, mpf(k)/6, 2), 5), mp.nstr(mu(k, mpf(k)/6, 1), 5), mp.nstr(mu(k, mpf(k)/6, 3), 5))
for k in (7, 8, 10, 64):
    print('non-multiple', k, mp.nstr(mu(k, mpf(k)/6, 2), 8))
# --- closed form mu_m = (1/(2 rho)) sum_j (d_j/s_j)(cos th_j - cos m th_j) and mu_2 = -(1/rho) sum_j d_j sin(3 pi j/k)
def mu_closed(k, H, m):
    s = [sin(pi*j/k) for j in range(1, k)]; d = [min(j, k-j, 2*H) for j in range(1, k)]
    rho = (k*sum(2*sj*dj for sj, dj in zip(s, d))/2 + k*H) / (k*sum(4*sj*sj for sj in s)/2 + k)
    return sum(dj/sj*(cos(2*pi*m*j/k) - cos(2*pi*j/k)) for j, sj, dj in zip(range(1, k), s, d))/(2*rho), \
           -sum(dj*sin(3*pi*j/k) for j, dj in zip(range(1, k), d))/rho
for k, H in ((7, mpf('1.1')), (8, mpf('1.4')), (20, mpf('3.1')), (64, mpf('11'))):
    a = mu(k, H, 2); b, c = mu_closed(k, H, 2); print('closed-form check', k, mp.nstr(a - b, 3), mp.nstr(a - c, 3), mp.nstr(mu(k, H, 5) - mu_closed(k, H, 5)[0], 3))
# continuum: Phi(h) = int_0^1 min(x,1-x,2h) sin(3 pi x) dx ; sign scan and root
from mpmath import quad, findroot
Phi = lambda h: quad(lambda x: min(x, 1-x, 2*h)*sin(3*pi*x), [0, min(2*h, mpf(1)/2), mpf(1)/2, max(1-2*h, mpf(1)/2), 1])
print('Phi scan', [(float(h), float(Phi(mpf(h)))) for h in ('0.02', '0.08', '0.12', '0.16', '0.1666', '0.17', '0.187', '0.25')])
print('root', findroot(Phi, mpf('0.16')))
