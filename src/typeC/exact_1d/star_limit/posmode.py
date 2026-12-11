# which transverse mode of the 2D optimum is non-negative? (m=25, best of restarts)
import numpy as np
exec(open('rings2d.py').read().split('out=[]')[0])
m=25; D=target(m); res=[smacof(D,2) for _ in range(12)]; F,X=min(res,key=lambda t:t[0]); X=X-X[0]; n=m+1
d=dist(X)
with np.errstate(divide='ignore',invalid='ignore'): W=np.where(d>0,1-D/d,0)
L=-W; np.fill_diagonal(L,0); np.fill_diagonal(L,-L.sum(1))
Qb,_=np.linalg.qr(np.c_[np.ones(n),X]); P=np.eye(n)-Qb@Qb.T
ev,V=np.linalg.eigh(P@L@P); idx=np.argsort(ev)
nz=[i for i in idx if abs(ev[i])>1e-9]
print('F',F,'transverse eigs (lowest 3, highest 3):',np.round(ev[nz][:3],3),np.round(ev[nz][-3:],3))
v=V[:,nz[-1]]; print('top mode: center weight %.3f, leaf radii-corr %.3f'%(v[0]**2, np.corrcoef(np.abs(v[1:]),np.linalg.norm(X[1:],axis=1))[0,1]))
print('center-only vector check: e_c projected curvature', float((P[:,0]@L@P[:,0])/(P[:,0]@P[:,0])))
