import numpy as np, json, sys
sys.argv=['x']; exec(open('landau.py').read().split("dl=[3e-2")[0])
from scipy.optimize import minimize
def soft(X,D):
    n=len(D); P=np.column_stack([np.ones(n),X-X.mean(0)]); Qf,_=np.linalg.qr(P,mode='complete'); Wc=Qf[:,P.shape[1]:]
    w,V=np.linalg.eigh(Lw(X,D)[1]@np.diag(Lw(X,D)[0])@Lw(X,D)[1].T if False else None) if False else (None,None)
    e,U=np.linalg.eigh(Lw(X,D)[1]@np.diag(Lw(X,D)[0])@Lw(X,D)[1].T)
    L=U@np.diag(e)@U.T; Lr=Wc.T@L@Wc; w,V=np.linalg.eigh(Lr); return w,Wc@V
def quartic(D,X2,F2,v):
    n=len(D); v=v/np.linalg.norm(v)
    Qf,_=np.linalg.qr(np.column_stack([np.ones(n)/np.sqrt(n),v]),mode='complete'); Wb=Qf[:,2:]
    def Feff(s,x0):
        def f(y):
            X=y[:2*n].reshape(n,2); z=s*v+Wb@y[2*n:]; F,g=F_g(np.column_stack([X,z]).ravel(),D,3); g=g.reshape(n,3)
            return F,np.concatenate([g[:,:2].ravel(),Wb.T@g[:,2]])
        o=minimize(f,x0,jac=True,method='L-BFGS-B',options={'gtol':1e-15,'ftol':1e-22,'maxiter':50000}); return o.fun,o.x
    x0=np.concatenate([X2.ravel(),np.zeros(n-2)]); ss=np.array([0.02,0.03,0.04,0.06,0.08]); fe=[]
    for s in ss: Fv,x0=Feff(s,x0); fe.append(Fv-F2)
    c=np.linalg.lstsq(np.vstack([ss**2,ss**4,ss**6]).T,np.array(fe),rcond=None)[0]; return [float(x) for x in c]
out={}
# 5-vertex
c0=1.873842993048079; D=five(c0); X2,F2=gs(D,2,R=60); w,V=soft(X2,D); print('5v soft eigs',w[:3])
out['5v']=dict(eigs=w[:3].tolist(),quartic=quartic(D,X2,F2,V[:,0]))
# hub height vs delta: height of hub above best-fit plane of rim
hh=[]
for dl in [1e-3,3e-4,1e-4]:
    D=five(c0-dl); X2,_=gs(D,2,R=30); w,V=soft(X2,D); X3,F3=gs(D,3,R=10,seeds=[np.column_stack([X2,a*V[:,0]]) for a in (0.01,0.03)])
    R_=X3[1:]-X3[1:].mean(0); nrm=np.linalg.svd(R_)[2][-1]; h=abs((X3[0]-X3[1:].mean(0))@nrm); hh.append((dl,h,h/np.sqrt(dl)))
out['5v']['hub']=hh; print('5v',out['5v'])
# W6 rim m=2 at H=1
D=wheel(6,1.0); X2,F2=gs(D,2,R=60); w,V=soft(X2,D); print('W6 rim soft eigs',w[:4])
q=[quartic(D,X2,F2,np.cos(t)*V[:,0]+np.sin(t)*V[:,1]) for t in (0,np.pi/4,np.pi/2)]
out['W6rim']=dict(eigs=w[:4].tolist(),quartic_dirs=q); print('W6rim',out['W6rim'])
json.dump(out,open('direct.json','w'),indent=1)
