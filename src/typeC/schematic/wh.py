import numpy as np, json, sys
from scipy.optimize import brentq
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'pc.py')).read().split("def rho_c")[0])
def wheel(k,H):
    n=k+1; D=np.zeros((n,n))
    for i in range(k):
        for j in range(k):
            s=abs(i-j); D[i,j]=min(s,k-s,2*H) if i!=j else 0
        D[i,k]=D[k,i]=H
    return D
def lam(k,H,R=8):
    D=wheel(k,H); X,F=gs2(D,R=R); return soft(X,D)[0],F
k=int(sys.argv[1]); Hs=np.round(np.arange(0.40,2.401,0.02),4) if k<=6 else np.round(np.linspace(0.13*k,0.23*k,61),5); L=[]
for H in Hs: L.append(lam(k,H)[0])
L=np.array(L); bnds=[]
for i in range(len(Hs)-1):
    if np.sign(L[i])!=np.sign(L[i+1]) and abs(L[i])>1e-9 and abs(L[i+1])>1e-9:
        try: bnds.append((float(brentq(lambda h:lam(k,h,R=6)[0],Hs[i],Hs[i+1],xtol=1e-10)),int(np.sign(L[i+1]))))
        except Exception as e: bnds.append((float((Hs[i]+Hs[i+1])/2),int(np.sign(L[i+1]))))
json.dump(dict(k=k,H=Hs.tolist(),lam=L.tolist(),bounds=bnds),open(f'wh_{k}.json','w'))
print(k,bnds,flush=True)
