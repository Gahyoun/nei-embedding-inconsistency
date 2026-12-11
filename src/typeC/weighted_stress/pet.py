import numpy as np, networkx as nx, itertools
from gs1d import dist
G=nx.petersen_graph(); D=dist(G); n=10
for g in [1.0,2.0,0.5]:
    W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0); A=W*D; L=np.diag(W.sum(1))-W; Lp=np.linalg.pinv(L)
    best=[]
    perms=itertools.permutations(range(n)); vals=[]
    while True:
        P=np.array(list(itertools.islice(perms,300000)))
        if len(P)==0: break
        R=np.empty_like(P); R[np.arange(len(P))[:,None],P]=np.arange(n)
        t=(A[None]*np.sign(R[:,:,None]-R[:,None,:])).sum(2); v=np.einsum('bi,ij,bj->b',t,Lp,t)
        vals.append(np.sort(v)[-20000:])
    v=np.sort(np.concatenate(vals))[::-1]
    lev=np.unique(np.round(v[:20000],8))[::-1][:4]
    print(g,"top levels",lev,"counts",[int((np.abs(v-l)<1e-7).sum()) for l in lev])
