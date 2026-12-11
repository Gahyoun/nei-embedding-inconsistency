import numpy as np, json, time, sys
from multiprocessing import Pool
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'lw.py')).read().split('cases=[')[0])
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'ens2.py')).read().split("def work")[0].split("exec(src)")[1])
def work(c):
    fam,nm,G=c; global rng; rng=np.random.default_rng(abs(hash(nm))%2**32)
    G=nx.convert_node_labels_to_integers(G); nx.set_edge_attributes(G,1.0,'weight'); D=Dmat(G); n=len(D); t0=time.time()
    R=300 if n<=12 else 150; out=[]
    for p in (1,2,3):
        if p==1 and n<=8: F,tabs=gs_1d(D); src='exact'; hits=None
        else: F,tabs,hits=opt(D,p,R); src='num'
        T=[d for d,X in tabs]
        I=nei(T) if len(T)>1 else 0.0
        lams=[Lw(X,D) for d,X in tabs]; lm=[float(l[0]) for l in lams if l is not None]
        Fp1,_,_=opt(D,p+1,max(40,R//4))
        out.append(dict(family=fam,graph=nm,n=n,p=p,src=src,gs_hits=hits,F_p=float(F),F_p1=float(Fp1),gain=float(F-Fp1),n_tables=len(T),I_gs=float(I),
                        lam_min=min(lm) if lm else None,collision=len(lm)<len(lams)))
    print(nm,round(time.time()-t0,1),[(r['p'],r['n_tables'],round(r['I_gs'],4),r['lam_min'] and round(r['lam_min'],4)) for r in out],flush=True)
    return out
if __name__=='__main__':
    C=cases(); C.sort(key=lambda c:-c[2].number_of_nodes())
    with Pool(3) as P: res=[r for rows in P.imap_unordered(work,C) for r in rows]
    json.dump(res,open('lw2.json','w'),indent=1); print('DONE',len(res))
