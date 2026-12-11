import glob, re, json, numpy as np
old={r['m']:r for r in json.load(open('rings2d.json'))}
res={}
for f in glob.glob('big2d_m*.log'):
    m=int(re.search(r'm(\d+)',f).group(1))
    for line in open(f):
        t=line.split()
        if len(t)==2 and t[0].isdigit(): res.setdefault(m,[]).append(float(t[1]))
out=[]
for m in sorted(res):
    F=np.array(res[m]); Fb=F.min(); hits=int((F<=Fb*(1+1e-9)).sum())
    # best saved config among seeds
    best=None
    for g in glob.glob(f'big2d_m{m}_s*.npy'):
        j=json.load(open(g.replace('.npy','.json'))); fb=min(j['F'])
        if best is None or fb<best[0]: best=(fb,np.load(g))
    rec=dict(m=m,restarts=len(F),F_best=float(Fb),hits=hits,old_F=old[m]['F'],old_minus_new_rel=float((old[m]['F']-Fb)/Fb),
             second_rel=float(np.sort(np.unique(np.round(F/Fb,12)))[1]-1) if len(np.unique(np.round(F/Fb,12)))>1 else None)
    if best is not None:
        X=best[1]; r=np.sort(np.linalg.norm(X[1:],axis=1)); a=np.pi/2
        cdf=1-np.sqrt(np.clip(1-(np.minimum(r,a)/a)**2,0,1)); emp=np.arange(1,m+1)/m
        rec['KS']=float(np.max(np.maximum(np.abs(emp-cdf),np.abs(emp-1/m-cdf)))); rec['saved_F']=float(best[0])
        D=2*np.ones((m+1,m+1)); D[0,:]=D[:,0]=1; np.fill_diagonal(D,0)
        d=np.sqrt(((X[:,None]-X[None])**2).sum(-1))
        with np.errstate(divide='ignore',invalid='ignore'): W=np.where(d>0,1-D/d,0)
        L=-W; np.fill_diagonal(L,0); np.fill_diagonal(L,-L.sum(1)); n=m+1
        Q,_=np.linalg.qr(np.c_[np.ones(n),X]); P=np.eye(n)-Q@Q.T; ev=np.linalg.eigvalsh(P@L@P)
        rec['neg']=int((ev<-1e-8).sum())
    out.append(rec); print(json.dumps(rec))
json.dump(out,open('big2d_summary.json','w'),indent=1)
