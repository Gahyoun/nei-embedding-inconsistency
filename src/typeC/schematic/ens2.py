import numpy as np, networkx as nx, json, sys, time
from multiprocessing import Pool
src=open(__file__.replace('ens2.py','ens.py')).read().split('cases=')[0]
exec(src)
def path_sc(n,k):
    G=nx.path_graph(n); G.add_edge(0,k); return G
def conn(gen):
    for s in range(100):
        G=gen(s)
        if nx.is_connected(G): return G
def cases():
    C=[]
    for n in range(4,11): C.append(('complete',f'K{n}',nx.complete_graph(n)))
    for m in range(4,13): C.append(('star',f'K1,{m}',nx.star_graph(m)))
    for n in (5,6,7,8,9,10,12,14,16,20): C.append(('cycle',f'C{n}',nx.cycle_graph(n)))
    for a,b in ((2,3),(3,3),(3,4),(4,4),(4,5),(5,5),(3,6)): C.append(('bipartite',f'K{a},{b}',nx.complete_bipartite_graph(a,b)))
    for t in ((2,2,2),(2,2,2,2),(3,3,3)): C.append(('multipartite','K'+','.join(map(str,t)),nx.complete_multipartite_graph(*t)))
    for k in range(4,11): C.append(('wheel',f'W{k}',nx.wheel_graph(k+1)))
    for d in (3,4): C.append(('hypercube',f'Q{d}',nx.hypercube_graph(d)))
    for a,b in ((2,3),(3,3),(3,4),(4,4),(4,5),(5,5)): C.append(('grid',f'{a}x{b}',nx.grid_2d_graph(a,b)))
    for n,k in ((7,2),(7,4),(10,3),(10,5),(12,5),(15,6),(20,8)): C.append(('path+shortcut',f'P{n}+(0,{k})',path_sc(n,k)))
    C.append(('petersen','Petersen',nx.petersen_graph())); C.append(('dodecahedral','Dodeca',nx.dodecahedral_graph()))
    for n in (10,15,20):
        for s in (1,2):
            r=np.random.default_rng(100*n+s); C.append(('tree',f'T{n}s{s}',nx.from_prufer_sequence(list(r.integers(0,n,n-2)))))
    for n in (12,16,20):
        for s in (1,2): C.append(('ER',f'ER{n}s{s}',conn(lambda t: nx.gnp_random_graph(n,0.3,seed=1000*n+10*s+t))))
    for n in (12,16,20):
        for s in (1,2): C.append(('RGG',f'RGG{n}s{s}',conn(lambda t: nx.random_geometric_graph(n,0.45,seed=1000*n+10*s+t))))
    return C
def work(c):
    fam,nm,G=c; global rng
    rng=np.random.default_rng(abs(hash(nm))%2**32)
    G=nx.convert_node_labels_to_integers(G); nx.set_edge_attributes(G,1.0,'weight'); D=Dmat(G); n=len(D)
    R=1000 if n<=12 else 500; t0=time.time()
    Fi=np.nanmin([run(D,n-1)[0] for _ in range(20)]); rows=[]
    for p in (1,2,3):
        res=[run(D,p) for _ in range(R)]; res=[r for r in res if np.isfinite(r[0]) and np.all(np.isfinite(r[1]))]; nval=len(res); Fs=np.array([r[0] for r in res]); Fmin=Fs.min(); R_=R; R=nval
        gsi=[i for i in range(R) if Fs[i]<=Fmin*(1+1e-7)+1e-10]
        tabs={}
        for i in gsi: tabs.setdefault(tuple(np.round(res[i][1],5).ravel()),[]).append(i)
        T=[res[v[0]][1] for v in tabs.values()]; cnt=[len(v) for v in tabs.values()]
        row=dict(family=fam,graph=nm,n=n,m=G.number_of_edges(),p=p,R=R,F_p=float(Fmin),F_inf=float(Fi),hit_gs=len(gsi)/R,
                 n_tables=len(T),I_uniform=nei(T) if len(T)>1 else 0.0,I_basin=nei(T,cnt) if len(T)>1 else 0.0,
                 I_restart=nei([r[1] for r in res]),basin_cv=float(np.std(cnt)/np.mean(cnt)) if len(cnt)>1 else 0.0,
                 n_distinct_F=int(len(np.unique(np.round(Fs/max(Fmin,1e-9),6)))))
        if len(T)>1:
            Q,Fbar,rhs,sc=ratio(D,T); eta=np.sqrt((Q-Fi)/(Q-Fbar))
            row.update(eta=float(eta),rhs=float(rhs),capture=float((rhs-1)/(eta-1)) if eta>1+1e-12 else None,scale_resid=sc)
        row['R_valid']=nval; R=R_; rows.append(row)
    print(nm,n,round(time.time()-t0,1),[ (r['p'],r['n_tables'],round(r['I_uniform'],4),round(r['I_restart'],4),r.get('capture')) for r in rows],flush=True)
    return rows
if __name__=='__main__':
    C=cases(); print(len(C),'graphs',flush=True)
    C.sort(key=lambda c:-c[2].number_of_nodes())
    with Pool(2) as P: out=[r for rows in P.imap_unordered(work,C) for r in rows]
    json.dump(out,open('ens2.json','w'),indent=1); print('DONE',len(out))
