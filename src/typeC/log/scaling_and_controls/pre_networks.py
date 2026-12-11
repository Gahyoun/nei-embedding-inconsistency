from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations,permutations,product
import json
import numpy as np
from scipy.sparse.csgraph import shortest_path
from pre_compute import optimize, transverse

def fixed_degree(degrees):
    n=len(degrees)
    pairs=list(combinations(range(n),2))
    bit_map={e:1<<i for i,e in enumerate(pairs)}
    def search(rem, loss):
        vmax=max(rem)
        if vmax==0:
            yield loss
            return
        v=rem.index(vmax)
        candidates=[i for i,s in enumerate(rem) if i!=v and s>0]
        for nb in combinations(candidates,vmax):
            a=list(rem)
            a[v]=0
            edges=loss
            for j in nb:
                a[j]-=1
                edges|=bit_map[tuple(sorted((v,j)))]
            if all(x <= sum(y>0 for y in a)-1 for x in a if x):
                yield from search(a,edges)
    return search(list(degrees),0),pairs

def graph_data(mask,pairs,n):
    adj=[0]*n
    ed=[]
    for i,(u,v) in enumerate(pairs):
        if mask>>i&1:
            adj[u]|=1<<v
            adj[v]|=1<<u
            ed.append((u,v))
    seen=[1]
    for u in seen:
        for v in range(n):
            if adj[u]>>v&1 and v not in seen:
                seen.append(v)
    if len(seen)<n:
        return None
    tri=[sum((adj[u]&adj[v]).bit_count() for v in range(n) if adj[u]>>v&1)//2 for u in range(n)]
    return ed,tri

def exact_null():
    degree=(4,4,3,3,3,3,2,2)
    m=len(degree)
    w=[v*(v-1)//2 for v in degree]
    graphs,pairs=fixed_degree(degree)
    graph_groups=defaultdict(list)
    same=[0,1,0,0,1,1,0,1]
    count=0
    for g in graphs:
        result=graph_data(g,pairs,m)
        if result is None:
            continue
        count+=1
        ed,t=result
        C=sum(Fraction(a,b) for a,b in zip(t,w))/m
        graph_groups[(sum(t)//3,C)].append((g,ed,sum(same[u]==same[v] for u,v in ed)))
    T,C=max((k for k,v in graph_groups.items() if len(v)>=70 and k[0]>=3),key=lambda k:(max(x[2] for x in graph_groups[k]),len(graph_groups[k])))
    focus=graph_groups[(T,C)]
    index={e:i for i,e in enumerate(pairs)}
    groups=[[i for i,v in enumerate(degree) if v==d] for d in sorted(set(degree))]
    perms=[]
    for perm in product(*[list(permutations(g)) for g in groups]):
        node=dict((u,v) for g,p in zip(groups,perm) for u,v in zip(g,p))
        perms.append([1<<index[tuple(sorted((node[u],node[v])))] for u,v in pairs])
    def canonical(mask):
        have=[j for j in range(len(pairs)) if mask>>j&1]
        return min(sum(pp[j] for j in have) for pp in perms)
    class_members=defaultdict(list)
    for mask,ed,within in focus:
        class_members[canonical(mask)].append((mask,ed,within))
    results=[]
    for mask,ms in sorted(class_members.items()):
        edges,_=graph_data(mask,pairs,m)
        numerical=best_dimensions(edges,m,mask)
        results.append({'mask':mask,'edges':edges,'n_labeled':len(ms),'intra_distribution':dict(Counter(item[2] for item in ms)),'dims':numerical})
    print(json.dumps({'d':degree,'T':T,'transitivity':str(Fraction(3*T,sum(w))),'C':str(C),
                      'n_degree_only':count,'n_degree_triangle':sum(len(v) for (t,c),v in graph_groups.items() if t==T),
                      'n_degree_both':len(focus),'classes':results},indent=2))

def best_dimensions(edges,n,seed):
    A=np.zeros((n,n))
    for i,j in edges:
        A[i,j]=A[j,i]=1
    D=shortest_path(A,directed=False,unweighted=True)
    rng=np.random.default_rng(seed)
    dims=[]
    x=None
    for p in range(2,6):
        trials=[optimize(D,rng.normal(size=(n,p))) for i in range(24)]
        if x is not None:
            lam,v,_,s=transverse(x,D)
            if lam<-1e-8:
                trials.append(optimize(D,np.c_[x,.4*v]))
        F,x=optimize(D,min(trials,key=lambda r:r[0])[1],True)
        lam,_,_,s=transverse(x,D)
        dims.append({'F':F,'lambda':float(lam) if np.isfinite(lam) else None,'rank_numeric':int(np.sum(s>1e-6)),
                     'x':x.tolist()})
    return dims

def annealed():
    n=6
    pairs=list(combinations(range(n),2))
    within=[e for e in pairs if e[0]//3==e[1]//3]
    hist=defaultdict(lambda:[0,0,0])
    for mask in range(1<<len(pairs)):
        g=graph_data(mask,pairs,n)
        if g is None:
            continue
        ed,_=g
        A=np.full((n,n),99)
        for u,v in ed:
            A[u,v]=A[v,u]=1
        np.fill_diagonal(A,0)
        for i in range(n):
            A=np.minimum(A,A[:,[i]]+A[[i],:])
        a=sum(e in within for e in ed)
        count,s1,s2=hist[(a,len(ed)-a)]
        hist[(a,len(ed)-a)] = [count+1,s1+int(A[0,1]),s2+int(A[0,3])]
    result=[]
    for em in [5,9,13]:
        good=[r for (i,j),r in hist.items() if i+j==em]
        W=sum(r[0] for r in good)
        a=Fraction(sum(r[1] for r in good),W)
        b=Fraction(sum(r[2] for r in good),W)
        assert a==b
        result.append(dict(model='ER',m=em,radius=float(a),fraction=str(a),connected_count=W))
    for u,v in [(83,15),(63,48),(20,85)]:
        prob,sw,sb=0,0,0
        for (i,j),(tot,iw,ib) in hist.items():
            mass=u**i*(100-u)**(6-i)*v**j*(100-v)**(9-j)
            prob+=tot*mass
            sw+=iw*mass
            sb+=ib*mass
        a,b=Fraction(sw,prob),Fraction(sb,prob)
        gap=(2/3)**.5*float(a)-float(b)
        rank=4 if gap>0 else 5
        result.append(dict(model='SBM',p_in=u/100,p_out=v/100,a=float(a),b=float(b),r=rank,
                           F=9/2*max(gap,0)**2,connected_probability=prob/100**15))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    import sys
    if sys.argv[1]=='null':
        exact_null()
    else:
        annealed()
