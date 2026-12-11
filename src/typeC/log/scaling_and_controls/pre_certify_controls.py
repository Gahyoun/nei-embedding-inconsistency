import io,json
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
from scipy.optimize import root
from scipy.sparse.csgraph import shortest_path
from pre_networks import best_dimensions
from typec_check import fix_gauge, derivatives, certify

ROOT=Path(__file__).resolve().parent

def audit(edges,x):
    n,p=x.shape
    adj=np.zeros((n,n))
    for u,v in edges:
        adj[u,v]=adj[v,u]=1
    delta=shortest_path(adj,directed=False,unweighted=True)
    a,b=np.triu_indices(n,1)
    inc=np.eye(n)[a]-np.eye(n)[b]
    delta=delta[a,b]
    x,mask=fix_gauge(x)
    free=mask.ravel()
    def eq(z):
        x[mask]=z
        _,g,H,_=derivatives(x,inc,delta,True)
        return g[free],H[np.ix_(free,free)]
    x[mask]=root(eq,x[mask],jac=True,tol=3e-11).x
    f,g,H,_=derivatives(x,inc,delta,True)
    assert max(abs(g))<1e-9
    log=io.StringIO()
    with redirect_stdout(log):
        certify(x,mask,inc,delta,H[np.ix_(free,free)])
    return dict(rank=p,F=f,interval=log.getvalue().strip())

def fixed_path(edges,n):
    d=np.bincount(np.array(edges).flatten(),minlength=n)
    return len(edges)==n-1 and np.max(d)==2

def choose(dims):
    return next(d for d in dims if d['lambda'] is None or d['lambda']>1e-7)

def run():
    z=json.loads((ROOT/'pre_null.json').read_text())
    null=[]
    for row in z['classes']:
        r=audit(row['edges'],np.array(choose(row['dims'])['x']))
        null.append({**r,'mask':row['mask'],'n_labeled':row['n_labeled'],'edges':row['edges']})
    control=[]
    for i,line in enumerate((ROOT/'pre_controls.jsonl').read_text().splitlines()):
        x=json.loads(line)
        ed=x['edges']
        if fixed_path(ed,6):
            r=dict(rank=1,F=0,interval='Exact path')
        elif len(ed)==15:
            r=dict(rank=5,F=0,interval='Exact simplex')
        else:
            fits=best_dimensions(ed,6,8122026+i)
            r=audit(ed,np.array(choose(fits)['x']))
            assert abs(r['F']-x['data'][-1][0])<1e-7
        control.append({**r,**{k:x[k] for k in ['model','a','b','sample','edges']}})
    print(json.dumps(dict(null=null,control=control),indent=2))

if __name__=='__main__':
    run()
