import json,sys,numpy as np
for f in sys.argv[1:]:
    rows=[l.split() for l in open(f) if len(l.split())==3 and l.split()[0].isdigit()]
    F=np.array([float(r[1]) for r in rows]); G=np.array([float(r[2]) for r in rows]); Fb=F.min()
    rel=np.sort(F/Fb-1); u=[]
    for x in rel:
        if not u or x-u[-1][0]>1e-10: u.append([x,1])
        else: u[-1][1]+=1
    print(f, 'n',len(F),'best %.10f'%Fb,'max|g| %.1e'%G.max(),'hits(<1e-10)',u[0][1],'distinct levels',len(u),'next 4 rel gaps',[('%.1e'%x,c) for x,c in u[1:5]])
