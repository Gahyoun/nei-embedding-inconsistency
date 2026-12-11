import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
C=['#4054c9','#235d8f','#6751a2','#a36324','#68758b']
fig,ax=plt.subplots(1,3,figsize=(10.5,3.3),constrained_layout=True)
# (a) third singular value vs gamma
for i,(n,k) in enumerate([(12,5),(16,6),(20,8),(30,10)]):
    g=[];s=[]
    for l in open(f'gc_{n}_{k}.txt'):
        p=l.split(); g.append(float(p[0])); s.append(float(p[2].split('=')[1]))
    ax[0].plot(g,np.array(s)/n,'o-',ms=2.5,lw=1,color=C[i],label=f'$P_{{{n}}}+(0,{k})$')
ax[0].set_xlim(0,0.6); ax[0].set_xlabel(r'weight exponent $\gamma$'); ax[0].set_ylabel(r'3rd singular value / $n$')
ax[0].legend(frameon=False,fontsize=8); ax[0].set_title('(a) rank 3 closes at $\\gamma_c$',loc='left',fontsize=9)
# (b) cycle NEI
d=json.load(open('cycnei.json'))
for i,g in enumerate(['0.0','0.5','1.0','2.0']):
    a=np.array(d[g]); ax[1].plot(a[:,0],a[:,1],'o-',ms=3,lw=1,color=C[i],label=f'$\\gamma={float(g):g}$')
ax[1].axhline(0.268268,ls=':',color='k',lw=0.8); ax[1].set_xscale('log',base=2)
ax[1].set_xlabel('$N$'); ax[1].set_ylabel(r'$\mathcal{I}_{\rm gs}(1;C_N)$, folded order')
ax[1].legend(frameon=False,fontsize=8); ax[1].set_title('(b) cycle ground-state NEI',loc='left',fontsize=9)
# (c) capture ratios
page={'P8+(0,4)':0.205,'P7+(0,2)':0.289,'3x3 grid':0.881,'C6':0.943,'C8':0.952,'C9':0.959,'K2,2,2,2':0.965,'W7':0.983,'K3,3':0.984,'Petersen':0.985,'K2,5':0.985,'K4,4':0.994,'K1,5':0.995,'K1,7':0.998,'K8':1.0,'K6':1.0}
cap={1:{},2:{}}
for g,f in [(1,'g1.jsonl'),(2,'g2.jsonl')]:
    for l in open(f):
        if l.startswith('{'): r=json.loads(l); cap[g][r['graph']]=r['capture']
names=list(page); y=np.arange(len(names))
ax[2].scatter([page[n] for n in names],y,s=14,color=C[4],label=r'$\gamma=0$')
ax[2].scatter([cap[1][n] for n in names],y,s=14,marker='s',color=C[1],label=r'$\gamma=1$')
ax[2].scatter([cap[2][n] for n in names],y,s=18,marker='^',color=C[0],label=r'$\gamma=2$')
ax[2].set_yticks(y); ax[2].set_yticklabels([n.replace('x',r'$\times$') for n in names],fontsize=7); ax[2].invert_yaxis()
ax[2].set_xlabel('capture ratio'); ax[2].legend(frameon=False,fontsize=8,loc='lower left'); ax[2].set_title('(c) 2d lower bound tightness',loc='left',fontsize=9)
fig.savefig('weighted.png',dpi=160); print('ok')
json.dump({'cap':cap,'page':page},open('cap.json','w'))
