import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
C={'grid':'#a36324','ER':'#4054c9','SBM':'#6751a2','RGG':'#235d8f'}
R=[json.loads(l) for l in open('res.jsonl')]; R2=[json.loads(l) for l in open('res2.jsonl')]
fig,ax=plt.subplots(1,3,figsize=(10.5,3.3),constrained_layout=True)
for f in ['grid','ER','SBM','RGG']:
    for g,ls,mk in [(0.0,'-','o'),(2.0,'--','^')]:
        a=sorted([(int(r['N']),r['actual_reduction']) for r in R2 if r['fam']==f and r['gamma']==g])
        b=sorted([(r['N'],r['actual_reduction']) for r in R if r['fam']==f and r['gamma']==g and r['N']>300])
        ax[0].plot([x for x,_ in a],[y for _,y in a],ls,marker=mk,ms=3.5,lw=1,color=C[f],label=f'{f}' if g==0 else None)
        ax[0].plot([x for x,_ in b],[y for _,y in b],ls='none',marker=mk,ms=4,mfc='none',color=C[f])
    a=sorted([(int(r['N']),r['rank_eff']) for r in R2 if r['fam']==f and r['gamma']==0])
    ax[1].plot([x for x,_ in a],[y for _,y in a],'o-',ms=3.5,lw=1,color=C[f],label=f)
NN=np.array([50,300]); ax[1].plot(NN,2.1*np.sqrt(NN),':',color='k',lw=0.8,label=r'$2.1\sqrt{N}$')
ax[0].set_xscale('log',base=2); ax[0].set_xlabel('$N$'); ax[0].set_ylabel(r'$(\langle F_2\rangle-F_\infty)/\langle F_2\rangle$')
ax[0].set_title('(a) dimension gap (o: $\\gamma=0$, ^: $\\gamma=2$)',loc='left',fontsize=9); ax[0].legend(frameon=False,fontsize=8,loc='center right')
ax[1].set_xscale('log',base=2); ax[1].set_yscale('log',base=2); ax[1].set_xlabel('$N$'); ax[1].set_ylabel('certified optimal rank ($\\gamma=0$)')
ax[1].set_title('(b) optimal rank grows like $\\sqrt{N}$',loc='left',fontsize=9); ax[1].legend(frameon=False,fontsize=8)
T={5:[.6204,.7083,.7721,.8207,.8625],6:[.6032,.6580,.6979,.7300,.7571],7:[.5335,.5854,.6263,.6602,.6889],8:[.5762,.6427,.6974,.7428,.7807]}
n=np.array([64,128,256,512,1024]); cc=['#a36324','#4054c9','#6751a2','#235d8f']
for i,(k,g) in enumerate(T.items()):
    ax[2].plot(n,g,'o-',ms=3.5,lw=1,color=cc[i],label=f'$k={k}$')
ax[2].errorbar([1024],[.8625],yerr=[[.0125],[.0125]],fmt='none',color=cc[0],lw=1,capsize=2)
ax[2].axhline(1,ls=':',color='k',lw=0.8); ax[2].set_xscale('log',base=2); ax[2].set_xlabel('$n$'); ax[2].set_ylabel(r'$\gamma_c(n,k)$')
ax[2].set_title('(c) critical exponent of $P_n+(0,k)$',loc='left',fontsize=9); ax[2].legend(frameon=False,fontsize=8,loc='lower right')
fig.savefig('scale.png',dpi=160); print('ok')
