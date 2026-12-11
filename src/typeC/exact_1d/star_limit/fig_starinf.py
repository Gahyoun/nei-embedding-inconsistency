# K_{1,m}, m->inf: (a) limit NEI I_p vs p with 1/(4p); (b) finite-m SMACOF F/Q approaching I_p/(1+I_p)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.special import gammaln
def Ilim(p):
    if p==1: return .5
    if p==2: return 12/np.pi**2-1
    c=np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5)); return 2/c**2-1
A=0.65; MK=dict(alpha=A,markeredgewidth=0,lw=0)
plt.rcParams.update({'font.size':8,'axes.linewidth':.6})
fig,ax=plt.subplots(2,1,figsize=(3.75,4.6))
P=np.arange(1,21); I=np.array([Ilim(p) for p in P])
ax[0].loglog(P,I,'o',color='C0',ms=4,**MK)
pp=np.linspace(1,20,100); ax[0].loglog(pp,1/(4*pp),'--',color='0.3',alpha=A,lw=1)
ax[0].set_xlabel(r'$p$'); ax[0].set_ylabel(r'$\mathcal{I}_p=\lim_{m\to\infty}\mathcal{I}$')
ax[0].text(.02,.06,'(a)',transform=ax[0].transAxes)
d=json.load(open('smacof_star.json')); col={2:'C1',3:'C2',4:'C3'}; mk={2:'o',3:'s',4:'^'}; ls={2:'-',3:'--',4:'-.'}
for p in (2,3,4):
    r=[x for x in d if x['p']==p]; m=np.array([x['m'] for x in r]); fq=np.array([x['FQ'] for x in r]); L=Ilim(p)/(1+Ilim(p))
    ax[1].plot(1/m,fq,mk[p],color=col[p],ms=4,**MK)
    ax[1].plot(1/m,fq,ls[p],color=col[p],alpha=A,lw=.8)
    ax[1].plot([0],[L],mk[p],color=col[p],ms=6,**MK)
ax[1].set_xlim(-0.002,0.045); ax[1].set_xlabel(r'$1/m$'); ax[1].set_ylabel(r'$F^\star_p/Q$')
ax[1].text(.02,.06,'(b)',transform=ax[1].transAxes)
fig.tight_layout(); fig.savefig('fig_starinf.png',dpi=200); fig.savefig('fig_starinf.pdf')
