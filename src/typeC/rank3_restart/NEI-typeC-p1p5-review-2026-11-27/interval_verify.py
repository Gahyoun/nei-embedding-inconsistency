"""interval_verify.py -- verbatim appendix code of the uploaded p1-p5 note (2026-11-27): interval certification of P9+(0,k), k=3..7."""
import numpy as np
from mpmath import iv
iv.dps=45
def data(n,k):
 i,j=np.triu_indices(n,1); D=np.minimum(j-i, i+1+abs(k-j)).astype(float);return i,j,D

centers = {3: ['1.2991627005279', '1.0317898510159', '-1.2713518324120', '-0.1691353763024', '-1.1916253355829', '-0.9636439407144', '-1.8364239290149', '-1.7488781429029', '-2.4736957367094', '-2.5300488040541', '-3.1076697001813', '-3.3094019333350', '-3.7401686108609', '-4.0878101689896', '-4.3719006751203'], 4: ['1.1611090003913', '1.5193558631310', '1.1066118177953', '0.5785355940394', '1.7870758739449', '-0.4543939572460', '1.1342858544235', '-1.4414173897134', '1.4538179995946', '-2.4109481703485', '1.7676871948394', '-3.3721776741923', '2.0788689923514', '-4.3296490497228', '2.3888341585776'], 5: ['1.1581888190444', '2.0255334881490', '-1.0402386494917', '1.1895643394304', '-2.1058552805272', '0.0318896085200', '-2.1403597523894', '-0.6805818328827', '-1.0805575530940', '-1.7343383795044', '-1.0962576630944', '-2.7646583263193', '-1.1116085871202', '-3.7816063865427', '-1.1267602807360'], 6: ['1.1524273259255', '2.0115017085004', '0.9442991391018', '1.7488284489246', '2.1404830620431', '0.5731494200861', '2.6379652026625', '-0.4732484556511', '2.1551192367915', '-0.8163699404033', '0.9502516908228', '-1.8679343779412', '0.7193358150415', '-2.8866085186897', '0.4956424087787'], 7: ['1.2118117003326', '2.1268156899203', '0.8773491768274', '2.2421572929269', '2.1714978932478', '1.2532667055300', '3.0142434014039', '-0.0143107361213', '2.9993669497238', '-0.8790972804790', '2.1504665846933', '-0.9074245882545', '0.8839685326179', '-1.9243857635204', '0.4682411698111']}

def verify(n,k):
 i,j,D=data(n,k); free=[2]+list(range(4,2*n))
 def fgH(t):
  a=[iv.mpf(0) for _ in range(2*n)]
  for u,v in zip(free,t):a[u]=v
  g=[iv.mpf(0) for _ in a]; H=[[iv.mpf(0) for _ in a] for _ in a]; S=[[iv.mpf(0) for _ in range(n)] for _ in range(n)];E=iv.mpf(0)
  for u,v,d in zip(i,j,D):
   d=int(d); b=[a[2*u+t]-a[2*v+t] for t in (0,1)]; r=iv.sqrt(sum(z**2 for z in b)); w=1-d/r; E+=(r-d)**2
   S[u][u]+=w;S[v][v]+=w;S[u][v]-=w;S[v][u]-=w
   for t in (0,1):
    g[2*u+t]+=2*w*b[t];g[2*v+t]-=2*w*b[t]
    for q in (0,1):
     val=2*(w*(t==q)+d*b[t]*b[q]/r**3)
     H[2*u+t][2*u+q]+=val;H[2*v+t][2*v+q]+=val;H[2*u+t][2*v+q]-=val;H[2*v+t][2*u+q]-=val
  A=[[S[u][v]+1+sum(a[2*u+t]*a[2*v+t] for t in (0,1)) for v in range(n)] for u in range(n)]
  return iv.matrix([g[u] for u in free]),iv.matrix([[H[u][v] for v in free] for u in free]),A,E
 ts=centers[k]; t=[iv.mpf(s) for s in ts]; g,H,_,E=fgH(t)
 h=np.array([[float(H[u,v].mid) for v in range(len(t))] for u in range(len(t))])
 R=iv.matrix([[iv.mpf(format(w,'.14g')) for w in row] for row in np.linalg.inv(h)])
 rad=iv.mpf('0.0000001'); box=[a+iv.mpf([-1,1])*rad for a in t]
 assert box[0].a > 0 and not (0 in box[2])
 _,HB,A,_=fgH(box)
 M=iv.eye(len(t))-R*HB; q=max(sum(abs(M[u,v]) for v in range(len(t))).b for u in range(len(t))); e=max(abs(w).b for w in R*g)
 assert q<1 and e+q*rad<rad
 piv=[]
 for z in range(n):
  assert A[z][z].a>0
  piv.append(float(A[z][z].a))
  for u in range(z+1,n):
   for v in range(z+1,n): A[u][v]-=A[u][z]*A[z][v]/A[z][z]
 print(k,float(q),float(e),min(piv),float(E.mid),flush=True)
for k in range(3,8):verify(9,k)
