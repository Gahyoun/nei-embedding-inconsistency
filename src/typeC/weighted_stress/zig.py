import numpy as np, itertools
def cycD(n):
    k=np.arange(n); a=np.abs(k[:,None]-k[None]); return np.minimum(a,n-a).astype(float)
def word_order(n,word):  # word[i]=0 add left,1 add right ; returns vertex order
    o=[0]; l,r=-1,1
    for b in word:
        if b: o.append(r%n); r+=1
        else: o.append(l%n); l-=1
    return o
def solve(order,D,W,Lp):
    n=len(D); A=W*D; r=np.empty(n,int); r[order]=np.arange(n)
    t=(A*np.sign(r[:,None]-r[None])).sum(1); x=Lp@t
    Q=(W*D*D)[np.triu_indices(n,1)].sum()
    ok=np.all(np.diff(x[order])>0)
    return Q-t@Lp@t, x, ok
# (a) first-order selection at gamma=0+: dF/dgamma = -sum log d (r-d)^2 at gamma=0 solution
if __name__=="__main__":
  print("(a) first-order splitting among interval-growth words")
  for n in range(5,17):
      D=cycD(n); W=(D>0)*1.0; L=np.diag(W.sum(1))-W; Lp=np.linalg.pinv(L)
      lg=np.log(np.where(D>0,D,1)); iu=np.triu_indices(n,1)
      vals=[]
      for word in itertools.product([0,1],repeat=n-2):
          o=word_order(n,(1,)+word)   # first step fixed right (reflection)
          F,x,ok=solve(o,D,W,Lp); R=np.abs(x[:,None]-x[None])
          slope=-(lg*(R-D)**2)[iu].sum()
          vals.append((slope,word))
      vals.sort(); s0=vals[0][0]
      best=[w for s,w in vals if s<s0+1e-9]
      print(n,"min slope",round(s0,6),"next",round(([s for s,w in vals if s>s0+1e-9]+[np.nan])[0],6),"n_argmin",len(best),"argmin words:",[''.join(map(str,(1,)+w)) for w in best][:4])
  