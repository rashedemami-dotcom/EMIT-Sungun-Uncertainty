import numpy as np
from scipy.optimize import nnls,minimize

class Fit:
 def __init__(self,E):
  self.E=np.asarray(E,dtype=float); self.Q=self.E@self.E.T; self.n=len(E)
  self.fallbacks=0;self.neq=0
 def solve(self,y):
  E,Q,n=self.E,self.Q,self.n
  c=E@y
  a,_=nnls(E.T,y,maxiter=3000)
  if a.sum()>1+1e-10:
   self.neq+=1
   a=a/a.sum()
   active=a>1e-12
   for it in range(500):
    ii=np.flatnonzero(active)
    G=np.empty((len(ii)+1,len(ii)+1));G[:-1,:-1]=Q[np.ix_(ii,ii)];G[-1,:-1]=1;G[:-1,-1]=1;G[-1,-1]=0
    rhs=np.r_[c[ii],1.]
    try:x=np.linalg.solve(G,rhs)
    except np.linalg.LinAlgError:x=np.linalg.lstsq(G,rhs,rcond=1e-13)[0]
    v=np.zeros(n);v[ii]=x[:-1];lam=x[-1]
    if v.min()<-1e-10:
     jj=(v<0)&active
     alpha=np.min(a[jj]/(a[jj]-v[jj]))
     a=a+alpha*(v-a);a[np.abs(a)<1e-11]=0
     active=active&(a>0)
     continue
    a=np.maximum(v,0);a/=a.sum()
    red=Q@a-c+lam
    if np.max(np.abs(red[active]))>1e-6:break
    z=np.where(active,np.inf,red)
    if np.min(z)>=-1e-8:
     return a,self.kkt(a,c)
    active[np.argmin(z)]=True
   self.fallbacks+=1
   obj=lambda a: .5*np.dot(a@E-y,a@E-y)
   res=minimize(obj,a,jac=lambda a:Q@a-c,method='SLSQP',bounds=[(0,1)]*n,
       constraints=[{'type':'eq','fun':lambda a:a.sum()-1,'jac':lambda a:np.ones(n)}],
       options={'ftol':1e-12,'maxiter':500})
   if not res.success:raise RuntimeError(res.message)
   a=np.maximum(res.x,0);a/=a.sum()
  return a,self.kkt(a,c)
 def kkt(self,a,c):
  g=self.Q@a-c
  lam=max(0.,-np.mean(g[a>1e-8])) if a.sum()>1-1e-7 and np.any(a>1e-8) else 0.
  r=g+lam
  return max(float(np.max(np.maximum(-r,0))),float(np.max(np.abs(r[a>1e-8]))) if np.any(a>1e-8) else 0.,float(max(0,a.sum()-1)),float(abs(lam*(1-a.sum()))))
 def batch(self,Y):
  A=np.empty((len(Y),self.n)); K=np.empty(len(Y))
  for j,y in enumerate(Y):A[j],K[j]=self.solve(y)
  R=A@self.E
  return A,K,R
