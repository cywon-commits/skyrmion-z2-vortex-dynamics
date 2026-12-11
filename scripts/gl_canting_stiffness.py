"""Continuum Ginzburg-Landau canting field on a rigid BP axis: which length sets the core term of the London stiffness?
Fields on a square grid (spacing h) inside a disk of radius Rd = k R (free edge):
    n(r) = n_BP(r - X) (rigid, core n_z = -1),   e(r) = v - (v.n)n  (3-vector kept perpendicular to n by projection),
    E = (kappa/2) sum_links |e_i - e_j|^2 + h^2 sum_i [ (r0/2)|e_i|^2 + (1/4)|e_i|^4 ],   kappa = 1, r0 = -1/xi^2,
so e0^2 = 1/xi^2, xi = sqrt(kappa/|r0|) (healing length convention of claude/analytic-derivations.md) and the London phase
stiffness is rho = kappa e0^2 = 1/xi^2.  The 3-component gradient is the continuum of the lattice model: it contains the
covariant part plus (kappa/2)(e.d_mu n)^2 = (kappa/2) b |e|^2 for a BP axis.
The two zeros are held by e = 0 on the grid nodes at zeta = (+-R/sqrt3, 0) (point pins; the grid is aligned so these are
nodes).  K_xx, K_yy from E(X) at X = 0, +-d (each relaxed from the X = 0 state, only n moved), compared with
infinite-plane London K_xx = 3 pi rho/R^2, K_yy = 6 pi rho/R^2, divided by the free-edge image factor f_img (london_disk_images)
to give the core term 1/(1 + u).  If u does not depend on h (h << xi), the length in u is a continuum one.
Optional "cov": drop the (e.d n)^2 = b|e|^2 part (covariant gradient only), to see whether that term carries the core effect.
usage: python3 gl_canting_stiffness.py R xi [h=xi/3] [Rd/R=4] [d=0.5] [cov]"""
import numpy as np, sys, scipy.sparse as sp
from scipy.optimize import minimize
R,xi=float(sys.argv[1]),float(sys.argv[2]); htar=float(sys.argv[3]) if len(sys.argv)>3 else xi/3
k=float(sys.argv[4]) if len(sys.argv)>4 else 4.; d=float(sys.argv[5]) if len(sys.argv)>5 else 0.5; cov="cov" in sys.argv
rs=R/np.sqrt(3); m=max(1,int(round(rs/htar))); h=rs/m; Rd=k*R
nmax=int(Rd/h)+1; ii=np.arange(-nmax,nmax+1); Xg,Yg=np.meshgrid(ii*h,ii*h,indexing="ij"); inside=np.hypot(Xg,Yg)<Rd
idx=-np.ones(Xg.shape,int); idx[inside]=np.arange(inside.sum()); N=inside.sum(); pos=np.column_stack([Xg[inside],Yg[inside]])
I,J=np.where(inside); a_,b_=[],[]
for di,dj in ((1,0),(0,1)):
    kk=np.full(len(I),-1); ok=(I+di<Xg.shape[0])&(J+dj<Xg.shape[1]); kk[ok]=idx[I[ok]+di,J[ok]+dj]; ok=kk>=0
    a_.append(idx[I[ok],J[ok]]); b_.append(kk[ok])
a_=np.concatenate(a_); b_=np.concatenate(b_)
deg=np.bincount(a_,minlength=N)+np.bincount(b_,minlength=N)
Adj=sp.csr_matrix((np.ones(2*len(a_)),(np.concatenate([a_,b_]),np.concatenate([b_,a_]))),shape=(N,N))
Lap=sp.diags(deg)-Adj           # graph Laplacian: sum_links |e_i - e_j|^2 = e^T Lap e
pins=[idx[nmax+m,nmax],idx[nmax-m,nmax]]; free=np.ones(N,bool); free[pins]=False
r0=-1/xi**2; e0=1/xi
def nfield(X):
    x,y=pos[:,0]-X[0],pos[:,1]-X[1]; q=x*x+y*y+R*R; return np.column_stack([2*R*x,2*R*y,x*x+y*y-R*R])/q[:,None]
def ansatz(n):
    t=np.array([1.,0,0])-n[:,0:1]*n; t/=np.linalg.norm(t,axis=1)[:,None]; u=np.cross(n,t)
    w=(pos[:,0]+1j*pos[:,1])/R; chi=np.angle((w-rs/R)*(w+rs/R)/(w*w-1+1e-12))
    amp=e0*np.tanh(np.hypot(pos[:,0]-rs,pos[:,1])/xi)*np.tanh(np.hypot(pos[:,0]+rs,pos[:,1])/xi)
    return amp[:,None]*(np.cos(chi)[:,None]*t+np.sin(chi)[:,None]*u)
def energy_grad(v,n):
    V=np.zeros((N,3)); V[free]=v.reshape(-1,3); e=V-np.sum(V*n,1)[:,None]*n
    Le=Lap@e; ee=np.sum(e*e,1)
    E=0.5*np.sum(e*Le)+h*h*np.sum(0.5*r0*ee+0.25*ee*ee); G=Le+h*h*(r0+ee)[:,None]*e
    if cov:   # subtract (1/2) sum_links ((e_i.n_j)^2 + (e_j.n_i)^2)/2 ~ (1/2) h^2 (e.dn)^2 : the non-covariant part
        A=e[a_]; B=e[b_]; na=n[a_]; nb=n[b_]; p1=np.sum(A*nb,1); p2=np.sum(B*na,1)
        E-=0.5*np.sum(p1*p1+p2*p2)
        Gc=np.zeros((N,3)); np.add.at(Gc,a_,p1[:,None]*nb); np.add.at(Gc,b_,p2[:,None]*na); G-=Gc
    G=G-np.sum(G*n,1)[:,None]*n; return E,G[free].ravel()
def relax(e_start,n):
    r=minimize(energy_grad,e_start[free].ravel(),args=(n,),jac=True,method="L-BFGS-B",
               options=dict(maxiter=200000,maxfun=400000,gtol=1e-11,ftol=1e-20,maxcor=30))
    V=np.zeros((N,3)); V[free]=r.x.reshape(-1,3); e=V-np.sum(V*n,1)[:,None]*n; return e,r.fun,r.nit
n0=nfield((0.,0.)); e00,E0,it0=relax(ansatz(n0),n0); e00,E0,_=relax(e00,n0)
Es={}
for X in ((d,0.),(-d,0.),(0.,d),(0.,-d)):
    nX=nfield(X); Es[X]=relax(e00,nX)[1]
Kxx=(Es[(d,0.)]+Es[(-d,0.)]-2*E0)/d**2; Kyy=(Es[(0.,d)]+Es[(0.,-d)]-2*E0)/d**2
rho=e0*e0; Lx,Ly=3*np.pi*rho/R**2,6*np.pi*rho/R**2; ratio=np.sqrt(Kxx*Kyy/(Lx*Ly))
fimg={3:0.823,4:0.892,5:0.928,8:0.970}.get(int(round(k)),1-1.886/k**2); u=fimg/ratio-1
print(f"R={R} xi={xi} h={h:.3f} Rd={k}R N={N}{' cov' if cov else ''}: Kxx/L {Kxx/Lx:.3f} Kyy/L {Kyy/Ly:.3f} sqrt(det)/L {ratio:.3f} "
      f"f_img {fimg:.3f} u {u:.3f}  u/(xi/rho*) {u/(xi/rs):.3f}  u/(xi/rho*)^2 {u/(xi/rs)**2:.2f}  (iters {it0})")
