"""Deviation of the B, C mean from the n direction in the relaxed state: N = (S_B + S_C)/2 against n = -S_A.
The third-order term is E3 = (1/(4 A_c)) Re Int (S_A - g N).D^3 E with E = (S_B - S_C)/2; for the symmetric canting N = c n, E = s e.
At every A site the three B and the three C neighbours are averaged (both stencils are centred on the A site, so first-order
gradient offsets cancel and the second-order ones are equal), N = (<B> + <C>)/2, E = (<B> - <C>)/2, and
  dN = N - (N.n) n  is resolved along e_hat = E_perp/|E_perp| and nu = n x e_hat;   E.n is the n component of E.
Printed for the relaxed state (all spins, and with A frozen at exact BP) and for the unrelaxed analytic texture (stencil baseline),
as rms over rings of distance d from the nearer zero and over the rest of the skyrmion (r < 2R).
usage: python3 canting_mean_deviation.py g R [Rd/R=5]"""
import numpy as np, sys
from scipy.optimize import minimize
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.
ns=setup(g,R,k,0.005); eq=equilibrium(ns,ring="all",axis=np.radians(20.)); D,A,BC=ns["D"],ns["A"],ns["BC"]; S0,Z0,X0=eq["S0"],eq["Z0"],eq["X0"]
J=(D.Jm!=0).astype(float).tocsr(); mB=(D.sub==1).astype(float); mC=(D.sub==2).astype(float)
def analyse(S,lab):
    nb=(J@(S*mB[:,None]))/np.maximum(J@mB,1)[:,None]; nc=(J@(S*mC[:,None]))/np.maximum(J@mC,1)[:,None]
    ok=A&((J@mB)==3)&((J@mC)==3)&(np.hypot(*(D.pos-X0).T)<2*R)
    n=-S[ok]; N=0.5*(nb+nc)[ok]; E=0.5*(nb-nc)[ok]; dN=N-np.sum(N*n,1)[:,None]*n; Ep=E-np.sum(E*n,1)[:,None]*n
    eh=Ep/np.maximum(np.linalg.norm(Ep,axis=1),1e-9)[:,None]; nu=np.cross(n,eh)
    de,dnu,En=np.sum(dN*eh,1),np.sum(dN*nu,1),np.sum(E*n,1); dz=np.min(np.linalg.norm(D.pos[ok][:,None,:]-Z0[None],axis=2),1)
    print(f"  {lab}: rms over [d<1.5, 1.5-3, 3-5, >5]:  dN.e "+" ".join(f"{np.sqrt(np.mean(de[m]**2)):.4f}" for m in (dz<1.5,(dz>=1.5)&(dz<3),(dz>=3)&(dz<5),dz>=5))
          +"   dN.nu "+" ".join(f"{np.sqrt(np.mean(dnu[m]**2)):.4f}" for m in (dz<1.5,(dz>=1.5)&(dz<3),(dz>=3)&(dz<5),dz>=5))
          +"   E.n "+" ".join(f"{np.sqrt(np.mean(En[m]**2)):.4f}" for m in (dz<1.5,(dz>=1.5)&(dz<3),(dz>=3)&(dz<5),dz>=5)))
print(f"g={g} R={R} Rd={k}R: s={D.sth:.3f}; zeros at {np.round(Z0,2).tolist()}")
analyse(S0,"relaxed (all spins)        ")
# A frozen at exact BP, B and C relaxed
S=S0.copy(); S[A]=-bp(D.pos,R)[A]; idx=eq["idx"]; fr=idx[~A[idx]]; St=S.copy()
def f(v):
    V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[fr]=u; H=D.Jm@St; Hf=H[fr]
    return 0.5*np.sum(St*H),((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
r=minimize(f,S[fr].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=100000,maxfun=200000,gtol=1e-9,ftol=1e-17,maxcor=40)); St[fr]=unit(r.x.reshape(-1,3))
analyse(St,"relaxed, A frozen at BP    ")
zc=0.5*(Z0[0]-Z0[1]); San=D.ansatz(R,[complex(*zc),complex(*(-zc))]); San[A]=-bp(D.pos,R)[A]
analyse(San,"analytic texture (baseline)")
