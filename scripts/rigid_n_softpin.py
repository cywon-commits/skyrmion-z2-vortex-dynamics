"""Static stiffness with the axis n held rigid (A = -n_BP(r - X)) and the canting zeros held by a continuous pin of width w:
    E_pin = lam sum_{i in B,C} exp(-|r_i - zeta_k|^2 / (2 w^2)) (1 - (S_i . n_i)^2),   n_i = n_BP(r_i - X),
which suppresses the canting amplitude only near the exact points zeta_k = (+-R/sqrt3, 0), whether or not a site sits there.
The pin is invariant under spin rotations (it measures |e|^2 relative to the local n), like the hard pin.  B and C relax
(L-BFGS, free canting edge); E(X) at X = 0, +-d gives Kxx, Kyy, compared with infinite-plane London at the exact zeros and
divided by the free-edge image factor f_img (london_disk_images.py) to give the core term 1/(1 + u).
The point: with the hard pin the zero sits on one lattice site and u = 1.52 xi_e^2/(a rho*) carries the lattice length a;
if u follows the pin width w instead, a was the pin size.
Optional angle (degrees): the pair axis is turned by this angle on the lattice, zeta = +-rho* (cos a, sin a); K is then
measured along the pair axis (par) and across it (perp), and the core terms per axis use the continuum per-axis image factors
at Rd = 5R (f_par = 0.906, f_perp = 0.950): u_par = f_par/(K_par/L_par) - 1, u_perp likewise.
usage: python3 rigid_n_softpin.py g R [Rd/R=5] [w=0.5] [lam=5] [d=0.5] [fimg] [angle=0]"""
import numpy as np, sys
from scipy.optimize import minimize
from defect_dyn_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.
w=float(sys.argv[4]) if len(sys.argv)>4 else 0.5; lam=float(sys.argv[5]) if len(sys.argv)>5 else 5.
d=float(sys.argv[6]) if len(sys.argv)>6 else 0.5; fimg=float(sys.argv[7]) if len(sys.argv)>7 else 0.928
ang=np.radians(float(sys.argv[8])) if len(sys.argv)>8 else 0.; uh=np.array([np.cos(ang),np.sin(ang)]); vh=np.array([-uh[1],uh[0]])
D=Disk(g,k*R); A=D.sub==0; BC=~A; rs=R/np.sqrt(3); zeta=np.array([rs*uh,-rs*uh])
c=1/(2*g); rho_n=g*(1-c*c)/np.sqrt(3); xi=0.5*np.sqrt(g/(2*g-1))
wt=sum(np.exp(-np.sum((D.pos-z)**2,1)/(2*w*w)) for z in zeta)*BC
idx=np.where(BC)[0]
def relax(S,X):
    n=bp(D.pos,R,X); St=S.copy(); St[A]=-n[A]
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u
        H=D.Jm@St; sn=np.sum(St*n,1); H=H-2*lam*(wt*sn)[:,None]*n; Hf=H[idx]
        Ep=lam*np.sum(wt*(1-sn*sn))
        return 0.5*np.sum(St*(D.Jm@St))+Ep,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,St[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=80000,maxfun=160000,gtol=1e-10,ftol=1e-18,maxcor=40))
    St[idx]=unit(r.x.reshape(-1,3)); return St,r.fun,n
zc=rs*np.exp(1j*ang); S0=D.ansatz(R,[zc,-zc],(0.,0.)); S0,E0,n0=relax(S0,(0.,0.)); S0,E0,n0=relax(S0,(0.,0.))
Es={}
for key,vec in (("p+",d*uh),("p-",-d*uh),("q+",d*vh),("q-",-d*vh)): Es[key]=relax(S0,tuple(vec))[1]
Kxx=(Es["p+"]+Es["p-"]-2*E0)/d**2; Kyy=(Es["q+"]+Es["q-"]-2*E0)/d**2      # along / across the pair axis
Lx,Ly=3*np.pi*rho_n/R**2,6*np.pi*rho_n/R**2; ratio=np.sqrt(Kxx*Kyy/(Lx*Ly)); u=fimg/ratio-1
p=D.amp(S0,n0); zt=D.track(p,[zeta[0],zeta[1]],rad=3.0)
up,uq=0.906/(Kxx/Lx)-1,0.950/(Kyy/Ly)-1
print(f"g={g} R={R} Rd={k}R pin w={w} lam={lam} angle={np.degrees(ang):.0f}: u_par {up:.3f} u_perp {uq:.3f} ratio {uq/up if up!=0 else np.nan:.2f}; Kxx/L {Kxx/Lx:.3f} Kyy/L {Kyy/Ly:.3f} sqrt(det)/L {ratio:.3f}  u = {u:.3f}  "
      f"u/(xi^2/rho*) = {u/(xi*xi/rs):.2f}  u/(xi^2/(w rho*)) = {u*w/(xi*xi/rs):.2f}   zeros at {np.round(zt,2).tolist()}  min amp {p[BC].min():.3f}")
