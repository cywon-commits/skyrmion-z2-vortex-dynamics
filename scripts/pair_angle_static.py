"""Static orientation energy of the skyrmion + pair composite: E(phi) with the two zeros pinned on a circle about the skyrmion.
The free equilibrium (free3_common: fixed edge ring holding the far-field spin frame) is taken, the B and C sites nearest to
X0 + rho_p e^{i(phi0 + dphi)} and the antipode are set along n and frozen (hard pins), and the rest relaxes (size constraint
kappa as in the dynamics).  The pin registry costs a little energy (+-0.002 from pin to pin), so E(dphi) over +-30 deg is fitted
with a - (E_phiphi/4) cos 2(dphi - d_min) (a parabola over +-10 deg is printed too, but the registry noise dominates it); E_phiphi is compared with 2 rho_p^2 K_t from the differential mode (pair_orientation.py).
Also: the radial scan (rho_p varied at fixed angle) gives the breathing curvature for comparison with K_r.
environment: PAS_ANGLES (comma list, deg), PAS_RADIAL (0 skips the radial scan), PAS_GTOL (L-BFGS gtol, default 1e-9),
PAS_OFF (lattice offset of the disk, default 0.31,0.17; 0,0 puts the skyrmion centre on an A site, a C3 centre).
With angles over a half turn the harmonics |U_m| (m = 2, 4, 6, 8, 10) of E(dphi) are printed: with the canting free at the edge
ring and the centre on a C3 point, the combined symmetry (lattice C3 x global spin rotation) allows only m = 6, 12, ...
usage: python3 pair_angle_static.py g R [Rd/R=8] [ring: all | A (canting free at the edge) | BC (n free at the edge)]"""
import numpy as np, sys
from scipy.optimize import minimize
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 8.; kap=0.005
ring=sys.argv[4] if len(sys.argv)>4 else "all"
import os
ANG=[int(a) for a in os.environ.get("PAS_ANGLES","-30,-20,-10,-5,0,5,10,20,30").split(",")]
RADIAL=os.environ.get("PAS_RADIAL","1")=="1"; GTOL=float(os.environ.get("PAS_GTOL","1e-9"))
OFF=tuple(float(x) for x in os.environ.get("PAS_OFF","0.31,0.17").split(","))
ns=setup(g,R,k,kap,off=OFF); eq=equilibrium(ns,ring=ring); D,A,BC=ns["D"],ns["A"],ns["BC"]; S0,X0,Z0,idx=eq["S0"],eq["X0"],eq["Z0"],eq["idx"]
w_=lambda Az: ((1+Az)/2)**2; Phi0=w_(S0[A,2]).sum()-eq["dP"]
def relax(pins,S_init):
    S=S_init.copy(); n=D.local_n(S); S[pins]=n[pins]
    fr=np.setdiff1d(idx,pins); St=S.copy()
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[fr]=u; H=D.Jm@St; dP=w_(St[A,2]).sum()-Phi0
        H[A,2]+=kap*dP*(1+St[A,2])/2; Hf=H[fr]
        return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,S[fr].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=60000,maxfun=120000,gtol=GTOL,ftol=1e-16,maxcor=40))
    St[fr]=unit(r.x.reshape(-1,3)); return r.fun,St
Efree=relax(np.array([],int),S0)[0]
zc=0.5*(Z0[0]-Z0[1]); rp=np.linalg.norm(zc); phi0=np.arctan2(zc[1],zc[0]); xc=X0
print(f"g={g} R={R} Rd={k}R ring={ring} lattice offset {OFF}: free equilibrium E = {Efree:.6f}; pair half-length {rp:.2f}, axis {np.degrees(phi0):.1f} deg")
def pinned(dphi,r=rp):
    z=xc+r*np.array([np.cos(phi0+dphi),np.sin(phi0+dphi)])
    pins=D.pins([complex(*z),complex(*(2*xc-z))]); return relax(pins,S0)[0]
rows=[]
for d in ANG:
    E=pinned(np.radians(d)); rows.append((d,E)); print(f"  dphi {d:+4d} deg: E - E_free = {E-Efree:+.5f}")
d=np.radians(np.array([r[0] for r in rows])); E=np.array([r[1] for r in rows])
p=np.polyfit(d[np.abs(d)<0.2],E[np.abs(d)<0.2],2) if np.sum(np.abs(d)<0.2)>=3 else np.zeros(3); c=np.linalg.lstsq(np.stack([np.ones_like(d),np.cos(2*d),np.sin(2*d)],1),E,rcond=None)[0]
Ec=4*np.hypot(c[1],c[2]); dmin=np.degrees(0.5*(np.arctan2(c[2],c[1])+np.pi)); dmin=(dmin+90)%180-90
if np.ptp(d)>np.radians(140):
    ms_=[2,4,6,8,10][:max(1,(len(d)-1)//2)]
    Mh=np.stack([np.ones_like(d)]+[f(m*d) for m in ms_ for f in (np.cos,np.sin)],1); ch=np.linalg.lstsq(Mh,E,rcond=None)[0]
    print("  harmonics of E(dphi) over a half turn: "+", ".join(f"|U_{m}| = {np.hypot(ch[1+2*i],ch[2+2*i]):.4f}" for i,m in enumerate(ms_))
          +f";  fit residual rms {np.std(Mh@ch-E):.4f}")
print(f"  E_phiphi: parabola (|dphi| <= 10 deg, sensitive to the pin registry, +-0.002) {2*p[0]:.4f};  fit over +-30 deg "
      f"E = a - (E_phiphi/4) cos 2(dphi - d_min): E_phiphi = {Ec:.4f}, d_min = {dmin:+.1f} deg;  K_t = E_phiphi/(2 rho_p^2) = {Ec/(2*rp*rp):.5f}")
rr=[]
for dr in ((-1.0,-0.5,0,0.5,1.0) if RADIAL else ()):
    E_=pinned(0.,rp+dr); rr.append((dr,E_)); print(f"  rho_p {rp+dr:.2f}: E - E_free = {E_-Efree:+.5f}")
q=np.polyfit([x for x,_ in rr],[y for _,y in rr],2) if rr else np.array([np.nan,np.nan,np.nan])
print(f"  breathing: d2E/d rho_p^2 = {2*q[0]:.5f} -> per-zero K_r = {2*q[0]/2:.5f};  minimum at rho_p {rp-q[1]/(2*q[0]):.2f}")
print(f"RESULT g={g} R={R} Rd={k:g} ring={ring} Ephiphi={Ec:.4f} Kt_static={Ec/(2*rp*rp):.5f} Kr_static={q[0]:.5f} rp={rp:.3f} axis={np.degrees(phi0):.1f} rho_n={g*(1-1/(4*g*g))/np.sqrt(3):.5f}")
