"""How strongly does the lattice hold the zeros?  lambda = K_w R^2/(2 pi rho_n) from the common-translation mode.
The common translation (skyrmion and both zeros together) is the one mode that London leaves free: E_London depends on
differences only, so in the continuum it is a zero mode with dZ/dX = 1.  A lattice well K_w on each zero (isotropic) holds it:
in the three-body model (London Hessian at the actual positions, K_bd on X, gyros G_X, G_v, G_v) the common mode then has
  share s = dZ/dX: 1 (K_w = 0) -> 0 (zeros pinned),   frequency w_c: K_bd/(G_X + 2G_v) -> skyrmion around fixed zeros.
Both are measured on the free lattice (dipole centre of the zeros, flux centre of the skyrmion; free3_common) and each is
inverted for K_w separately: two independent readings of the same number.
Expected form [estimate]: the zero is a canting vortex with core xi_e = (1/2) sqrt(g/(2g - 1)); its Peierls well is the lattice
Fourier component of the core, ~ (rho_n/xi_e^2) exp(-kappa xi_e), so lambda xi_e^2/R^2 ~ C exp(-kappa xi_e) and the boundary
lambda = 1 moves to larger xi_e (closer to the transition) only logarithmically with R.
environment: CMS_AXIS initial pair axis in deg (default 0; with the edge phase of the ansatz the third-order term has its minimum at 45)
usage: python3 common_mode_scan.py scan g R [Rd/R=8] [nmodes=4]
       python3 common_mode_scan.py zeros g R w0 [nmodes=10] [Rd/R=8]     localized zero modes near w0 (shift-invert)"""
import numpy as np, sys
from scipy.optimize import brentq
from scipy.linalg import eig
from free3_common import *
mode=sys.argv[1]; g,R=float(sys.argv[2]),float(sys.argv[3])
if mode=="scan":
    k=float(sys.argv[4]) if len(sys.argv)>4 else 8.; nm=int(sys.argv[5]) if len(sys.argv)>5 else 4; w0=0.
else:
    w0=float(sys.argv[4]); nm=int(sys.argv[5]) if len(sys.argv)>5 else 10; k=float(sys.argv[6]) if len(sys.argv)>6 else 8.
kap=0.005
import os
ns=setup(g,R,k,kap); eq=equilibrium(ns,axis=np.radians(float(os.environ.get("CMS_AXIS","0")))); fr=frame(ns,eq)   # CMS_AXIS: initial pair axis (deg)
_z=eq["Z0"][0]-eq["Z0"][1]; _S=eq["S0"]
print(f"  pair axis {np.degrees(np.arctan2(_z[1],_z[0])):.1f} deg, half-length {np.linalg.norm(_z)/2:.2f}, E = {0.5*np.sum(_S*(ns['D'].Jm@_S))+0.5*kap*eq['dP']**2:.5f}")
D,GX,Gv,c=ns["D"],ns["GX"],ns["Gv"],ns["c"]; S0,X0,Z0=eq["S0"],eq["X0"],eq["Z0"]
rho=g*(1-c*c)/np.sqrt(3); rho_B=np.sqrt(np.sqrt(3)/2*c*(c+g)/np.sqrt(3)); RD=k*R-1.5; Kbd=32*np.pi*rho_B*R*R/RD**4
xi=0.5*np.sqrt(g/(2*g-1)); u0=2*np.pi*rho/R**2; J=np.array([[0,-1.],[1,0]])
def london(q):
    X,z1,z2=q[0:2],q[2:4],q[4:6]
    return 2*np.pi*rho*(np.log(np.sum((z1-X)**2)+R*R)+np.log(np.sum((z2-X)**2)+R*R))-2*np.pi*rho*np.log(np.linalg.norm(z1-z2))
q0=np.concatenate([X0,Z0[0],Z0[1]]); h=1e-3; I6=np.eye(6)
HL=np.array([[(london(q0+h*I6[i]+h*I6[j])-london(q0+h*I6[i]-h*I6[j])-london(q0-h*I6[i]+h*I6[j])+london(q0-h*I6[i]-h*I6[j]))/(4*h*h)
              for j in range(6)] for i in range(6)])
def three(Kw):
    K=HL+Kw*np.diag([0,0,1,1,1,1.]); K[0:2,0:2]+=Kbd*np.eye(2); Gam=np.zeros((6,6))
    for i,gi in enumerate([GX,Gv,Gv]): Gam[2*i:2*i+2,2*i:2*i+2]=gi*J
    w,v=eig(K,1j*Gam); out=[]
    for kk in range(6):
        if np.isfinite(w[kk]) and w[kk].real>1e-9 and abs(w[kk].imag)<1e-6*w[kk].real:
            X=v[0:2,kk]; Z=0.5*(v[2:4,kk]+v[4:6,kk]); dd=0.5*(v[2:4,kk]-v[4:6,kk])
            out.append((w[kk].real,rat(Z,X).real if np.linalg.norm(X)>1e-9 else np.nan,np.linalg.norm(dd)/np.linalg.norm(v[:,kk])))
    return sorted(out)
def common(Kw):
    """the common mode of the model: the lowest mode with no differential share and the zeros moving with X (s > 0)"""
    m=[(w_,s) for w_,s,dd in three(Kw) if dd<0.5 and s>0]; return m[0] if m else (np.nan,np.nan)
rz=[np.linalg.norm(z-X0) for z in Z0]
print(f"g={g} R={R} Rd={k}R  xi_e={xi:.3f} rho_n={rho:.4f} 2 pi rho_n/R^2={u0:.5f} G_X={GX:.4f} G_v={Gv:.4f} K_bd={Kbd:.2e}  "
      f"zeros at {rz[0]:.2f}, {rz[1]:.2f} (rho* {R/np.sqrt(3):.2f})")
ms=slow_modes(D.Jm,S0,eq["idx"],nm,H0=eq["H0"],onz=eq["onz"],kap=kap,pz=eq["pz"],w0=w0)
rows=[]
for om,dS in ms:
    m=measure(ns,eq,fr,dS); X=m["X"]; rows.append((om,m))
    print(f"  w {om:.5f} {'CCW' if sense(X)>0 else 'CW '} |X| {np.linalg.norm(X):.3f} |Z| {np.linalg.norm(m['Z']):.3f} |da| {np.linalg.norm(m['da']):.3f}"
          f"  dZ/dX {rat(m['Z'],X).real:+.3f}  (amp {rat(m['Za'],X).real:+.3f})  res {m['res']:.2f}")
if mode=="scan":
    cand=[(om,m) for om,m in rows if sense(m["X"])>0 and np.linalg.norm(m["X"])>0.1]
    om,m=max(cand,key=lambda t: np.linalg.norm(t[1]["X"])); s=rat(m["Z"],m["X"]).real   # largest skyrmion motion
    # (near g = 0.58-0.59 the common mode crosses the disk type-B gyration ~0.002 and the two share the motion)
    grid=np.concatenate([[0],np.geomspace(1e-6,0.2,400)]); cw=np.array([common(x) for x in grid])
    def inv(col,val):
        f=cw[:,col]-val; ok=np.isfinite(f); g_,f_=grid[ok],f[ok]; j=np.where(np.sign(f_[:-1])!=np.sign(f_[1:]))[0]
        if not len(j): return np.nan
        try: return brentq(lambda x: common(x)[col]-val,g_[j[0]],g_[j[0]+1])
        except ValueError: return g_[j[0]]+(g_[j[0]+1]-g_[j[0]])*f_[j[0]]/(f_[j[0]]-f_[j[0]+1])     # model mode lost in between
    Ks=inv(1,s); Kom=inv(0,om)
    print(f"  common mode: w {om:.5f}, share dZ/dX {s:+.3f};  model: K_w=0 -> {cw[0,0]:.5f}, {cw[0,1]:+.3f};  K_w -> inf -> "
          f"{cw[-1,0]:.5f}, {cw[-1,1]:+.3f}")
    print(f"RESULT g={g} R={R} xi_e={xi:.3f} w_c={om:.5f} s={s:+.3f} K_w(share)={Ks:.5f} K_w(freq)={Kom:.5f} "
          f"lambda(share)={Ks/u0:.3f} lambda(freq)={Kom/u0:.3f} rho_n={rho:.5f}")
