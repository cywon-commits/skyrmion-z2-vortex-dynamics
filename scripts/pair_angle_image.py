"""Is the pair-angle stiffness a property of the energy landscape, or of the state the relaxation starts from?
pair_angle_static.py relaxes, for each pinned angle, from the equilibrium S0 (pair at 0).  To reach the pinned angle the
relaxation must turn the pair through the canting texture; whatever it cannot turn (the far canting phase, the n texture around
the cores) is left twisted.  Here the start is instead the combined-symmetry image of S0: S0 rotated in space by dphi about X0
and in spin space by dphi about z (fields interpolated within each sublattice), which in the continuum is the equilibrium itself
with the pair at dphi.  With the canting free at the edge ring (ring A; the ring's A spins stay as in S0: the BP tail is invariant
under the combined rotation), the continuum gives E(dphi) = E(0); what is left is the lattice.
Printed for each dphi: E from the image start and, for comparison, from S0 (both pinned the same way).
environment: PAS_OFF (lattice offset), PAS_GTOL, PAI_AXES (comma list of initial pair axes in deg; the lowest-energy relaxed
state is used), PAI_IMAGE_ONLY=1 (skip the S0 starts), PAI_SOFT="h0,w" (hold the zeros by a smooth Gaussian field along n on B, C sites
instead of the hard site pins; E is then given without the field term, against the measured pair angle).  Over a half turn the harmonics |U_m| of the image-start E are printed.
usage: python3 pair_angle_image.py g R [Rd/R=5] [ring=A] [angles, deg ...]"""
import numpy as np, sys, os
from scipy.optimize import minimize
from scipy.interpolate import LinearNDInterpolator
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.; ring=sys.argv[4] if len(sys.argv)>4 else "A"
angs=[float(a) for a in sys.argv[5:]] or [15.,30.,45.,60.,90.]; kap=0.005
OFF=tuple(float(x) for x in os.environ.get("PAS_OFF","0.31,0.17").split(",")); GTOL=float(os.environ.get("PAS_GTOL","1e-7"))
AXES=[float(a) for a in os.environ.get("PAI_AXES","0").split(",")]; IMAGE_ONLY=os.environ.get("PAI_IMAGE_ONLY","0")=="1"
ns=setup(g,R,k,kap,off=OFF)
eqs=[(a,equilibrium(ns,ring=ring,axis=np.radians(a))) for a in AXES]           # several starts: keep the lowest-energy state
def etot(eq_):
    S=eq_["S0"]; return 0.5*np.sum(S*(ns["D"].Jm@S))+0.5*kap*eq_["dP"]**2
for a,e_ in eqs: print(f"  start axis {a:5.1f} deg: E = {etot(e_):.6f}")
eq=min(eqs,key=lambda t: etot(t[1]))[1]; D,A,BC=ns["D"],ns["A"],ns["BC"]; S0,X0,Z0,idx=eq["S0"],eq["X0"],eq["Z0"],eq["idx"]
w_=lambda Az: ((1+Az)/2)**2; Phi0=w_(S0[A,2]).sum()-eq["dP"]
SOFT=os.environ.get("PAI_SOFT","")                       # "h0,w": smooth field along n instead of hard site pins
if SOFT: H0S,WS=[float(x) for x in SOFT.split(",")]
def relax(pins,Sinit,he=None):
    """pins: hard pins (B, C sites held along the local n).  he: instead, a field (N x 3) added to the energy as -sum he.S;
    returned energy is then the energy without the field term."""
    S=Sinit.copy(); nl=D.local_n(S); S[pins]=nl[pins]; fr=np.setdiff1d(idx,pins); St=S.copy()
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[fr]=u; H=D.Jm@St; dP=w_(St[A,2]).sum()-Phi0
        H[A,2]+=kap*dP*(1+St[A,2])/2
        E=0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2
        if he is not None: E-=np.sum(he[fr]*St[fr]); H=H-he
        Hf=H[fr]
        return E,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,S[fr].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=60000,maxfun=120000,gtol=GTOL,ftol=1e-16,maxcor=40))
    St[fr]=unit(r.x.reshape(-1,3)); dP=w_(St[A,2]).sum()-Phi0
    return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,St
def soft_field(zs,Sref):
    """h0 exp(-|r - z|^2/w^2) along the local n of Sref on B and C sites, one Gaussian per zero target z."""
    nl=D.local_n(Sref); amp=np.zeros(D.N)
    for z in zs: amp+=H0S*np.exp(-np.sum((D.pos-z)**2,1)/WS**2)
    amp[A]=0.; return amp[:,None]*nl
interp={s:[LinearNDInterpolator(D.pos[D.sub==s],S0[D.sub==s,c]) for c in range(3)] for s in (0,1,2)}
def image(dphi):
    c,s=np.cos(dphi),np.sin(dphi); d=D.pos-X0; P=np.stack([c*d[:,0]+s*d[:,1],-s*d[:,0]+c*d[:,1]],1)+X0   # R(-dphi)(r - X0) + X0
    S=S0.copy()
    for sl in (0,1,2):
        m=D.sub==sl; V=np.stack([interp[sl][j](P[m]) for j in range(3)],1); ok=np.isfinite(V).all(1)
        Vm=S0[m].copy(); Vm[ok]=V[ok]; S[m]=Vm
    S=unit(S)@np.array([[c,-s,0],[s,c,0],[0,0,1.]]).T
    fixed=np.setdiff1d(np.arange(D.N),idx); S[fixed]=S0[fixed]                                            # held ring as before
    return S
Efree=relax(np.array([],int),S0)[0]
zc=0.5*(Z0[0]-Z0[1]); rp=np.linalg.norm(zc); phi0=np.arctan2(zc[1],zc[0])
print(f"g={g} R={R} Rd={k}R ring={ring} offset {OFF}: free equilibrium E = {Efree:.6f}; pair half-length {rp:.2f}, axis {np.degrees(phi0):.1f} deg")
print("  dphi   E-E_free (start: rotated image)   E-E_free (start: S0)")
res=[]
if SOFT: print(f"  soft pins: h0 = {H0S}, w = {WS}; columns: dphi, E-E_free (field term removed), measured pair angle - axis, half-length")
for a in sorted(set([0.]+angs)):
    t=np.radians(a); z=X0+rp*np.array([np.cos(phi0+t),np.sin(phi0+t)])
    if SOFT:
        Sim=image(t); Ei,St=relax(np.array([],int),Sim,soft_field([z,2*X0-z],Sim))
        Zm=ns["zeros_amp"](St,[z,2*X0-z])
        for _ in range(3): Zm=ns["zeros_amp"](St,list(Zm))
        zc_=0.5*(Zm[0]-Zm[1]); am=(np.degrees(np.arctan2(zc_[1],zc_[0])-phi0)+90)%180-90; am=am+180*round((a-am)/180)
        res.append((am,Ei-Efree)); print(f"  {a:5.1f}  {Ei-Efree:+.5f}   {am:7.2f}   {np.linalg.norm(zc_):.3f}"); continue
    pins=D.pins([complex(*z),complex(*(2*X0-z))])
    Ei=relax(pins,image(t))[0]; Es=np.nan if IMAGE_ONLY else relax(pins,S0)[0]; res.append((a,Ei-Efree))
    print(f"  {a:5.1f}  {Ei-Efree:+.5f}   {Es-Efree:+.5f}")
d=np.radians([r[0] for r in res]); E=np.array([r[1] for r in res])
if np.ptp(d)>np.radians(140):
    ok=E<E.min()+0.08                                                              # drop failed relaxations (another state)
    ms_=[2,4,6,8][:max(1,(ok.sum()-1)//2)]
    Mh=np.stack([np.ones(ok.sum())]+[f(m*d[ok]) for m in ms_ for f in (np.cos,np.sin)],1); ch=np.linalg.lstsq(Mh,E[ok],rcond=None)[0]
    print(f"  harmonics (image start, {ok.sum()} of {len(E)} angles): "+", ".join(f"|U_{m}| = {np.hypot(ch[1+2*i],ch[2+2*i]):.4f}"
          for i,m in enumerate(ms_))+f";  residual rms {np.std(Mh@ch-E[ok]):.4f}")
    print(f"RESULT off={OFF} ring={ring} "+" ".join(f"U{m}={np.hypot(ch[1+2*i],ch[2+2*i]):.5f}" for i,m in enumerate(ms_))+f" rp={rp:.3f} axis={np.degrees(phi0):.1f}")
