"""Pair angle alpha against the canting phase beta held at the edge: is the pair-orientation energy a function of alpha - beta?
Combined symmetry (space rotation about X x spin rotation about z) maps (alpha, beta) -> (alpha + t, beta + t), with the BP n texture
and the disk unchanged.  So in the continuum E(alpha, beta) = f(alpha - beta), and a free edge phase (ring A) leaves
min_beta f = const: no pair-orientation stiffness.  The lattice breaks the combined rotation; pair_angle_image.py found the
landscape independent of the lattice registry, which points to the held edge.
Start for (alpha, beta): the combined-symmetry image of the free equilibrium S0 rotated by alpha (pair at alpha, interior canting
turned by alpha), then the canting of every B, C site turned about its local n by beta - alpha, so the far interior matches an
edge ring whose canting is S0's turned by beta.  The zeros are held by the smooth Gaussian field of pair_angle_image.py
(PAI_SOFT "h0,w", default 0.3,1.0); E is given without the field term, against the measured pair angle.
ring "all": the edge ring (r > Rd - 2) is held at S0 with its canting turned by beta.  ring "A": only its A spins are held, the
canting is free; beta is then only the starting phase, and the phase reached is measured.
Printed per point: alpha, beta, E - E_free, measured alpha, phase reached near the edge (B sites, Rd-8 < r < Rd-3) and inside
(3R < r < 3.5R), each relative to S0 (circular mean of the angle about n).
environment: PAS_OFF lattice offset (default 0.31,0.17), PAS_GTOL (default 1e-8), PEP_FREEZE_A=1 (A spins held at the exact BP texture), PEP_RHO0 (initial pair half-length), PEP_ALPHAS, PEP_BETAS (deg lists; "follow": beta = alpha; "x4": beta = 4 alpha), PAI_SOFT
usage: python3 pair_edge_phase.py g R [Rd/R=5] [ring=all]"""
import numpy as np, sys, os
from scipy.optimize import minimize
from scipy.interpolate import LinearNDInterpolator
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.; ring=sys.argv[4] if len(sys.argv)>4 else "all"
kap=0.005
OFF=tuple(float(x) for x in os.environ.get("PAS_OFF","0.31,0.17").split(",")); GTOL=float(os.environ.get("PAS_GTOL","1e-8"))
AL=[float(a) for a in os.environ.get("PEP_ALPHAS","0,15,30,45,60,75,90").split(",")]
_be=os.environ.get("PEP_BETAS","0,30,60,90"); FOLLOW=_be=="follow"; X4=_be=="x4"; BE=[None] if (FOLLOW or X4) else [float(a) for a in _be.split(",")]
H0S,WS=[float(x) for x in os.environ.get("PAI_SOFT","0.3,1.0").split(",")]
ns=setup(g,R,k,kap,off=OFF); RHO0=float(os.environ.get("PEP_RHO0","0")) or None
eq=equilibrium(ns,ring=ring,axis=np.radians(20.),rho0=RHO0)
D,A,BC=ns["D"],ns["A"],ns["BC"]; S0,X0,Z0,idx=eq["S0"],eq["X0"],eq["Z0"],eq["idx"]
FREEZE=os.environ.get("PEP_FREEZE_A","0")=="1"      # hold every A spin at the exact BP texture (n cannot deform); B, C relax
if FREEZE:
    S0=S0.copy(); S0[A]=-bp(D.pos,R)[A]; idx=idx[~A[idx]]
w_=lambda Az: ((1+Az)/2)**2; Phi0=w_(S0[A,2]).sum()-eq["dP"]*(0 if FREEZE else 1)
fixed=np.setdiff1d(np.arange(D.N),idx)
def energy(St):
    dP=w_(St[A,2]).sum()-Phi0; return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2
def relax(Sinit,he=None):
    St=Sinit.copy()
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=D.Jm@St; dP=w_(St[A,2]).sum()-Phi0
        H[A,2]+=kap*dP*(1+St[A,2])/2; E=0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2
        if he is not None: E-=np.sum(he[idx]*St[idx]); H=H-he
        Hf=H[idx]; return E,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,St[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=100000,maxfun=200000,gtol=GTOL,ftol=1e-17,maxcor=40))
    St[idx]=unit(r.x.reshape(-1,3)); return energy(St),St
def turn_canting(S,t,sites):
    """turn the canting of the B, C sites in `sites` about their local n by t (rad)"""
    S=S.copy(); n=D.local_n(S); m=np.zeros(D.N,bool); m[sites]=True; m&=BC
    par=np.sum(S[m]*n[m],1)[:,None]*n[m]; tp=S[m]-par
    S[m]=unit(par+np.cos(t)*tp+np.sin(t)*np.cross(n[m],tp)); return S
interp={s:[LinearNDInterpolator(D.pos[D.sub==s],S0[D.sub==s,c]) for c in range(3)] for s in (0,1,2)}
def image(dphi):
    c,s=np.cos(dphi),np.sin(dphi); d=D.pos-X0; P=np.stack([c*d[:,0]+s*d[:,1],-s*d[:,0]+c*d[:,1]],1)+X0
    S=S0.copy()
    for sl in (0,1,2):
        m=D.sub==sl; V=np.stack([interp[sl][j](P[m]) for j in range(3)],1); ok=np.isfinite(V).all(1)
        Vm=S0[m].copy(); Vm[ok]=V[ok]; S[m]=Vm
    S=unit(S)@np.array([[c,-s,0],[s,c,0],[0,0,1.]]).T; S[fixed]=S0[fixed]
    if FREEZE: S[A]=S0[A]
    return S
def soft_field(zs,Sref):
    nl=D.local_n(Sref); amp=np.zeros(D.N)
    for z in zs: amp+=H0S*np.exp(-np.sum((D.pos-z)**2,1)/WS**2)
    amp[A]=0.; return amp[:,None]*nl
rr=np.hypot(*(D.pos-X0).T); Rd=k*R; n0=D.local_n(S0); t0=S0-np.sum(S0*n0,1)[:,None]*n0
def phase(St,lo,hi):
    m=(D.sub==1)&(rr>lo)&(rr<hi); n=D.local_n(St)[m]; t=St[m]-np.sum(St[m]*n,1)[:,None]*n
    a=np.arctan2(np.sum(n*np.cross(t0[m],t),1),np.sum(t0[m]*t,1)); return np.degrees(np.angle(np.exp(1j*a).mean()))
Efree,Sf=relax(S0)
if FREEZE: S0=Sf; n0=D.local_n(S0); t0=S0-np.sum(S0*n0,1)[:,None]*n0; interp={s_:[LinearNDInterpolator(D.pos[D.sub==s_],S0[D.sub==s_,c_]) for c_ in range(3)] for s_ in (0,1,2)}
zc=0.5*(Z0[0]-Z0[1]); rp=np.linalg.norm(zc); phi0=np.arctan2(zc[1],zc[0])
print(f"g={g} R={R} Rd={k}R ring={ring} offset {OFF}: free equilibrium E = {Efree:.6f}; pair half-length {rp:.2f}, axis {np.degrees(phi0):.1f} deg;"
      f" soft pins h0={H0S}, w={WS}; gtol {GTOL}")
print("  alpha  beta   E-E_free   alpha_meas  edge_phase  inner_phase  half-length")
for b in BE:
    for a in AL:
        if X4: b=4*a                                                # beta = 4 alpha: the minimum of the cubic term A cos(psi - 4 alpha) if psi = 0 is its minimum at alpha = 0
        if FOLLOW: b=a                                              # beta = alpha: the pure combined-symmetry image
        ta,tb=np.radians(a),np.radians(b); z=X0+rp*np.array([np.cos(phi0+ta),np.sin(phi0+ta)])
        S=image(ta); S=turn_canting(S,tb-ta,idx); S=turn_canting(S,tb,fixed)
        Ei,St=relax(S,soft_field([z,2*X0-z],S))
        Zm=ns["zeros_amp"](St,[z,2*X0-z])
        for _ in range(3): Zm=ns["zeros_amp"](St,list(Zm))
        zc_=0.5*(Zm[0]-Zm[1]); am=(np.degrees(np.arctan2(zc_[1],zc_[0])-phi0)+90)%180-90; am=am+180*round((a-am)/180)
        print(f"  {a:5.1f} {b:5.1f}  {Ei-Efree:+.5f}   {am:7.2f}    {phase(St,Rd-8,Rd-3):7.2f}     {phase(St,3*R,3.5*R):7.2f}     {np.linalg.norm(zc_):.3f}",flush=True)
