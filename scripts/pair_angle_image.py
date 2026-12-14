"""Is the pair-angle stiffness a property of the energy landscape, or of the state the relaxation starts from?
pair_angle_static.py relaxes, for each pinned angle, from the equilibrium S0 (pair at 0).  To reach the pinned angle the
relaxation must turn the pair through the canting texture; whatever it cannot turn (the far canting phase, the n texture around
the cores) is left twisted.  Here the start is instead the combined-symmetry image of S0: S0 rotated in space by dphi about X0
and in spin space by dphi about z (fields interpolated within each sublattice), which in the continuum is the equilibrium itself
with the pair at dphi.  With the canting free at the edge ring (ring A; the ring's A spins stay as in S0: the BP tail is invariant
under the combined rotation), the continuum gives E(dphi) = E(0); what is left is the lattice.
Printed for each dphi: E from the image start and, for comparison, from S0 (both pinned the same way).
usage: python3 pair_angle_image.py g R [Rd/R=5] [ring=A] [angles, deg ...]"""
import numpy as np, sys, os
from scipy.optimize import minimize
from scipy.interpolate import LinearNDInterpolator
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.; ring=sys.argv[4] if len(sys.argv)>4 else "A"
angs=[float(a) for a in sys.argv[5:]] or [15.,30.,45.,60.,90.]; kap=0.005
OFF=tuple(float(x) for x in os.environ.get("PAS_OFF","0.31,0.17").split(",")); GTOL=float(os.environ.get("PAS_GTOL","1e-7"))
ns=setup(g,R,k,kap,off=OFF); eq=equilibrium(ns,ring=ring); D,A,BC=ns["D"],ns["A"],ns["BC"]; S0,X0,Z0,idx=eq["S0"],eq["X0"],eq["Z0"],eq["idx"]
w_=lambda Az: ((1+Az)/2)**2; Phi0=w_(S0[A,2]).sum()-eq["dP"]
def relax(pins,Sinit):
    S=Sinit.copy(); nl=D.local_n(S); S[pins]=nl[pins]; fr=np.setdiff1d(idx,pins); St=S.copy()
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[fr]=u; H=D.Jm@St; dP=w_(St[A,2]).sum()-Phi0
        H[A,2]+=kap*dP*(1+St[A,2])/2; Hf=H[fr]
        return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,S[fr].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=60000,maxfun=120000,gtol=GTOL,ftol=1e-16,maxcor=40))
    St[fr]=unit(r.x.reshape(-1,3)); return r.fun,St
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
for a in [0.]+angs:
    t=np.radians(a); z=X0+rp*np.array([np.cos(phi0+t),np.sin(phi0+t)]); pins=D.pins([complex(*z),complex(*(2*X0-z))])
    Ei=relax(pins,image(t))[0]; Es=relax(pins,S0)[0]
    print(f"  {a:5.1f}  {Ei-Efree:+.5f}   {Es-Efree:+.5f}")
