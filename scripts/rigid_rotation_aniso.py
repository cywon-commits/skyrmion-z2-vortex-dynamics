"""Registry-averaged lattice orientation anisotropy of a rigidly rotated texture.
The relaxed equilibrium S0 is turned into a smooth continuum field: each sublattice field (A, B, C), each spin component, is
interpolated with a C1 Clough-Tocher interpolant about the skyrmion centre X0.  That field is then laid back on the lattice
rotated by alpha (combined: space by alpha about X0 and spin by alpha about z) and translated by a sub-cell shift delta, with
no relaxation, and the excess exchange energy is computed on the bonds inside r < Rd - 6 (relative to the bond values of the
uniform canted state, so the count of bonds at the cut does not matter).
In the continuum the combined rotation is exact; a Peierls (registry) term depends on delta and averages out over random
delta; what is left in the delta-average as a function of alpha is the registry-independent orientation anisotropy of the
lattice for this texture (no relaxation: an upper bound on what a relaxed texture keeps at fixed shape).
Printed: per alpha the mean and spread over delta, the harmonics of the mean, and the interpolation check (alpha = 0,
delta = 0 against S0 itself).
environment: PAS_OFF (default 0.31,0.17), RRA_SHIFTS (number of random shifts, default 12), RRA_ALPHAS (deg list)
usage: python3 rigid_rotation_aniso.py g R [Rd/R=5] [ring=A]"""
import numpy as np, sys, os
from scipy.interpolate import CloughTocher2DInterpolator
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.; ring=sys.argv[4] if len(sys.argv)>4 else "A"
OFF=tuple(float(x) for x in os.environ.get("PAS_OFF","0.31,0.17").split(","))
NS=int(os.environ.get("RRA_SHIFTS","12")); AL=[float(a) for a in os.environ.get("RRA_ALPHAS","0,15,30,45,60,75,90,105,120,135,150,165").split(",")]
ns=setup(g,R,k,0.005,off=OFF); eq=equilibrium(ns,ring=ring,axis=np.radians(20.))
D=ns["D"]; S0,X0=eq["S0"],eq["X0"]; c=1/(2*g); Rd=k*R
Jc=D.Jm.tocoo(); I,J,W=Jc.row,Jc.col,Jc.data
gsv=np.where((D.sub[I]!=0)&(D.sub[J]!=0),2*c*c-1,-c)                        # bond values of the uniform canted state
ip={s:CloughTocher2DInterpolator(D.pos[D.sub==s]-X0,S0[D.sub==s]) for s in (0,1,2)}
def excess(S,cen,rcut):
    inn=np.hypot(*(D.pos-cen).T)<rcut; m=inn[I]&inn[J]
    return 0.5*np.sum(W[m]*(np.sum(S[I[m]]*S[J[m]],1)-gsv[m]))
def laid(alpha,delta):
    ca,sa=np.cos(alpha),np.sin(alpha); d=D.pos-X0-delta
    q=np.stack([ca*d[:,0]+sa*d[:,1],-sa*d[:,0]+ca*d[:,1]],1)                # R(-alpha)(r - X0 - delta)
    S=np.full((D.N,3),np.nan)
    for s in (0,1,2):
        m=D.sub==s; S[m]=ip[s](q[m])
    S=unit(S)@np.array([[ca,-sa,0],[sa,ca,0],[0,0,1.]]).T; return S
rcut=Rd-6
e_s0=excess(S0,X0,rcut); e_i0=excess(laid(0.,np.zeros(2)),X0,rcut)
print(f"g={g} R={R} Rd={k}R ring={ring} offset {OFF}: xi_e={0.5*np.sqrt(g/(2*g-1)):.3f}, rho_n={g*(1-c*c)/np.sqrt(3):.4f}; "
      f"excess energy (r < {rcut:.0f}) of S0 {e_s0:.5f}, of the interpolated field laid back unrotated {e_i0:.5f} (interpolation error {e_i0-e_s0:+.5f})")
rng=np.random.default_rng(1); a1=np.array([1.,0.]); a2=np.array([0.5,np.sqrt(3)/2])
shifts=[u*a1+v*a2 for u,v in rng.random((NS,2))]
tab=np.array([[excess(laid(np.radians(a),dl),X0+dl,rcut) for dl in shifts] for a in AL])
print("  alpha   mean excess - mean(alpha=0)   spread over shifts (std)")
for a,row in zip(AL,tab): print(f"  {a:5.1f}   {row.mean()-tab[0].mean():+.5f}   {row.std():.5f}")
al=np.radians(AL); y=tab.mean(1); ms=[1,2,3,4,6]
M=np.stack([np.ones_like(al)]+[f(m*al) for m in ms for f in (np.cos,np.sin)],1); cf=np.linalg.lstsq(M,y,rcond=None)[0]
print("  harmonics of the shift-averaged excess: "+", ".join(f"|U_{m}| = {np.hypot(cf[1+2*i],cf[2+2*i]):.5f}" for i,m in enumerate(ms))
      +f"; residual {np.std(M@cf-y):.5f}; ptp {np.ptp(y):.5f}; mean spread over shifts {tab.std(1).mean():.5f}")
print(f"RESULT g={g} R={R} ptp_mean={np.ptp(y):.5f} spread={tab.std(1).mean():.5f} interp_err={e_i0-e_s0:+.5f}")
