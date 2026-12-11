"""Far-field (phase-dipole) locator of the canting zeros; static calibration and the free three-body modes.
Canting field: e = unit(S - (S.n)n) on B sites, minus that on C sites (n = local_n).  Covariant phase difference on a B-C bond
    theta_ij = atan2(nbar.(e_i x e_j), e_i.e_j)        (gauge invariant: no frame on the sphere is needed)
and the covariant gradient u at each B or C site from its three B-C bonds (least squares, = (2/3) sum d theta).
London: u = z x grad Psi, del^2 Psi = -(sources): +s0 2 pi at each zero, -s0 times the skyrmion flux (total -s0 4 pi).
Outside all cores Psi = Re F(w) + charge log, F' = i conj(U) (U = u_x + i u_y) is analytic, and its 1/w^2 coefficient is
    a_{-2} = -s0 P,   P = sum_i zeta_i - 2 X = 2 (Z - X)      (Z: mean zero position, X: flux centre of the skyrmion).
The skyrmion is not a point: its flux b (solid angle of n on the A-sublattice triangles) is spread over r ~ R with a 1/r^4
tail, and in a mode it need not shift rigidly.  So its field is subtracted exactly: a source of charge c (zero = +1) at w_j adds
-s0 c/(w - w_j) to F', and the skyrmion carries c_j = -2 b_j/sum b; the change dW_sky = (2 s0/sum b) sum_j db_j/(w - w_j) is
removed, leaving only the zeros, whose 1/w^2 coefficient is a_{-2} = -2 s0 dZ.  The skyrmion coordinate is the flux centre
X = sum w_j b_j/sum b_j (the coordinate conjugate to G_X).  Edge images enter as the regular part sum_{m>=0} a_m w^m.
Fit: annulus r1 < |w| < r2 around the equilibrium core, Laurent powers m = -5..3.
(A rigid-shift correction is not enough: for Belavin-Polyakov the e^{-2i phi} part of the shifted tail is q - r q'/2 = q^2, twice
the naive deficit, plus an e^{0} part q'/2r.)
Other skyrmion coordinates printed for comparison: Xt, the A-sublattice change fitted within r < 2.5 R to -dX . grad S_A0 +
beta x S_A0 (translation + uniform spin rotation), and the A_z centroid (lattice 'centre').  They disagree in the relative-type
modes (the core deforms, and a nonuniform type-B rotation moves the whole-disk flux centre too: continuum check, J0 envelope
5.1 per unit beta, uniform rotation 0), so ratios are quoted against the flux centre and, in three_body_wells.py, compared
with a model that computes the same observable.
Calibration (calib, g = 0.60, R = 11, Rd = 5R, annuli 2R-3.5R, 3R-3.5R, 2R-2.5R agree to 1%): shifting everything by a
sublattice-preserving lattice vector gives dZ/d = 1.03; the pinned zeros alone 0.92-0.98 and the core alone 0.07-0.11 (the
far-field centres of pinned zeros follow the core by u = the pinned-core compliance; the two add to 1.03).
Modes: these are linear, so the complex amplitude (x, y components) of each coordinate is read from Re dS and Im dS.
usage: python3 phase_dipole.py calib g R [Rd/R=5]          static check, A = -n_BP(r - X) imposed, zeros hard-pinned
       python3 phase_dipole.py modes g R [Rd/R=8] [kappa=0.005] [nmodes=8]   free three-body modes"""
import numpy as np, sys
from free3_common import *
mode=sys.argv[1]; g,R=float(sys.argv[2]),float(sys.argv[3])
k=float(sys.argv[4]) if len(sys.argv)>4 else (5. if mode=="calib" else 8.)
kap=float(sys.argv[5]) if len(sys.argv)>5 else 0.005; nm=int(sys.argv[6]) if len(sys.argv)>6 else 8
ns=setup(g,R,k,kap); globals().update(ns)
if mode=="calib":
    # A = -n_BP(r - X) imposed, B and C sites nearest the two zero positions set along n and frozen; the rest of B, C relaxes
    # with a free edge.  Shifts by sublattice-preserving lattice vectors d (same pin environment), of the zeros (both), the core,
    # or everything.  Expected dZ = d for the zeros (up to the core compliance of the pinned zeros: dZ/d = 1 - u along d),
    # 0 for the core alone (u along d: the far-field centres of the pinned zeros follow the core by u), d for everything.
    def state(X,zs):
        pin=D.pins(zs); S=D.ansatz(R,zs,X); n=bp(D.pos,R,X); S[A]=-n[A]; S[pin]=n[pin]
        free=BC.copy(); free[pin]=False; S,res=D.relax(S,free,gtol=1e-10,maxit=200000); return S,res
    O=np.array([0.,0.]); z0=[rs+0j,-rs+0j]; S0,res0=state(O,z0); b0=flux(S0); btot=b0.sum()
    U0=cov_grad(S0); w=(D.pos[gs]-O)@np.array([1,1j]); cen=cenA-(O[0]+1j*O[1])
    print(f"calib g={g} R={R} Rd={k}R: relax residual {res0:.1e}; A-flux inside the disk {btot/np.pi:.3f} pi;  zeros pinned at the "
          f"B/C sites nearest +-rho* = +-{rs:.2f}")
    states={}
    for lab,dx,dz in (("zeros",0,1),("core",1,0),("both",1,1)):
        for dd in (1.5+0.5j*np.sqrt(3),-1.5+0.5j*np.sqrt(3),1j*np.sqrt(3)):
            S1,_=state((dx*dd.real,dx*dd.imag),[z+dz*dd for z in z0]); states[lab,dd]=(S1,dx,dz)
    for r1,r2 in ((2.,0.7*k),(3.,0.7*k),(2.,0.5*k)):
        sel=(np.abs(w)>r1*R)&(np.abs(w)<r2*R)
        print(f" annulus {r1:.1f}R..{r2:.2f}R ({sel.sum()} sites)")
        for (lab,dd),(S1,dx,dz) in states.items():
            db=flux(S1)-b0; dX=(cen@db)/btot; dU=cov_grad(S1)-U0
            dZ,res=dipole(dU,w,sel,sky_field(db,w,sel,cen,btot,1),1)
            print(f"   shift {lab:5s} by {pfx(dd)}: flux centre dX = {pfx(dX)} (imposed {pfx(dx*dd)});  dipole dZ = {pfx(dZ)} "
                  f"(pins moved {pfx(dz*dd)});  dZ.d/|d|^2 = {np.real(dZ*np.conj(dd))/abs(dd)**2:+.3f}  residual {res:.3f}")
    sys.exit()

eq=equilibrium(ns); globals().update(eq)
fr=frame(ns,eq); btot=fr["btot"]
rz=[np.hypot(*(z-X0)) for z in Z0]; ratio_th=GX/(2*Gv)
print(f"modes g={g} R={R} Rd={k}R free zeros: X0=({X0[0]:.2f},{X0[1]:.2f}) zeros at {rz[0]:.2f}, {rz[1]:.2f} (rho* {rs:.2f}); "
      f"A-flux {btot/np.pi:.3f} pi; G_X={GX:.4f} G_v={Gv:.4f}; sum rule dZ/dX = -G_X/2G_v = {-ratio_th:.2f}")
print("  X: flux centre; Xt: A-template (r < 2.5R); XAz: A_z centroid; Z: dipole (annulus 2R..0.7Rd; [3R..]); Za: amplitude centroid")
print("  omega     sense |dX|   |Xt|/|dX| |XAz|/|dX| R|b|/2  |dZ|   dZ/dX         [3R]          Za/dX         Xt/dX   diff  res  (G_X dX + 2 G_v dZ)/(G_X|dX|)")
cs=lambda z: f"{z.real:+6.2f}{z.imag:+5.2f}i"
for om,dS in slow_modes(D.Jm,S0,idx,nm,H0=H0,onz=onz,kap=kap,pz=pz):
    m=measure(ns,eq,fr,dS); cX=m["X"]; nX=np.linalg.norm(cX); sX="CCW" if sense(cX)>0 else "CW"
    mom=np.linalg.norm(GX*cX+2*Gv*m["Z"])/(GX*nX+1e-30)
    print(f"  {om:.5f}  {sX:4s} {nX:6.3f}  {np.linalg.norm(m['Xt'])/nX:6.2f}   {np.linalg.norm(m['XA'])/nX:6.2f}   {R*np.linalg.norm(m['b'][:2])/2:6.3f}  "
          f"{np.linalg.norm(m['Z']):6.3f}  {cs(rat(m['Z'],cX))}  [{cs(rat(m['Z3'],cX))}]  {cs(rat(m['Za'],cX))}  {cs(rat(m['Xt'],cX))} "
          f"{np.linalg.norm(m['da']):5.3f} {m['res']:.3f}  {mom:.3f}")
