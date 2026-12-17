"""What holds the differential mode (zeta_1 - zeta_2, skyrmion at rest)?  Radial and tangential stiffness from its orbit.
In the differential mode d = (dzeta_1 - dzeta_2)/2 the pair breathes (d along the pair axis) and rotates about X (d across it).
For a gyro 2 G_v on the two-zero coordinate with E = (1/2) 2 (K_r d_r^2 + K_t d_t^2):
    w = sqrt(K_r K_t)/G_v,   |d_r|/|d_t| = sqrt(K_t/K_r)   ->   K_r = w G_v |d_t|/|d_r|,  K_t = w G_v |d_r|/|d_t|.
The orbit is read from the far field: after the skyrmion's own field is removed (free3_common), F' = -sum_i 1/(w - zeta_i) has
1/w^3 coefficient a_{-3} = -sum zeta_i^2, so dQ = d(zeta_1^2 + zeta_2^2) = 2 (zeta_1 - zeta_2) d and d e^{-i phi0} = dQ e^{-i phi0}/(2(zeta_1 - zeta_2)).
(Cross-check: the amplitude centroids of the two zeros.)
Expectation [symmetry]: any energy invariant under rotations about X -- London, a central core correction U(|zeta - X|) that holds
the zeros off rho*, the pair term -- leaves the pair rotation a zero mode once the zeros are in equilibrium (the tangential London
term F/rho is cancelled by U'/rho).  So K_t needs something that breaks that rotation: the translation wells of the zeros
(K_w, common mode) give K_t ~ K_w; the lattice alone gives only cos 6 phi; a reference direction held by the fixed edge (the
far-field canting phase relative to the skyrmion's helicity) gives cos 2 phi.  See pair_angle_static.py, pair_phase_lock.py.
London references (X fixed, at the actual positions): breathing K_r^L and tangential K_t^L (= F_rad/rho, non-zero only because
London alone does not hold the zeros where they sit).
environment: PO_OFF lattice offset (default 0.31,0.17; 0,0 puts the skyrmion centre on an A site), PO_AXIS initial pair axis in deg
usage: python3 pair_orientation.py g R [Rd/R=8] [nmodes=10] [w0=0] [ring: all | A (canting free at the edge)]"""
import numpy as np, sys, os
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 8.
nm=int(sys.argv[4]) if len(sys.argv)>4 else 10; w0=float(sys.argv[5]) if len(sys.argv)>5 else 0.; kap=0.005
ring=sys.argv[6] if len(sys.argv)>6 else "all"
OFF=tuple(float(x) for x in os.environ.get("PO_OFF","0.31,0.17").split(",")); AX=np.radians(float(os.environ.get("PO_AXIS","0")))
ns=setup(g,R,k,kap,off=OFF); eq=equilibrium(ns,ring=ring,axis=AX); fr=frame(ns,eq)
D,Gv,c=ns["D"],ns["Gv"],ns["c"]; S0,X0,Z0=eq["S0"],eq["X0"],eq["Z0"]; rho=g*(1-c*c)/np.sqrt(3)
MS=ns["MS"]; w=fr["w"]; sel=fr["sel"]
def laurent(dU,dWs):
    W=1j*np.conj(dU[sel])-dWs; M=np.stack([w[sel]**m for m in MS],1); return np.linalg.lstsq(M,W,rcond=None)[0]
z1=(Z0[0]-X0)@np.array([1,1j]); z2=(Z0[1]-X0)@np.array([1,1j]); u=(z1-z2)/abs(z1-z2); rp=abs(z1-z2)/2
# London references (X fixed): per-zero Hessian of 2 pi rho ln(|z - X|^2 + R^2) - (pair term, differential)
def Ed(dr,dt):
    a=z1+(dr+1j*dt)*u; b=z2-(dr+1j*dt)*u
    return 2*np.pi*rho*(np.log(abs(a)**2+R*R)+np.log(abs(b)**2+R*R))-2*np.pi*rho*np.log(abs(a-b))
h=1e-3; KrL=(Ed(h,0)-2*Ed(0,0)+Ed(-h,0))/h**2/2; KtL=(Ed(0,h)-2*Ed(0,0)+Ed(0,-h))/h**2/2
Frad=-(Ed(h,0)-Ed(-h,0))/(2*h)/2
print(f"g={g} R={R} Rd={k}R  xi_e={0.5*np.sqrt(g/(2*g-1)):.3f} rho_n={rho:.4f} G_v={Gv:.4f}  pair half-length {rp:.2f} (rho* {R/np.sqrt(3):.2f}), "
      f"axis {np.degrees(np.angle(u)):.1f} deg;  London (X fixed): K_r^L = {KrL:+.5f}, K_t^L = {KtL:+.5f}, radial force per zero {Frad:+.5f}")
ms=slow_modes(D.Jm,S0,eq["idx"],nm,H0=eq["H0"],onz=eq["onz"],kap=kap,pz=eq["pz"],w0=w0)
res=[]
for om,dS in ms:
    m=measure(ns,eq,fr,dS); res.append((om,m,dS))
om,m,dS=max(res,key=lambda t: np.linalg.norm(t[1]["da"]))
sc=0.01/np.abs(dS).max(); part={}
for lab,dd in (("re",np.real(dS)),("im",np.imag(dS))):
    Sp=unit(S0+sc*dd); Sm=unit(S0-sc*dd)
    db=(ns["flux"](Sp)-ns["flux"](Sm))/(2*sc); dU=(ns["cov_grad"](Sp)-ns["cov_grad"](Sm))/(2*sc)
    a=laurent(dU,ns["sky_field"](db,w,sel,fr["cen"],fr["btot"],1))
    dQ=-a[list(MS).index(-3)]; part[lab]=dQ/(2*(z1-z2))*np.conj(u)              # d in the pair frame: real = radial, imag = tangential
cr=part["re"].real+1j*part["im"].real; ct=part["re"].imag+1j*part["im"].imag
dam=m["da"]; dar=(dam[0]*u.real+dam[1]*u.imag); dat=(-dam[0]*u.imag+dam[1]*u.real)    # amplitude-centroid check, pair frame
for lab,(r_,t_) in (("far field",(cr,ct)),("amplitude",(dar,dat))):
    q=abs(r_)/abs(t_); Kr=om*Gv/q; Kt=om*Gv*q
    sense_=np.sign(np.imag(np.conj(r_)*t_))
    print(f"  differential mode w {om:.5f} [{lab:9s}]: |d_r|/|d_t| = {q:.3f}  ->  K_r = {Kr:.5f}, K_t = {Kt:.5f}   (orbit {'CCW' if sense_<0 else 'CW'})")
print(f"RESULT g={g} R={R} Rd={k:g} ring={ring} w_d={om:.5f} q_ff={abs(cr)/abs(ct):.4f} Kr_ff={om*Gv*abs(ct)/abs(cr):.5f} Kt_ff={om*Gv*abs(cr)/abs(ct):.5f} "
      f"q_amp={abs(dar)/abs(dat):.4f} Kr_amp={om*Gv*abs(dat)/abs(dar):.5f} Kt_amp={om*Gv*abs(dar)/abs(dat):.5f} KrL={KrL:.5f} KtL={KtL:.5f} "
      f"Frad={Frad:.5f} rp={rp:.3f} rho_n={rho:.5f} Gv={Gv:.4f} axis={np.degrees(np.angle(u)):.1f}")
