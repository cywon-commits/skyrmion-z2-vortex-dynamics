"""The pair-orientation coupling as the shear of the n texture seen by the canting frame.
Gradient energy of the coplanar canted state (body frame n, e, nu = n x e; stiffnesses rho_e-axis, rho_nu = rho_e-axis + rho_n):
    E_n = (1/2) int [rho_e |d n|^2 + rho_n sum_a (e . d_a n)^2]   (+ the covariant London term (rho_n/2)(grad theta - A)^2)
With m = e + i nu,  sum_a (e . d_a n)^2 = (1/2)|d n|^2 + (1/2) Re sum_a (m . d_a n)^2, and in the tangent basis
    sum_a (m . d_a n)^2 = m^T G m = m^T (G - (1/2) tr G) m,   G_ij = sum_a (d_a n)_i (d_a n)_j   (m . m = 0),
so only the traceless part of the pulled-back metric (the shear of the map r -> n, zero for a conformal BP) couples to the frame.
A uniform turn beta of e about the local n (the far canting phase moved at fixed zeros -- the covariant London energy does not
change) gives
    U(beta) = const + (rho_n/4) Re[e^{-2 i beta} C],   C = int sum_a (m . d_a n)^2 d^2r,   U'' at the minimum = rho_n |C|.
By the combined symmetry (space rotation x spin rotation about z) the pair angle phi and the far phase enter as one combination,
so this is also E_phiphi.  The relaxed state should sit at the minimum: arg C = pi (in this convention).
Measured: E_phiphi = 0.12-0.16 = (3.6-4.7) rho_n at g = 0.53, R = 11 (pair_angle_static.py), so |C| should be ~3.7.
Lattice evaluation: at the A sites, n = -S_A, d_a n by least squares over the six A neighbours (distance sqrt3), the canting
vector t = sum(B neighbours) S_perp - sum(C neighbours) S_perp, e = t/|t|, local stiffness weight (|t|/t_far)^2 (rho_n ~ s^2, so the
zero cores weigh nothing); area A_c per A site.
Checks: (i) the exact lattice energy of the relaxed state with every canting vector turned by beta about its local n (rigid);
(ii) |C| along a radial scan of the pinned pair (does the coupling's minimum depth -rho_n |C|/4 push the zeros outward, against
the London pull?).
usage: python3 orientation_coupling.py g R [Rd/R=8] [radial]"""
import numpy as np, sys
from scipy.optimize import minimize
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 8.; radial="radial" in sys.argv; kap=0.005
ns=setup(g,R,k,kap); eq=equilibrium(ns); D,A,BC=ns["D"],ns["A"],ns["BC"]; S0,X0,Z0,idx=eq["S0"],eq["X0"],eq["Z0"],eq["idx"]
c=1/(2*g); rho=g*(1-c*c)/np.sqrt(3); Ac=3*np.sqrt(3)/2; Bs=D.sub==1; Cs=D.sub==2
offA=[(1,1),(2,-1),(1,-2),(-1,-1),(-2,1),(-1,2)]; nA=np.stack([D.look(*o) for o in offA],1)
nn=np.stack([D.look(*o) for o in [(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]],1)        # nearest neighbours
ia=np.where(A&(nA>=0).all(1)&(nn>=0).all(1))[0]
def fields(S):
    n=-S[ia]; d=D.pos[nA[ia]]-D.pos[ia][:,None,:]; dn=(-S[nA[ia]])-n[:,None,:]
    grad=np.einsum("mkd,mkc->mdc",d,dn)/9.                                             # d_a n (a = x, y), 3-vectors
    grad=grad-np.einsum("mdc,mc->md",grad,n)[...,None]*n[:,None,:]                     # tangent part
    nb=nn[ia]; Sn=S[nb]; sg=np.where(Bs[nb],1.,np.where(Cs[nb],-1.,0.))[...,None]
    perp=Sn-np.sum(Sn*n[:,None,:],-1)[...,None]*n[:,None,:]; t=np.sum(sg*perp,1)
    t=t-np.sum(t*n,1)[:,None]*n; tn=np.linalg.norm(t,axis=1); e=t/np.maximum(tn,1e-12)[:,None]; nu=np.cross(n,e)
    m=e+1j*nu; q=np.einsum("mc,mdc->md",m,grad)                                       # m . d_a n
    return np.sum(q**2,1), tn, np.sum(grad**2,(1,2))
def Cval(S,mask=None):
    dens,tn,g2=fields(S); r=np.hypot(*(D.pos[ia]-X0).T); tfar=np.median(tn[(r>2.5*R)&(r<0.7*k*R)])
    w=(tn/tfar)**2; mask=np.ones(len(ia),bool) if mask is None else mask
    return Ac*np.sum((w*dens)[mask]), Ac*np.sum(dens[mask]), Ac*np.sum(g2[mask])
r=np.hypot(*(D.pos[ia]-X0).T); dz=np.min(np.stack([np.hypot(*(D.pos[ia]-z).T) for z in Z0]),0)
Cw,C1,G2=Cval(S0)
print(f"g={g} R={R} Rd={k}R  rho_n={rho:.4f}; int |d n|^2 = {G2:.3f} (BP 8 pi = {8*np.pi:.3f} inside the infinite plane)")
print(f"  C (weighted by the local canting stiffness) = {Cw.real:+.3f}{Cw.imag:+.3f}i, |C| = {abs(Cw):.3f}, arg C = {np.degrees(np.angle(Cw)):+.1f} deg"
      f"  ->  rho_n |C| = {rho*abs(Cw):.4f} ({abs(Cw):.2f} rho_n)")
print(f"  C (unweighted)                              = {C1.real:+.3f}{C1.imag:+.3f}i, |C| = {abs(C1):.3f}")
for lab,msk in (("zero cores (within 3 of a zero)",dz<3),("skyrmion r < 1.5 R, outside cores",(r<1.5*R)&(dz>=3)),
                ("1.5 R < r < 3 R",(r>=1.5*R)&(r<3*R)),("r > 3 R",r>=3*R)):
    Cm=Cval(S0,msk)[0]; print(f"    part {lab:36s}: {Cm.real:+.3f}{Cm.imag:+.3f}i")
# (i) rigid lattice: every canting vector turned by beta about its local n (A unchanged)
nloc=D.local_n(S0)
def turned(beta):
    S=S0.copy(); t=S[BC]-np.sum(S[BC]*nloc[BC],1)[:,None]*nloc[BC]; par=S[BC]-t
    S[BC]=par+np.cos(beta)*t+np.sin(beta)*np.cross(nloc[BC],t); return S
bs=np.radians(np.arange(-30,31,5)); Eb=np.array([D.energy(turned(b)) for b in bs]); Eb-=Eb[len(bs)//2]
cf=np.linalg.lstsq(np.stack([np.ones_like(bs),np.cos(2*bs),np.sin(2*bs)],1),Eb,rcond=None)[0]
print(f"  rigid lattice turn of the canting frame: E(+-30 deg) = {Eb[0]:+.4f}, {Eb[-1]:+.4f};  cos 2 beta fit: curvature "
      f"{4*np.hypot(cf[1],cf[2]):.4f} ({4*np.hypot(cf[1],cf[2])/rho:.2f} rho_n), slope at 0 {2*cf[2]:+.4f}")
print(f"RESULT g={g} R={R} Rd={k:g} absC={abs(Cw):.4f} argC={np.degrees(np.angle(Cw)):.1f} rhoC={rho*abs(Cw):.5f} "
      f"rigid={4*np.hypot(cf[1],cf[2]):.5f} rho_n={rho:.5f}")
if radial:
    w_=lambda Az: ((1+Az)/2)**2; Phi0=w_(S0[A,2]).sum()-eq["dP"]
    def relax(pins):
        S=S0.copy(); nl=D.local_n(S); S[pins]=nl[pins]; fr=np.setdiff1d(idx,pins); St=S.copy()
        def f(v):
            V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[fr]=u; H=D.Jm@St; dP=w_(St[A,2]).sum()-Phi0
            H[A,2]+=kap*dP*(1+St[A,2])/2; Hf=H[fr]
            return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
        res=minimize(f,S[fr].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=60000,maxfun=120000,gtol=1e-9,ftol=1e-16,maxcor=40))
        St[fr]=unit(res.x.reshape(-1,3)); return res.fun,St
    zc=0.5*(Z0[0]-Z0[1]); rp=np.linalg.norm(zc); u=zc/rp
    print("  radial scan (pins on the equilibrium axis): rho_p, |C|, arg C, E - E(rho_p0), London E (pair, X fixed) - London(rho_p0)")
    def lond(x): return 2*np.pi*rho*(2*np.log(x*x+R*R))-2*np.pi*rho*np.log(2*x)
    out=[]
    for rr in (rp-1.0,rp-0.5,rp,rp+0.5,rp+1.0):
        z=X0+rr*u; E,S=relax(D.pins([complex(*z),complex(*(2*X0-z))])); Cr=Cval(S)[0]; out.append((rr,abs(Cr),E))
        print(f"    {rr:.2f}  {abs(Cr):.3f}  {np.degrees(np.angle(Cr)):+6.1f}  {E-out[0][2] if out else 0:+.5f}  {lond(rr)-lond(rp):+.5f}")
    x=np.array([o[0] for o in out]); a=np.array([o[1] for o in out]); E=np.array([o[2] for o in out])
    sl=np.polyfit(x,a,1)[0]
    print(f"  d|C|/d rho_p = {sl:+.3f}  ->  radial force on the pair from the coupling's depth -rho_n|C|/4: {rho*sl/4:+.5f}"
          f" per unit rho_p;  London pull on the pair at rho_p0: {-(lond(rp+1e-3)-lond(rp-1e-3))/2e-3:+.5f}")
