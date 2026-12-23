"""Three-body gyro model with the zeros' lattice (Peierls) wells and the disk's type-B rotation, against the free lattice modes.
Coordinates: skyrmion centre X (gyro G_X), the two zeros zeta_1, zeta_2 (G_v each, same sense), and in-plane rotation vectors
beta_k of the n field with fixed-edge type-B envelopes (m = 0: J0; m = 2: J2 cos 2phi, J2 sin 2phi -- under the symmetry of the
state, pi rotation in space x pi spin rotation about z, the m = 0 and m = 2 envelopes are odd like X and mix with it; the moved
core's far field delta w = R X/z^2 is m = 2).  Energy
    E = 2 pi rho sum_i ln(|zeta_i - X|^2 + R^2) - 2 pi rho ln|zeta_1 - zeta_2|            (London, Hessian at the actual positions)
      + (1/2) sum_i [K_r (dzeta_i.u_i)^2 + K_t (dzeta_i.t_i)^2]                            (lattice well of each zero; u_i radial
                                                                                           from the core = the pair axis, t_i tangential)
      + E_ex[n] + mu (1/A_c) int ((1 - n_z)/2)^2 of n = Rot(sum psi_k beta_k)[n_BP(r - X chi)]   (as two_coordinate_model.py;
        includes the fixed edge's hold on the BP tail, K_bd, and the lattice size-constraint multiplier mu)
Gyro: the n-field block Gamma_ab = s int n.(d_b n x d_a n), zeros G_v.  Zeros' positions: dipole locator (far-field phase
centre), skyrmion: flux centre, the same observable in model and lattice.
Two numbers are taken from the free lattice, the two modes that only the lattice can hold: the common translation (X and both
zeros together; London depends on differences) and the localized differential mode (zeta_1 - zeta_2 = pair breathing x pair
rotation about X; the rotation is a zero mode of any energy invariant under rotations, so a central core correction U(|zeta - X|)
cannot give it a frequency).  They fix K_r, K_t.  The relative modes (X against Z, hybridised with the m = 0, 2 type-B
envelopes), the type-B gyration and all amplitude ratios are then predictions.  Without wells the relative mode has
dZ/dX = -G_X/2G_v (sum rule G_X dX + 2 G_v dZ = 0).  The London Hessian is taken at the actual positions; the zeros' offset from
rho* (the London force there) is held by the same wells.
(Freezing n gives far stiffer zero modes than the free lattice: n relaxes around the cores; printed only as a check.)
environment: TBW_AXIS initial pair axis in deg (default 0; with strong wells the pair stays near it); TBW_E3=1 adds the closed-form third-order (lattice) term to the London energy of (X, zeta_1, zeta_2)
usage: python3 three_body_wells.py g R [Rd/R=8] [kappa=0.005] [nmodes=8]"""
import numpy as np, sys, os
from scipy.optimize import brentq
from scipy.linalg import eig
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 8.
kap=float(sys.argv[4]) if len(sys.argv)>4 else 0.005; nm=int(sys.argv[5]) if len(sys.argv)>5 else 8
ns=setup(g,R,k,kap); eq=equilibrium(ns,axis=np.radians(float(os.environ.get("TBW_AXIS","0")))); fr=frame(ns,eq)   # TBW_AXIS: initial pair axis (deg)
D,A,BC,GX,Gv,c=ns["D"],ns["A"],ns["BC"],ns["GX"],ns["Gv"],ns["c"]
S0,X0,Z0=eq["S0"],eq["X0"],eq["Z0"]
rho=g*(1-c*c)/np.sqrt(3); rho_B=np.sqrt(np.sqrt(3)/2*c*(c+g)/np.sqrt(3)); RD=k*R-1.5; Kbd=32*np.pi*rho_B*R*R/RD**4
J=np.array([[0,-1.],[1,0]])
def london(q):
    X,z1,z2=q[0:2],q[2:4],q[4:6]
    return 2*np.pi*rho*(np.log(np.sum((z1-X)**2)+R*R)+np.log(np.sum((z2-X)**2)+R*R))-2*np.pi*rho*np.log(np.linalg.norm(z1-z2))
def hess(fun,q,h=1e-3):
    n=len(q); H=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            e=np.zeros(n); f=np.zeros(n); e[i]=h; f[j]=h
            H[i,j]=(fun(q+e+f)-fun(q+e-f)-fun(q-e+f)+fun(q-e-f))/(4*h*h)
    return H
def modes(K,G):
    """K v = i w Gamma v; returns sorted (w > 0, v) with v complex (x, y per coordinate)"""
    Gam=np.zeros_like(K)
    for i,gi in enumerate(G): Gam[2*i:2*i+2,2*i:2*i+2]=gi*J
    w,v=eig(K,1j*Gam); out=[]
    for kk in range(len(w)):
        if np.isfinite(w[kk]) and w[kk].real>1e-9 and abs(w[kk].imag)<1e-6*abs(w[kk].real): out.append((w[kk].real,v[:,kk]))
    return sorted(out,key=lambda t: t[0])
def xb_block(envs,mu,h=0.5):
    """(X, beta_1..beta_ne) block of the continuum n-field model (two_coordinate_model.py with the London term removed):
    n = Rot(sum_k psi_k beta_k)[n_BP(r - X chi(r))] with in-plane rotation vectors beta_k and fixed-edge type-B envelopes
    psi_k: ("J0",n) = J0(j0n r/R_D);  ("J2c",n), ("J2s",n) = J2(j2n r/R_D) cos 2phi, sin 2phi (the far field of a moved core,
    delta w = R X/z^2, is m = 2).  E = E_ex (rho_B) + mu (1/A_c) int ((1 - n_z)/2)^2;  Gamma_ab = s int n.(d_b n x d_a n),
    s = (2c - 1)/A_c.  Returns K, Gamma in the convention Gamma q_dot = K q."""
    from scipy.special import jv, jn_zeros
    s_=(2*c-1)/ns["A_c"]; L=RD+2; xs=np.arange(-L,L+h/2,h); Xg,Yg=np.meshgrid(xs,xs,indexing="ij"); r=np.hypot(Xg,Yg)
    ph=np.arctan2(Yg,Xg); inside=r<RD; chi=np.clip((RD-r)/(0.3*RD),0,1); psis=[]
    for kind,nn in envs:
        m_=0 if kind=="J0" else 2; z=jn_zeros(m_,nn)[-1]; ang=1. if kind=="J0" else (np.cos(2*ph) if kind=="J2c" else np.sin(2*ph))
        psis.append(np.where(inside,jv(m_,z*r/RD)*ang,0.))
    ne=len(psis)
    def bpg(x,y):
        r2=x*x+y*y; return np.stack([2*R*x,2*R*y,r2-R*R],-1)/(r2+R*R)[...,None]
    def field(q):
        n=bpg(Xg-q[0]*chi,Yg-q[1]*chi)
        th=sum(ps[...,None]*np.array([q[2+2*kk],q[3+2*kk],0.]) for kk,ps in enumerate(psis)); a_=np.linalg.norm(th,axis=-1)[...,None]
        kv=th/np.where(a_>0,a_,1); ca,sa=np.cos(a_),np.sin(a_)
        return n*ca+np.cross(kv,n)*sa+kv*np.sum(kv*n,-1)[...,None]*(1-ca)
    def E(q):
        n=field(q); dx=np.diff(n,axis=0); dy=np.diff(n,axis=1)
        return 0.5*rho_B*(np.sum(dx**2)+np.sum(dy**2))+mu/ns["A_c"]*np.sum(((1-n[...,2])/2)**2*inside)*h*h
    nq=2+2*ne; d=np.array([0.2,0.2]+[0.004]*(2*ne)); q0=np.zeros(nq); E0=E(q0); K=np.zeros((nq,nq)); I=np.eye(nq)
    for a_ in range(nq):
        for b_ in range(a_,nq):
            ea=I[a_]*d[a_]; eb=I[b_]*d[b_]
            K[a_,b_]=K[b_,a_]=(E(ea)-2*E0+E(-ea))/d[a_]**2 if a_==b_ else (E(ea+eb)-E(ea-eb)-E(-ea+eb)+E(-ea-eb))/(4*d[a_]*d[b_])
    dn=[(field(I[a_]*d[a_])-field(-I[a_]*d[a_]))/(2*d[a_]) for a_ in range(nq)]; n0=field(q0)
    Gam=np.array([[s_*np.sum(n0*np.cross(dn[b_],dn[a_]))*h*h for b_ in range(nq)] for a_ in range(nq)])
    def fcen(n):                                                    # flux centre (the lattice observable X)
        nx=0.5*(n[2:,1:-1]-n[:-2,1:-1]); ny=0.5*(n[1:-1,2:]-n[1:-1,:-2]); b=np.sum(n[1:-1,1:-1]*np.cross(nx,ny),-1)*inside[1:-1,1:-1]
        return np.array([np.sum(b*Xg[1:-1,1:-1]),np.sum(b*Yg[1:-1,1:-1])])/np.sum(b)
    def acen(n):                                                    # A_z centroid, weight ((1 - n_z)/2)^2 (as the lattice 'centre')
        w=((1-n[...,2])/2)**2*inside; return np.array([np.sum(w*Xg),np.sum(w*Yg)])/np.sum(w)
    dXf=np.array([(fcen(field(I[a_]*d[a_]))-fcen(field(-I[a_]*d[a_])))/(2*d[a_]) for a_ in range(nq)]).T
    dXa=np.array([(acen(field(I[a_]*d[a_]))-acen(field(-I[a_]*d[a_])))/(2*d[a_]) for a_ in range(nq)]).T
    return K,Gam,(dXf,dXa)
def extras(Kr,Kt):
    """6x6 additions in (X, zeta_1, zeta_2): lattice well of each zero, K_r along the radial direction from X0 (the pair axis),
    K_t across it"""
    E=np.zeros((6,6))
    for i in range(2):
        d=Z0[i]-X0; u=d/np.linalg.norm(d); t=np.array([-u[1],u[0]]); j=2+2*i
        E[j:j+2,j:j+2]+=Kr*np.outer(u,u)+Kt*np.outer(t,t)
    return E
def three(Kr,Kt,kbd=Kbd):
    K=HL+extras(Kr,Kt); K[0:2,0:2]+=kbd*np.eye(2); out=[]
    for w_,v in modes(K,[GX,Gv,Gv]):
        X=v[0:2]; Z=0.5*(v[2:4]+v[4:6]); dd=0.5*(v[2:4]-v[4:6])
        out.append((w_,rat(Z,X) if np.linalg.norm(X)>1e-9 else np.nan,np.linalg.norm(dd)/np.linalg.norm(v)))
    return out
def full_model(Kr,Kt,Kxb,Gxb,dXf):
    """zeros appended to the (X, beta) n-field block: K += London(X, zeta) + extras; zeta gyro blocks G_v, same sense as X"""
    nb=Kxb.shape[0]; n=nb+4; K=np.zeros((n,n)); Gm=np.zeros((n,n)); K[:nb,:nb]=Kxb; Gm[:nb,:nb]=Gxb
    ii=[0,1,nb,nb+1,nb+2,nb+3]; K[np.ix_(ii,ii)]+=HL+extras(Kr,Kt)
    for j in (nb,nb+2): Gm[j:j+2,j:j+2]=Gv/abs(Gxb[0,1])*Gxb[0:2,0:2]
    mu_,V=eig(K,Gm); out=[]
    for kk in range(n):
        if mu_[kk].imag>1e-9 and abs(mu_[kk].real)<1e-6*mu_[kk].imag:
            v=V[:,kk]; X=dXf[0]@v[:nb]; XA=dXf[1]@v[:nb]; Z=0.5*(v[nb:nb+2]+v[nb+2:]); dd=0.5*(v[nb:nb+2]-v[nb+2:])   # X: flux centre
            out.append(dict(w=mu_[kk].imag,sn="CCW" if np.imag(np.conj(X[0])*X[1])<0 else "CW",z=rat(Z,X),za=rat(Z,XA),
                            d=np.linalg.norm(dd)/np.linalg.norm(v[[0,1]+list(range(nb,n))]),b=np.linalg.norm(v[2:nb])*R/2/np.linalg.norm(v)))
    return sorted(out,key=lambda t: t["w"])

# ---- 1. equilibrium: where the zeros sit, and the London force there -------------------------------------------------------
rz=[np.linalg.norm(z-X0) for z in Z0]
q0=np.concatenate([X0,Z0[0],Z0[1]]); HL=hess(london,q0)
# ---- third-order (lattice) gradient term, closed form (cubic_term_closed_form.py), TBW_E3=1 ------------------------------
# E3 = (18 s/(A_c R)) Re[e^{-i psi0} Int wbar^2 prod_j (wbar - wbar_j) f_j/|w - w_j| /(1+|w|^2)^3 d^2w],  w_j = (zeta_j - X)/R.
# It depends on the zeros relative to X only; psi0 (the held far canting phase) is taken at its minimum for the actual positions.
USE_E3=os.environ.get("TBW_E3","0")=="1"
if USE_E3:
    s_c=np.sqrt(1-c*c); xi_=0.5*np.sqrt(g/(2*g-1)); hw=0.006; aw=(np.arange(-1000,1001)+0.5)*hw; Xw,Yw=np.meshgrid(aw,aw,indexing="ij")
    Wg=Xw+1j*Yw; ker=np.conj(Wg)**2/(1+np.abs(Wg)**2)**3*hw*hw; pref=18*s_c/(ns["A_c"]*R)
    def I3(q):
        out=ker.copy()
        for z in (q[2:4],q[4:6]):
            d=Wg-complex(*(z-q[0:2]))/R; ad=np.abs(d); out=out*np.conj(d)/ad*np.tanh(ad*R/(np.sqrt(2)*xi_))
        return pref*np.sum(out)
    # I3 turns as e^{-4 i alpha} with the pair angle; for the edge phase of the ansatz (psi = 0) the minimum is at a pair axis of
    # 45 deg (mod 90) (cubic_term_map.py; the relaxed axis at g = 0.53 is +-43 deg).  TBW_E3_MIN=1 puts the phase at the minimum
    # for the actual positions instead.
    zax=Z0[0]-Z0[1]; a_act=np.degrees(np.arctan2(zax[1],zax[0])); dmis=((a_act-45.+45.)%90.)-45.
    if os.environ.get("TBW_E3_MIN","0")=="1": dmis=0.
    ph3=np.angle(I3(q0))+np.pi+np.radians(4*dmis)             # E3 = Re[e^{-i ph3} I3] = -|I3| cos(4 dmis) at q0
    print(f"  pair axis {a_act:.1f} deg; offset from the minimum of the third-order term {dmis:+.1f} deg (cos 4x = {np.cos(np.radians(4*dmis)):+.3f})")
    e3=lambda q: (np.exp(-1j*ph3)*I3(q)).real
    H3=hess(e3,q0,h=0.08); A3=abs(I3(q0)); HL=HL+H3
    T=np.zeros((6,2)); T[2:4]=np.eye(2); T[4:6]=np.eye(2)       # common translation of the zeros against X
    u_=(Z0[0]-Z0[1])/np.linalg.norm(Z0[0]-Z0[1]); t_=np.array([-u_[1],u_[0]]); dt=np.concatenate([[0,0],t_,-t_]); dr=np.concatenate([[0,0],u_,-u_])
    print(f"  third-order term: A = {A3:.5f}; Hessian (units 2 pi rho/R^2 = {2*np.pi*rho/R**2:.5f}): common translation of the zeros "
          f"{np.round(np.linalg.eigvalsh(T.T@H3@T)/2/(2*np.pi*rho/R**2),3).tolist()} per zero (London {np.round(np.linalg.eigvalsh(T.T@(HL-H3)@T)/2/(2*np.pi*rho/R**2),3).tolist()});"
          f" pair rotation {dt@H3@dt/2/(2*np.pi*rho/R**2):+.3f} per zero (16A/(2 rho_p^2) = {16*A3/(2*np.mean(rz)**2)/(2*np.pi*rho/R**2):.3f}), breathing {dr@H3@dr/2/(2*np.pi*rho/R**2):+.3f}")
F=-np.array([(london(q0+1e-4*np.eye(6)[i])-london(q0-1e-4*np.eye(6)[i]))/2e-4 for i in range(6)])
Frad=[F[2+2*i:4+2*i]@((Z0[i]-X0)/rz[i]) for i in range(2)]
print(f"g={g} R={R} Rd={k}R  rho_n={rho:.4f} rho_B={rho_B:.4f}  G_X={GX:.4f} G_v={Gv:.4f}  K_bd={Kbd:.2e}  "
      f"zeros at {rz[0]:.2f}, {rz[1]:.2f} from the flux centre (rho* {R/np.sqrt(3):.2f}); London radial force there {Frad[0]:+.5f}, {Frad[1]:+.5f}"
      f" (2 pi rho/R = {2*np.pi*rho/R:.4f})")

# ---- 2. free lattice modes ---------------------------------------------------------------------------------------------
print("  free lattice modes (X flux centre; Z dipole centre of the zeros; Za amplitude centroid; da differential amplitude):")
free=[]
for om,dS in slow_modes(D.Jm,S0,eq["idx"],nm,H0=eq["H0"],onz=eq["onz"],kap=kap,pz=eq["pz"]):
    m=measure(ns,eq,fr,dS); X=m["X"]; nX=np.linalg.norm(X); free.append((om,m))
    print(f"    w {om:.5f}  {'CCW' if sense(X)>0 else 'CW '}  |X| {nX:.3f}  |Z| {np.linalg.norm(m['Z']):.3f}  dZ/dX {rat(m['Z'],X).real:+6.2f}{rat(m['Z'],X).imag:+5.2f}i"
          f"  (amp {rat(m['Za'],X).real:+6.2f}; dZ/dX_Az {rat(m['Z'],m['XA']).real:+6.2f})  |da| {np.linalg.norm(m['da']):.3f}  res {m['res']:.2f}")
wdf=max(free,key=lambda t: np.linalg.norm(t[1]["da"]))[0]                      # localized differential mode
wcm=min([t for t in free if sense(t[1]["X"])>0 and np.linalg.norm(t[1]["X"])>0.1],key=lambda t: t[0])[0]   # common translation

# ---- 3. wells ----------------------------------------------------------------------------------------------------------
# The pair rotation about X is a zero mode of any rotation-invariant energy, so the localized differential mode measures a lattice
# stiffness.  Read as an isotropic well of each zero (K_w), it also holds the common translation and stiffens the relative mode;
# the anisotropic reading (K_r, K_t fitted to common + differential) is printed as a check of that assumption.
from scipy.optimize import fsolve
u0=2*np.pi*rho/R**2
if max(np.linalg.norm(t[1]["da"]) for t in free)<0.3:
    print("  no localized differential mode among the computed modes: raise nmodes"); sys.exit()
_fd=lambda x: ([w_ for w_,z,dd in three(x,x) if dd>0.5] or [0.])[0]-wdf      # no stable differential mode: counts as below
if _fd(0.)>0:
    print(f"  the model without wells already puts the differential mode at {_fd(0.)+wdf:.5f}, above the lattice {wdf:.5f}: no well fitted to it"); Kiso=0.
else: Kiso=brentq(_fd,0.,0.05)
def pick(Kr,Kt):
    ms=three(Kr,Kt); dif=[w_ for w_,z,dd in ms if dd>0.5]; com=[w_ for w_,z,dd in ms if dd<0.5 and np.real(z)>0]
    return (com[0] if com else 0.), (dif[0] if dif else 0.)
Kr,Kt=fsolve(lambda p: np.array(pick(*p))-np.array([wcm,wdf]),[Kiso,Kiso],full_output=True)[0]
print(f"  wells (units 2 pi rho/R^2 = {u0:.5f}): isotropic K_w = {Kiso:.5f} ({Kiso/u0:.2f}) from the differential mode {wdf:.5f};"
      f"  K_r, K_t = {Kr:+.5f}, {Kt:+.5f} ({Kr/u0:+.2f}, {Kt/u0:+.2f}) from common {wcm:.5f} + differential")
try:
    Kc=brentq(lambda x: pick(x,x)[0]-wcm,0.,0.05)
    print(f"  isotropic well from the common mode alone: K_c = {Kc:.5f} ({Kc/u0:.2f}); predicted differential mode {pick(Kc,Kc)[1]:.5f} (lattice {wdf:.5f})")
except ValueError: Kc=None; print("  isotropic well from the common mode alone: no solution")
print("  three-body model (X, zeta_1, zeta_2) [w, dZ/dX, differential share]:")
for lab,ms in (("London only",three(0,0)),("isotropic K_w",three(Kiso,Kiso)),("K_r, K_t",three(Kr,Kt))):
    print(f"    {lab:14s}: "+";  ".join(f"{w_:.5f} {z.real:+.2f} d{dd:.2f}" for w_,z,dd in ms))
fz=HL[2:,2:]+extras(Kiso,Kiso)[2:,2:]
print(f"  check, n frozen: model (K_w) {', '.join(f'{w_:.5f}' for w_,v in modes(fz,[Gv,Gv]))};  lattice", end=" ")
print(", ".join(f"{om:.5f}" for om,dS in slow_modes(D.Jm,S0,np.array([i for i in eq['idx'] if BC[i]]),2,H0=eq["H0"])))

# ---- 4. with the disk's type-B rotation envelopes beta_k (m = 0: J0; m = 2: J2 cos, sin) ---------------------------------
mu=kap*eq["dP"]; Kxb,Gxb,dXf=xb_block([("J0",1),("J2c",1),("J2s",1)],mu)
print(f"  full model (X, rotation envelopes J0 + J2(cos, sin), zeta_1, zeta_2), mu = {mu:.2e} (G_X in block {abs(Gxb[0,1]):.4f}; "
      f"flux centre per beta_k: {', '.join(f'{np.linalg.norm(dXf[0][:,j]):.2f}' for j in range(2,dXf[0].shape[1]))}):")
for lab,(a_,b_) in (("London only" if not USE_E3 else "London + E3",(0,0)),("isotropic K_w",(Kiso,Kiso)))+((("K_c (common mode only)",(Kc,Kc)),) if Kc is not None else ()):
    print(f"   {lab}:")
    for t in full_model(a_,b_,Kxb,Gxb,dXf)[:7]:
        print(f"    w {t['w']:.5f} {t['sn']:3s}  dZ/dX {t['z'].real:+6.2f}  (dZ/dX_Az {t['za'].real:+6.2f})  differential {t['d']:.2f}  R|beta|/2 {t['b']:.3f}")
