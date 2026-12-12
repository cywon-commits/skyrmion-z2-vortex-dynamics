"""Peierls well of a canting zero from its core: Fourier estimate and rigid lattice sum, against the measured K_w.
Continuum core: psi = f(r/xi) e^{i phi}, f'' + f'/x - f/x^2 + f - f^3 = 0 (GL), energy E = rho_n int e(r/xi) d^2r with
    e(x) = (1/2)(f'^2 + f^2/x^2) + (1/4)(1 - f^2)^2,  rho_n = g s^2/sqrt3,  xi = xi_e = (1/2) sqrt(g/(2g - 1)).
Lattice sampling: the canting field lives on the B and C sites, one of each per superlattice cell (constant sqrt3, area A_c).
Poisson summation gives the energy of a core at zeta as
    E(zeta) = sum_G eps(G) S(G) e^{-i G.zeta},  eps(G) = rho_n xi^2 F(G xi),  F(k) = 2 pi int e(x) J0(k x) x dx,
    S(G) = (e^{i G.tau_B} + e^{i G.tau_C})/2:  -1/2 on the first superlattice shell |G| = 4 pi/3, +1 on the triangular-lattice
    shell |G| = 4 pi/sqrt3 (where the three sublattices are equivalent).
A shell of six G with amplitude V = eps S gives the curvature 3 G^2 |V| at the minimum.  F(k) decays as exp(-k x_s) with x_s the
distance of the profile's nearest complex singularity (f ~ x/sqrt(x^2 + 2) puts it near sqrt2), hence kappa ~ sqrt2 G.
Rigid lattice sum: A = -z, B, C = cos(theta) z +- sin(theta) e(phi), sin(theta) = s f(|r - zeta|/xi_e), summed with the lattice
couplings for zeta on a grid over a superlattice cell; harmonics (three shells) + a smooth quadratic (disk edge) are fitted.
No relaxation: an upper bound of the well of the real, relaxed core.
usage: python3 peierls_core.py [Rd=40]"""
import numpy as np, sys
from scipy.integrate import solve_bvp, quad
from scipy.special import j0, k0
from defect_dyn_common import Disk
Rd=float(sys.argv[1]) if len(sys.argv)>1 else 40.
# ---- GL vortex profile -----------------------------------------------------------------------------------------------------
L=30.
def ode(x,y): return np.vstack([y[1],-y[1]/x+y[0]/x**2-y[0]+y[0]**3])
def bc(ya,yb): return np.array([ya[0],yb[0]-(1-1/(2*L*L))])
x=np.linspace(1e-4,L,3000); y0=np.vstack([np.tanh(x/1.5),1/1.5/np.cosh(x/1.5)**2])
sol=solve_bvp(ode,bc,x,y0,tol=1e-8,max_nodes=200000); f=lambda t: np.where(t<L,sol.sol(np.minimum(t,L))[0],1-1/(2*np.maximum(t,1e-9)**2))
fp=lambda t: sol.sol(np.minimum(t,L))[1]
print(f"GL profile: f(x)/x at x = 0.05: {f(0.05)/0.05:.4f} (f'(0) = 0.5831), f(1) = {f(1.0):.4f}, f(2) = {f(2.0):.4f}")
def e(t):
    t=np.maximum(t,1e-6); return 0.5*(fp(t)**2+f(t)**2/t**2)+0.25*(1-f(t)**2)**2
b=1.0
def F(k):
    """2 pi int e(x) J0(kx) x dx; the 1/(2x^2) tail is handled exactly: 1/(2(x^2 + b^2)) -> pi K0(k b)"""
    rem=lambda t: (e(t)-0.5/(t*t+b*b))*j0(k*t)*t
    xs=np.linspace(0,L,60001); val=np.trapezoid(rem(xs),xs)
    return 2*np.pi*val+np.pi*k0(k*b)
# ---- lattice geometry: superlattice, sublattice offsets, reciprocal shells ----------------------------------------------
a1=np.array([1.5,np.sqrt(3)/2]); a2=np.array([1.5,-np.sqrt(3)/2]); Ac=3*np.sqrt(3)/2
B=2*np.pi*np.linalg.inv(np.array([a1,a2])).T; b1,b2=B[0],B[1]
tauB=np.array([1.,0.]); tauC=np.array([-1.,0.])                  # A at the origin; B at (1,0), C at (-1,0)
Gs=[m*b1+n*b2 for m in range(-4,5) for n in range(-4,5) if (m,n)!=(0,0)]
shells={}
for G in Gs: shells.setdefault(round(np.linalg.norm(G),6),[]).append(G)
radii=sorted(shells)[:3]
print("shells |G|: "+", ".join(f"{r:.4f} (S = {np.mean([0.5*(np.exp(1j*G@tauB)+np.exp(1j*G@tauC)) for G in shells[r]]).real:+.2f})" for r in radii)
      +f";  4pi/3 = {4*np.pi/3:.4f}, 4pi/sqrt3 = {4*np.pi/np.sqrt(3):.4f}")
def hess_min(Efun,start):
    """curvature (geometric mean of the Hessian eigenvalues) at the minimum of a periodic function near start"""
    from scipy.optimize import minimize
    r=minimize(lambda z: Efun(z),start,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-14))
    h=1e-3; z=r.x; H=np.zeros((2,2))
    for i in range(2):
        for j in range(2):
            ei=h*np.eye(2)[i]; ej=h*np.eye(2)[j]
            H[i,j]=(Efun(z+ei+ej)-Efun(z+ei-ej)-Efun(z-ei+ej)+Efun(z-ei-ej))/(4*h*h)
    return z,np.sqrt(max(np.linalg.det(H),0)),np.linalg.eigvalsh(H)
# measured wells (common_mode_scan / peierls_fit): geometric mean over R = 8, 11 of K_w
meas={0.54:0.00039,0.55:0.00151,0.56:0.00286,0.57:0.00705,0.58:0.01376,0.59:0.01915,0.60:0.03016,0.62:0.04986}
print("  g     xi_e   rho_n   | Fourier: V1(4pi/3) V2(4pi/sqrt3)  K_F        | rigid lattice: V1       V2        V3        K_rig   min at"
      "        | measured K_w  K_w/K_rig")
tab=[]
for g in (0.53,0.54,0.55,0.56,0.57,0.58,0.59,0.60,0.62,0.65):
    c=1/(2*g); s=np.sqrt(1-c*c); rho=g*s*s/np.sqrt(3); xi=0.5*np.sqrt(g/(2*g-1))
    amp={r:rho*xi*xi*F(r*xi)*np.mean([0.5*(np.exp(1j*G@tauB)+np.exp(1j*G@tauC)) for G in shells[r]]).real for r in radii}
    EF=lambda z: sum(amp[r]*sum(np.cos(G@z) for G in shells[r]) for r in radii[:2])
    zF,KF,_=hess_min(EF,np.array([0.05,0.03]))
    # rigid lattice sum
    D=Disk(g,Rd,off=(0.,0.)); A=D.sub==0; Bs=D.sub==1; Cs=D.sub==2
    def energy(z):
        d=D.pos-z; r=np.hypot(*d.T); ph=np.arctan2(d[:,1],d[:,0]); st=s*f(r/xi); ct=np.sqrt(1-st*st)
        S=np.zeros((D.N,3)); S[A,2]=-1; ev=np.stack([np.cos(ph),np.sin(ph),0*ph],1)
        S[Bs]=ct[Bs,None]*np.array([0,0,1.])+st[Bs,None]*ev[Bs]; S[Cs]=ct[Cs,None]*np.array([0,0,1.])-st[Cs,None]*ev[Cs]
        return D.energy(S)
    us=np.linspace(0,1,10,endpoint=False); Z=np.array([u*a1+v*a2-0.5*(a1+a2) for u in us for v in us]); E=np.array([energy(z) for z in Z])
    basis=[np.ones(len(Z)),Z[:,0],Z[:,1],Z[:,0]**2,Z[:,0]*Z[:,1],Z[:,1]**2]; cols={}
    for r in radii:
        half=[G for G in shells[r] if (G[0]>1e-9) or (abs(G[0])<1e-9 and G[1]>0)]
        for G in half:
            cols.setdefault(r,[]).append(len(basis)); basis.append(np.cos(Z@G)); basis.append(np.sin(Z@G))
    M=np.stack(basis,1); co=np.linalg.lstsq(M,E,rcond=None)[0]; res=np.std(M@co-E)
    def Eh(z):
        out=0.
        for r in radii:
            half=[G for G in shells[r] if (G[0]>1e-9) or (abs(G[0])<1e-9 and G[1]>0)]
            for G,j in zip(half,cols[r]): out+=co[j]*np.cos(G@z)+co[j+1]*np.sin(G@z)
        return out
    amps=[np.mean([np.hypot(co[j],co[j+1]) for j in cols[r]])/2 for r in radii]       # per-G amplitude (cos+sin pair = 2 G's)
    best=None
    for st0 in (np.zeros(2),tauB,tauC,0.5*tauB,a1/3,np.array([0.,0.5])):
        z,K,ev=hess_min(Eh,st0+1e-3)
        if best is None or Eh(z)<Eh(best[0]): best=(z,K,ev)
    zr,Kr,evr=best; Km=meas.get(g,np.nan); tab.append((g,xi,rho,KF,Kr,Km))
    print(f"  {g:.2f}  {xi:.3f}  {rho:.4f}  | {amp[radii[0]]:+.2e} {amp[radii[1]]:+.2e}  {KF:.2e}   | {amps[0]:.2e} {amps[1]:.2e} {amps[2]:.2e} "
          f"{Kr:.2e} ({zr[0]:+.2f},{zr[1]:+.2f}) fit res {res:.1e} | {Km:.5f}    {Km/Kr:.3f}")
t=np.array(tab); xi,rho,KF,Kr,Km=t[:,1],t[:,2],t[:,3],t[:,4],t[:,5]; ok=np.isfinite(Km)&(t[:,0]<=0.62)
for lab,K in (("Fourier (B, C site sampling)",KF),("rigid lattice sum",Kr),("measured (free lattice, common mode)",Km)):
    p=np.polyfit(xi[ok],np.log(K[ok]/rho[ok]),1); print(f"  {lab:38s}: K/rho_n = {np.exp(p[1]):6.0f} exp(-{-p[0]:.2f} xi_e)  (g = 0.54-0.62)")
r=Km[ok]/Kr[ok]; print(f"  measured/rigid = {np.exp(np.mean(np.log(r))):.2f} (range {r.min():.2f}-{r.max():.2f}) while K_w changes by a factor {Km[ok].max()/Km[ok].min():.0f}")
print("  asymptotic slope of one shell: sqrt2 G = 5.92 (4 pi/3), 10.26 (4 pi/sqrt3); the triangular shell is 1e-4-1e-5 of the superlattice shell")
