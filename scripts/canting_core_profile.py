"""Core of a canting zero from the nonlinear canting equation, its width against xi_e, and the Peierls well it gives.
Uniform n (A = -z), B, C = (+-sin(theta) e(phi), cos(theta)).  Second-order gradient expansion of the lattice energy, per cell:
    E = -6 cos(theta) + 3 g cos(2 theta) + (3 g/4) [cos(2 theta) |grad theta|^2 + sin^2(theta) |grad phi|^2]
(only the B-C bonds carry gradients; rho_n = (3 g/(2 A_c)) sin^2(theta0) = g s^2/sqrt3).  Vortex phi = polar angle:
    (3g/2) cos(2 theta) (theta'' + theta'/r) - (3g/2) sin(2 theta) theta'^2 - (3g/4) sin(2 theta)/r^2 - 6 sin(theta) + 6 g sin(2 theta) = 0.
Small theta (core):  (3g/2)(theta'' + theta'/r - theta/r^2) + (12 g - 6) theta = 0  ->  length^2 = g/(4(2g - 1)) = xi_e^2.
Far field (theta0 + eta):  length^2 = (3g/2) cos(2 theta0)/V''(theta0) = (1 - 2 g^2)/(4(4 g^2 - 1)),  shorter than xi_e^2/2 (the GL
value): the amplitude stiffness falls as cos(2 theta) while the potential stiffens, so the profile heals faster than GL.
Printed: the GL width fitted to sin(theta(r)) (area weight, r < 5 xi_e), against the lattice fits (core_width_fit.py), and the
rigid lattice sum of the Peierls well with this profile (ring average of E(zeta) about the A-site minimum, first superlattice
shell: Delta E = 6 V (1 - J0(G h)), K = 3 G^2 V) against the GL profile with xi_e and the measured wells.
usage: python3 canting_core_profile.py [Rd=40]"""
import numpy as np, sys
from scipy.integrate import solve_bvp
from scipy.optimize import least_squares
from scipy.special import j0
from defect_dyn_common import Disk
Rd=float(sys.argv[1]) if len(sys.argv)>1 else 40.
L=30.
def gl():
    ode=lambda x,y: np.vstack([y[1],-y[1]/x+y[0]/x**2-y[0]+y[0]**3]); bc=lambda ya,yb: np.array([ya[0],yb[0]-(1-1/(2*L*L))])
    x=np.linspace(1e-4,L,3000); sol=solve_bvp(ode,bc,x,np.vstack([np.tanh(x/1.5),1/1.5/np.cosh(x/1.5)**2]),tol=1e-8,max_nodes=200000)
    return lambda t: np.where(t<L,sol.sol(np.clip(t,1e-4,L))[0],1-1/(2*np.maximum(t,1e-9)**2))
fGL=gl()
def canting(g):
    c=1/(2*g); th0=np.arccos(c); Vpp=3*(4*g*g-1)/g; Lr=40.
    def ode(r,y):
        th,dth=y; return np.vstack([dth,-dth/r+((3*g/2)*np.sin(2*th)*dth**2+(3*g/4)*np.sin(2*th)/r**2+6*np.sin(th)-6*g*np.sin(2*th))/((3*g/2)*np.cos(2*th))])
    bc=lambda ya,yb: np.array([ya[0],yb[0]-(th0-(3*g/4)*np.sin(2*th0)/(Vpp*Lr*Lr))])
    xi=0.5*np.sqrt(g/(2*g-1)); r=np.linspace(1e-4,Lr,4000); y0=np.vstack([th0*np.tanh(r/(1.3*xi)),th0/(1.3*xi)/np.cosh(r/(1.3*xi))**2])
    sol=solve_bvp(ode,bc,r,y0,tol=1e-8,max_nodes=400000)
    return (lambda t: np.where(t<Lr,sol.sol(np.clip(t,1e-4,Lr))[0],th0-(3*g/4)*np.sin(2*th0)/(Vpp*np.maximum(t,1e-9)**2))),sol.status
a1=np.array([1.,0.]); G1=4*np.pi/3
meas_free={0.53:0.902,0.54:0.899,0.55:0.890,0.56:0.877,0.57:0.861,0.58:0.845,0.60:0.813,0.62:0.792}; meas_frozen={0.53:0.918,0.55:0.917,0.57:0.898,0.60:0.865,0.62:0.847}
Kmeas={0.54:0.0101,0.55:0.0290,0.56:0.0577,0.57:0.0981,0.58:0.1478,0.59:0.2045,0.60:0.2779,0.62:0.3937}   # K_w/rho_n, trough state, R = 11
print("  g     xi_e   far length (xi_e/sqrt2)   xi_fit/xi_e: equation | lattice, n frozen | free     K/rho_n: GL(xi_e)  canting eq.  measured   meas/GL  meas/eq.")
tab=[]
for g in (0.53,0.54,0.55,0.56,0.57,0.58,0.59,0.60,0.62):
    c=1/(2*g); s=np.sqrt(1-c*c); rho=g*s*s/np.sqrt(3); xi=0.5*np.sqrt(g/(2*g-1)); th,stt=canting(g)
    rr=np.linspace(0.02,5*xi,600); y=np.sin(th(rr))/s
    fit=least_squares(lambda q: np.sqrt(rr)*(q[1]*fGL(rr/q[0])-y),[xi,1.]); xf=fit.x[0]
    D=Disk(g,Rd,off=(0.,0.)); A=D.sub==0; Bs=D.sub==1; Cs=D.sub==2
    def energy(z,prof):
        d=D.pos-z; r=np.hypot(*d.T); ph=np.arctan2(d[:,1],d[:,0]); st=prof(r); ct=np.sqrt(1-st*st)
        S=np.zeros((D.N,3)); S[A,2]=-1; ev=np.stack([np.cos(ph),np.sin(ph),0*ph],1)
        S[Bs]=ct[Bs,None]*np.array([0,0,1.])+st[Bs,None]*ev[Bs]; S[Cs]=ct[Cs,None]*np.array([0,0,1.])-st[Cs,None]*ev[Cs]
        return D.energy(S)
    def well(prof,h=0.4):
        E0=energy(np.zeros(2),prof); dE=np.mean([energy(h*np.array([np.cos(a),np.sin(a)]),prof) for a in np.arange(12)*np.pi/6])-E0
        return 3*G1*G1*dE/(6*(1-j0(G1*h)))
    Kgl=well(lambda r: s*fGL(r/xi)); Kct=well(lambda r: np.sin(th(r))); km=Kmeas.get(g,np.nan)
    far=np.sqrt((1-2*g*g)/(4*(4*g*g-1))); tab.append((g,xi,Kgl/rho,Kct/rho,km))
    print(f"  {g:.2f}  {xi:.3f}  {far:.3f} ({xi/np.sqrt(2):.3f})            {xf/xi:.3f}    | {meas_frozen.get(g,np.nan):.3f}  | {meas_free.get(g,np.nan):.3f}        "
          f"{Kgl/rho:.4f}   {Kct/rho:.4f}   {km:.4f}    {km/(Kgl/rho):.2f}   {km/(Kct/rho):.2f}"+("" if stt==0 else "  (bvp not converged)"),flush=True)
t=np.array(tab); ok=np.isfinite(t[:,4])
for lab,j in (("GL profile with xi_e",2),("canting equation",3),("measured (trough, R = 11)",4)):
    p=np.polyfit(t[ok,1],np.log(t[ok,j]),1); print(f"  {lab:26s}: K/rho_n = {np.exp(p[1]):6.0f} exp(-{-p[0]:.2f} xi_e)")
