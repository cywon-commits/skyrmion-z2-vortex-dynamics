"""Core width of the canting zeros in the relaxed lattice state against xi_e = (1/2) sqrt(g/(2g - 1)).
The canting amplitude of the B, C sites within 5 xi_e of each zero is fitted to p_inf f(|r - zeta|/xi) with the GL vortex
profile f (f'' + f'/x - f/x^2 + f - f^3 = 0), free xi, p_inf and centre zeta.  The rigid lattice sum of the Peierls well goes
as exp(-8.37 xi) (peierls_core.py), so a core narrower by d_xi raises the well by exp(8.37 d_xi).
usage: python3 core_width_fit.py R [Rd/R=5] g1 g2 ..."""
import numpy as np, sys
from scipy.integrate import solve_bvp
from scipy.optimize import least_squares
from free3_common import *
L=30.
def ode(x,y): return np.vstack([y[1],-y[1]/x+y[0]/x**2-y[0]+y[0]**3])
def bc(ya,yb): return np.array([ya[0],yb[0]-(1-1/(2*L*L))])
x=np.linspace(1e-4,L,3000); sol=solve_bvp(ode,bc,x,np.vstack([np.tanh(x/1.5),1/1.5/np.cosh(x/1.5)**2]),tol=1e-8,max_nodes=200000)
f=lambda t: np.where(t<L,sol.sol(np.clip(t,1e-4,L))[0],1.)
R=float(sys.argv[1]); k=float(sys.argv[2])
print("  g     xi_e    xi_fit (zero 1, 2)   ratio    p_inf/s      rms resid/s   exp(8.37 (xi_e - xi_fit))")
for g in [float(a) for a in sys.argv[3:]]:
    ns=setup(g,R,k,0.005); eq=equilibrium(ns,ring="all",axis=np.radians(20.)); D,BC=ns["D"],ns["BC"]; S0=eq["S0"]
    p=D.amp(S0,D.local_n(S0)); xi0=0.5*np.sqrt(g/(2*g-1)); out=[]
    for z in eq["Z0"]:
        sel=np.where(BC&(np.sum((D.pos-z)**2,1)<(5*xi0)**2))[0]
        res=lambda q: q[1]*f(np.hypot(D.pos[sel,0]-q[2],D.pos[sel,1]-q[3])/q[0])-p[sel]
        r=least_squares(res,[xi0,D.sth,z[0],z[1]]); out.append((r.x[0],r.x[1]/D.sth,np.sqrt(np.mean(r.fun**2))/D.sth))
    xf=np.mean([o[0] for o in out])
    print(f"  {g:.2f}  {xi0:.3f}   {out[0][0]:.3f}, {out[1][0]:.3f}        {xf/xi0:.3f}    {out[0][1]:.3f}, {out[1][1]:.3f}  {out[0][2]:.3f}, {out[1][2]:.3f}   {np.exp(8.37*(xi0-xf)):.2f}",flush=True)
