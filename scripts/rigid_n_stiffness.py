"""Static stiffness of the skyrmion centre against the held canting zeros, with the axis n held rigid (London's assumption).
A = -n_BP(r - X) is imposed exactly; B and C relax (L-BFGS) with the zeros held by bond strengthening (bond:Delta) at the lab
sites nearest +-R/sqrt3.  E(X) for X = 0, +-d along x and y gives Kxx, Kyy by second differences; compared with London
Kxx = 3 pi rho_n/R^2, Kyy = 6 pi rho_n/R^2 (rho_n = g s^2/sqrt3).  If K_rigid matches London while the dynamics needs
K = kfac London with kfac < 1, the deficit comes from the relaxation of n near the zeros, not from the canting field itself.
Delta < 0 ("hard"): the B and C pin sites are set along the local n and frozen (a perfect pin; with n rigid this freezes
nothing else).  Also prints where the zeros sit (amplitude-weighted, as in the trackers) at X = 0 and X = (0, +-d).
Optional "fixededge": the B and C sites with r >= Rd - 2 stay at the starting (London ansatz) values, as the fixed ring of
the dynamics runs (canting phase held at the edge: Dirichlet); default is a free edge (Neumann).
usage: python3 rigid_n_stiffness.py g R [Rd/R=5] [Delta=3 | -1] [d=0.5] [fixededge]"""
import numpy as np, sys, scipy.sparse as sp
from defect_dyn_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.
Dl=float(sys.argv[4]) if len(sys.argv)>4 else 3.; d=float(sys.argv[5]) if len(sys.argv)>5 else 0.5
D=Disk(g,k*R); A=D.sub==0; BC=~A; rs=R/np.sqrt(3); zs=[rs+0j,-rs+0j]; pin=D.pins(zs)
hard=Dl<0
if Dl>0:
    for i in pin:
        for dd in range(6):
            j=D.nbr[i,dd]
            if j>=0 and D.sub[j]==0:
                D.w[i,dd]+=Dl; dj=np.where(D.nbr[j]==i)[0][0]; D.w[j,dj]+=Dl
    ok=D.nbr>=0; rows=np.repeat(np.arange(D.N),6).reshape(D.N,6)
    D.Jm=sp.csr_matrix((D.w[ok],(rows[ok],D.nbr[ok])),shape=(D.N,D.N))
c=1/(2*g); rho_n=g*(1-c*c)/np.sqrt(3)
free=BC.copy()
if hard: free[pin]=False
if "fixededge" in sys.argv: free&=np.hypot(*D.pos.T)<k*R-2
S00=D.ansatz(R,zs,(0.,0.)); n00=bp(D.pos,R); S00[A]=-n00[A]
if hard: S00[pin]=n00[pin]
S00,_=D.relax(S00,free,gtol=1e-10,maxit=80000); zpos={}
def E(X):   # continue from the X = 0 state (same canting branch), only A moved
    S=S00.copy(); n=bp(D.pos,R,X); S[A]=-n[A]
    if hard: S[pin]=n[pin]
    S,res=D.relax(S,free,gtol=1e-10,maxit=80000)
    p=D.amp(S,n); zpos[X]=D.track(p,[D.pos[pin[0]],D.pos[pin[2]]],rad=3.0); return D.energy(S),res
E0,r0=E((0.,0.)); Ex=[E((s*d,0.))[0] for s in (1,-1)]; Ey=[E((0.,s*d))[0] for s in (1,-1)]
Kxx=(Ex[0]+Ex[1]-2*E0)/d**2; Kyy=(Ey[0]+Ey[1]-2*E0)/d**2; Lx,Ly=3*np.pi*rho_n/R**2,6*np.pi*rho_n/R**2
print(f"g={g} R={R} Rd={k}R bond:{Dl} d={d}: residual {r0:.1e}  Kxx={Kxx:.5f} (London {Lx:.5f}, ratio {Kxx/Lx:.3f})  "
      f"Kyy={Kyy:.5f} (London {Ly:.5f}, ratio {Kyy/Ly:.3f})  sqrt(det) ratio {np.sqrt(Kxx*Kyy/(Lx*Ly)):.3f}  "
      f"linear terms {(Ex[0]-Ex[1])/(2*d):+.2e},{(Ey[0]-Ey[1])/(2*d):+.2e}")
# London Hessian at the actual zero positions: V = 2 pi rho_n sum_i ln(|zeta_i - X|^2 + R^2)
H=np.zeros((2,2))
for z in zpos[(0.,0.)]:
    r2=z@z; q=r2+R*R; H+=2*np.pi*rho_n*(2*np.eye(2)/q-4*np.outer(z,z)/q**2)
ev=np.linalg.eigvalsh(H)
print(f"  London Hessian at the actual zeros: xx {H[0,0]:.5f} yy {H[1,1]:.5f} xy {H[0,1]:+.5f}  sqrt(det) {np.sqrt(np.linalg.det(H)):.5f};  "
      f"measured/London: xx {Kxx/H[0,0]:.3f} yy {Kyy/H[1,1]:.3f} sqrt(det) {np.sqrt(abs(Kxx*Kyy)/np.linalg.det(H)):.3f}")
for X in ((0.,0.),(0.,d),(0.,-d)):
    print("  X =",X," zeros at",["(%.3f,%.3f)"%tuple(z) for z in zpos[X]])
