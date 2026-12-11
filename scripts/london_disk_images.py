"""Continuum London check of the skyrmion stiffness against two fixed canting zeros, in a disk with a free canting edge.
London limit (|e| fixed, point zeros): the canting current j = grad(phi) - a(n) is the curl of a stream function psi,
    lap psi = 2 pi q(r),   q = sum_i delta(r - zeta_i) + sigma_X(r),   sigma_X = -(2/pi) R^2/(|r - X|^2 + R^2)^2  (BP background, charge -2),
and a free edge (no normal current) means psi = 0 on |r| = R_D, i.e. images of opposite sign.  Energy
    E(X) = (rho/2) int |grad psi|^2 = -pi rho int psi q.
The BP background is cut at R_D (the rigid-n lattice runs keep the whole texture inside the disk).  K_xx, K_yy from second
differences of E in X, compared with the infinite-plane London values K_xx = 3 pi rho/R^2, K_yy = 6 pi rho/R^2 (rho = 1 here,
only ratios matter) and with the point-charge image estimate K_img = -8 pi rho/R_D^2.
Solved on a square grid (spacing h) with a 5-point Laplacian and Dirichlet psi = 0 outside the disk; the point zeros sit in
single cells (their self-energy does not depend on X).
usage: python3 london_disk_images.py R RdR [h=0.25] [d=0.5]"""
import numpy as np, sys, scipy.sparse as sp, scipy.sparse.linalg as sla
R,RdR=float(sys.argv[1]),float(sys.argv[2]); h=float(sys.argv[3]) if len(sys.argv)>3 else 0.25
d=float(sys.argv[4]) if len(sys.argv)>4 else 0.5
RD=RdR*R; n=int(np.ceil(RD/h))+2; xs=(np.arange(-n,n+1))*h; X,Y=np.meshgrid(xs,xs,indexing="ij")
inside=np.hypot(X,Y)<RD; idx=-np.ones(X.shape,int); idx[inside]=np.arange(inside.sum()); N=inside.sum()
I,J=np.where(inside); rows=[np.arange(N)]; cols=[np.arange(N)]; vals=[np.full(N,-4.)]
for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
    k=idx[I+di,J+dj]; ok=k>=0; rows.append(np.arange(N)[ok]); cols.append(k[ok]); vals.append(np.ones(ok.sum()))
L=sp.csc_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(N,N))/h**2
lu=sla.splu(L)
rs=R/np.sqrt(3); zc=[(int(round(rs/h))+n, n),(-int(round(rs/h))+n, n)]   # zero cells on the x axis
zpos=[(xs[a],xs[b]) for a,b in zc]
def E(Xc):
    q=np.zeros(X.shape); q[inside]=-(2/np.pi)*R*R/(((X-Xc[0])**2+(Y-Xc[1])**2+R*R)**2)[inside]
    for a,b in zc: q[a,b]+=1/h**2
    qv=q[inside]; psi=lu.solve(2*np.pi*qv); return -np.pi*np.sum(psi*qv)*h*h
E0=E((0,0)); Kxx=(E((d,0))+E((-d,0))-2*E0)/d**2; Kyy=(E((0,d))+E((0,-d))-2*E0)/d**2
# London at the actual zero cells (they sit on the grid): Hessian of 2 pi sum ln(|zeta - X|^2 + R^2)
Hl=np.zeros(2)
for zx,zy in zpos:
    z=np.array([zx,zy]); q2=z@z+R*R; H=2*np.pi*(2*np.eye(2)/q2-4*np.outer(z,z)/q2**2); Hl+=np.diag(H)
x=(RD)/R; Kimg=-8*np.pi/RD**2
print(f"R={R} Rd={RdR}R h={h}: Kxx={Kxx:.5f} Kyy={Kyy:.5f}  London {Hl[0]:.5f} {Hl[1]:.5f}  ratios xx {Kxx/Hl[0]:.3f} yy {Kyy/Hl[1]:.3f} "
      f"sqrt(det) {np.sqrt(Kxx*Kyy/(Hl[0]*Hl[1])):.3f};  point-image estimate 1 + K_img/sqrt(KL det) = {1+Kimg/np.sqrt(Hl[0]*Hl[1]):.3f}")
