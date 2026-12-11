"""Continuum London check with the canting held at the edge (the fixed ring of the dynamics runs).
Stream function psi of the canting current j = grad(phi) - a(n):  lap psi = 2 pi q,  q = sum_i delta(r - zeta_i) + sigma_X.
With e and n both fixed on |r| = R_D, the tangential current there is fixed, i.e. the normal derivative of psi is fixed:
    d_r psi(R_D, theta) = g0(theta) = d_r psi_inf at X = 0,
psi_inf being the infinite-plane London solution sum_i ln|r - zeta_i| + int sigma_0 ln|r - r'| (the edge was set from it).
The background sigma_X (BP, charge -2, cut at R_D) is renormalised to the X = 0 charge inside the disk, as the fixed edge
fixes the skyrmion number inside.  Solved on a polar grid by minimising
    F[psi] = int (1/2)|grad psi|^2 + 2 pi q psi - oint g0 psi,   energy E = (rho/2) int |grad psi|^2 (rho = 1),
and K_xx, K_yy from second differences in X, compared with infinite-plane London (zeros exactly at +-R/sqrt3 on the x axis)
and with the free-edge estimate 1 - 1.886/x^2 and its mirror 1 + 1.886/x^2.
Add "free" to solve the free-edge case (psi = 0 at R_D) on the same grid, as a check against london_disk_images.py.
usage: python3 london_disk_fixed_edge.py R RdR [Nr=300] [Nt=256] [d=0.5] [w0=0.6] [free]"""
import numpy as np, sys, scipy.sparse as sp, scipy.sparse.linalg as sla
R,RdR=float(sys.argv[1]),float(sys.argv[2]); Nr=int(sys.argv[3]) if len(sys.argv)>3 else 300
Nt=int(sys.argv[4]) if len(sys.argv)>4 else 256; d=float(sys.argv[5]) if len(sys.argv)>5 else 0.5
w0=float(sys.argv[6]) if len(sys.argv)>6 else 0.6
RD=RdR*R; dr=RD/Nr; dt=2*np.pi/Nt; r=(np.arange(Nr)+0.5)*dr; th=np.arange(Nt)*dt
Rg,Tg=np.meshgrid(r,th,indexing="ij"); Xg,Yg=Rg*np.cos(Tg),Rg*np.sin(Tg); A=Rg*dr*dt
idx=np.arange(Nr*Nt).reshape(Nr,Nt); rows,cols,vals=[],[],[]
def edge(a,b,w):
    rows.extend([a,b,a,b]); cols.extend([a,b,b,a]); vals.extend([w,w,-w,-w])
for i in range(Nr-1):          # radial edges at r_{i+1/2}
    w=(r[i]+dr/2)*dt/dr; a=idx[i]; b=idx[i+1]
    rows.extend(np.concatenate([a,b,a,b])); cols.extend(np.concatenate([a,b,b,a])); vals.extend(np.concatenate([np.full(Nt,w)]*2+[np.full(Nt,-w)]*2))
for i in range(Nr):            # angular edges at r_i
    w=dr/(r[i]*dt); a=idx[i]; b=np.roll(idx[i],-1)
    rows.extend(np.concatenate([a,b,a,b])); cols.extend(np.concatenate([a,b,b,a])); vals.extend(np.concatenate([np.full(Nt,w)]*2+[np.full(Nt,-w)]*2))
K=sp.csc_matrix((np.array(vals,float),(np.array(rows),np.array(cols))),shape=(Nr*Nt,Nr*Nt))
free="free" in sys.argv   # check: free canting edge (psi = 0 at R_D), to compare with london_disk_images.py
if free: K=K+sp.csc_matrix((np.full(Nt,RD*dt/(dr/2)),(idx[-1],idx[-1])),shape=K.shape)
else: K=K+sp.csc_matrix(([1e-9],([0],[0])),shape=K.shape)        # remove the constant mode
lu=sla.splu(K)
rs=R/np.sqrt(3); zeta=[np.array([rs,0.]),np.array([-rs,0.])]
def cell(z):   # polar cell holding the point zero
    rr=np.hypot(*z); tt=np.arctan2(z[1],z[0])%(2*np.pi); return int(rr/dr),int(round(tt/dt))%Nt
zc=[cell(z) for z in zeta]
sig=lambda X0,Y0: -(2/np.pi)*R*R/((Xg-X0)**2+(Yg-Y0)**2+R*R)**2
Q0=np.sum(sig(0,0)*A)
# Neumann data from the infinite-plane solution at X = 0
xb,yb=RD*np.cos(th),RD*np.sin(th); g0=np.full(Nt,Q0/RD)            # BP part by Gauss (radially symmetric)
for z in zeta:
    dx,dy=xb-z[0],yb-z[1]; g0+=(dx*np.cos(th)+dy*np.sin(th))/(dx*dx+dy*dy)
def E(X0,Y0):
    s=sig(X0,Y0)
    if not free: s*=Q0/np.sum(s*A)
    q=s*A
    for z in zeta:      # zeros as narrow normalised Gaussians (width w0), not single cells
        gz=np.exp(-((Xg-z[0])**2+(Yg-z[1])**2)/(2*w0*w0))*A; q+=gz/gz.sum()
    b=-2*np.pi*q.ravel()
    if not free: b[idx[-1]]+=g0*RD*dt          # boundary term at the outer ring (r_{N-1} ~ R_D)
    psi=lu.solve(b); return 0.5*psi@(K@psi)
E0=E(0,0); Kxx=(E(d,0)+E(-d,0)-2*E0)/d**2; Kyy=(E(0,d)+E(0,-d)-2*E0)/d**2
q2=rs*rs+R*R; Lxx=2*2*np.pi*2*(R*R-rs*rs)/q2**2; Lyy=2*2*np.pi*2/q2      # = 3 pi/R^2, 6 pi/R^2
x=(RD)/R
print(f"{'FREE edge ' if free else ''}R={R} Rd={RdR}R grid {Nr}x{Nt}: Kxx={Kxx:.5f} Kyy={Kyy:.5f}  London {Lxx:.5f} {Lyy:.5f}  ratios xx {Kxx/Lxx:.3f} yy {Kyy/Lyy:.3f} "
      f"sqrt(det) {np.sqrt(Kxx*Kyy/(Lxx*Lyy)):.3f};  1 + 1.886/x^2 = {1+1.886/x**2:.3f}  (free edge 1 - 1.886/x^2 = {1-1.886/x**2:.3f})")
