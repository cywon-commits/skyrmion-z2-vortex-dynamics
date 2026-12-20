"""Third-order gradient term of the three-sublattice exchange energy: the registry-independent orientation anisotropy.
For smooth sublattice fields S_A, S_B, S_C, a site of sublattice X has its three neighbours of sublattice Y at r + d_k,
d_k at 120 deg to one another: sum d = 0, sum d_a d_b = (3/2) delta_ab, and
  sum_k (d_k.grad)^3 = (3/4) Re[e^{3 i th0} D^3],   D = d_x - i d_y,   th0 = 0 for A->B, B->C, C->A.
Energy at third order (one X site per cell area A_c = 3 sqrt3/2):
  E3 = (1/(8 A_c)) Re Int [ S_A.D^3 S_B + g S_B.D^3 S_C + S_C.D^3 S_A ] d^2r  =  (1/(8 A_c)) Re I.
In the canted state S_A = -n, S_B = c n + s e, S_C = c n - s e, up to total derivatives (2 g c = 1):  E3 = -(3 s/(8 A_c)) Re Int n.D^3 e.
Turning the texture by alpha against the lattice (combined rotation):  E3(alpha) = (1/(8 A_c)) Re[e^{-3 i alpha} I]:
a pure cos 3 alpha, odd under 60 deg (B <-> C).
Check on an analytic texture (BP n, London canting phase with two zeros at +-rho, core amplitude tanh(r/(sqrt2 xi_e))):
 (i) continuum I by finite differences on a fine grid (r < rcut);
 (ii) the same texture laid on the lattice at angle alpha and random sub-cell shifts, excess exchange energy (r < rcut),
      shift average fitted to a0 + a3 cos 3 alpha + b3 sin 3 alpha.
usage: python3 cubic_gradient_term.py g R [rho/R=0.67] [Rd/R=5] [pair axis deg=30]"""
import numpy as np, sys
from defect_dyn_common import Disk, unit
g,R=float(sys.argv[1]),float(sys.argv[2]); rr_=float(sys.argv[3]) if len(sys.argv)>3 else 0.67
k=float(sys.argv[4]) if len(sys.argv)>4 else 5.; ax=np.radians(float(sys.argv[5]) if len(sys.argv)>5 else 30.)
c=1/(2*g); s=np.sqrt(1-c*c); xi=0.5*np.sqrt(g/(2*g-1)); A_c=1.5*np.sqrt(3); Rd=k*R; rcut=Rd-6
zs=[rr_*R*np.exp(1j*ax),-rr_*R*np.exp(1j*ax)]
SG=1
def tex(x,y):
    """sublattice fields (A, B, C) of the analytic texture at points x, y"""
    r2=x*x+y*y; n=np.stack([2*R*x,2*R*y,r2-R*R],-1)/(r2+R*R)[...,None]
    xh=np.array([1.,0,0]); er=unit(xh-n[...,:1]*n); w=(x+1j*y)/R; num=np.ones_like(w); f=np.ones_like(x)
    for z in zs: num=num*(w-z/R); f=f*np.tanh(np.abs(x+1j*y-z)/(np.sqrt(2)*xi))
    chi=SG*np.angle(num/(w*w-1)); e=np.cos(chi)[...,None]*er+np.sin(chi)[...,None]*np.cross(n,er)
    sl=(s*f)[...,None]; cl=np.sqrt(1-sl*sl); return -n,cl*n+sl*e,cl*n-sl*e
# sign of the canting phase against the frame: the one without frame vortices at (+-R, 0) (lower lattice energy)
def _e0(sg):
    global SG; SG=sg; D0=Disk(g,Rd); FA,FB,FC=tex(D0.pos[:,0],D0.pos[:,1])
    return D0.energy(np.where((D0.sub==0)[:,None],FA,np.where((D0.sub==1)[:,None],FB,FC)))
SG=min((1,-1),key=_e0)
# ---- (i) continuum integral ----------------------------------------------------------------------------------------------
h=0.1 if R<=16 else 0.16; m=int(rcut/h)+8; a=(np.arange(-m,m+1)+0.37)*h; X,Y=np.meshgrid(a,a,indexing="ij")
SA,SB,SC=tex(X,Y)
def D3(F):
    dx=lambda G: (np.roll(G,-1,0)-np.roll(G,1,0))/(2*h); dy=lambda G: (np.roll(G,-1,1)-np.roll(G,1,1))/(2*h)
    Dm=lambda G: dx(G)-1j*dy(G); return Dm(Dm(Dm(F.astype(complex))))
ins=(X*X+Y*Y<rcut**2)
dens=np.sum(SA*D3(SB),-1)+g*np.sum(SB*D3(SC),-1)+np.sum(SC*D3(SA),-1)
I=np.sum(dens[ins])*h*h; rad=np.hypot(X,Y)
cz=np.minimum(np.abs(X+1j*Y-zs[0]),np.abs(X+1j*Y-zs[1]))
Icore=np.sum(dens[ins&(cz<3*xi)])*h*h; Iin=np.sum(dens[ins&(rad<1.5*R)&(cz>=3*xi)])*h*h
print(f"g={g} R={R} rho={rr_*R:.2f} axis {np.degrees(ax):.0f} deg Rd={k}R: s={s:.3f} xi_e={xi:.3f}")
print(f"  continuum: I = {I.real:+.4f} {I.imag:+.4f}i; E3 amplitude |I|/(8 A_c) = {abs(I)/(8*A_c):.5f}, phase {np.degrees(np.angle(I)):.1f} deg;"
      f" shares: cores (< 3 xi) {abs(Icore)/abs(I):.2f}, skyrmion interior (< 1.5R, outside cores) {abs(Iin)/abs(I):.2f}")
# ---- (ii) lattice ----------------------------------------------------------------------------------------------------------
D=Disk(g,Rd); Jc=D.Jm.tocoo(); Ii,Jj,W=Jc.row,Jc.col,Jc.data
gsv=np.where((D.sub[Ii]!=0)&(D.sub[Jj]!=0),2*c*c-1,-c)
def lat(alpha,dl):
    ca,sa=np.cos(alpha),np.sin(alpha); d=D.pos-dl; qx=ca*d[:,0]+sa*d[:,1]; qy=-sa*d[:,0]+ca*d[:,1]
    FA,FB,FC=tex(qx,qy); S=np.where((D.sub==0)[:,None],FA,np.where((D.sub==1)[:,None],FB,FC))
    inn=np.hypot(*d.T)<rcut; mm=inn[Ii]&inn[Jj]
    return 0.5*np.sum(W[mm]*(np.sum(S[Ii[mm]]*S[Jj[mm]],1)-gsv[mm]))
rng=np.random.default_rng(2); sh=[u*np.array([1.,0])+v*np.array([.5,np.sqrt(3)/2]) for u,v in rng.random((8,2))]
al=np.radians(np.arange(0,120,10.)); tab=np.array([[lat(t,d) for d in sh] for t in al]); y=tab.mean(1)
M=np.stack([np.ones_like(al),np.cos(3*al),np.sin(3*al)],1); cf=np.linalg.lstsq(M,y,rcond=None)[0]
pa,pb=I.real/(8*A_c),I.imag/(8*A_c)
print(f"  lattice (8 shifts, 12 angles): cos 3a coefficient {cf[1]:+.5f}, sin 3a {cf[2]:+.5f}, amplitude {np.hypot(cf[1],cf[2]):.5f};"
      f" residual {np.std(M@cf-y):.5f}, spread over shifts {tab.std(1).mean():.5f}")
print(f"  formula: cos 3a {pa:+.5f}, sin 3a {pb:+.5f}, amplitude {np.hypot(pa,pb):.5f};  lattice/formula = {np.hypot(cf[1],cf[2])/np.hypot(pa,pb):.3f}")
print(f"RESULT g={g} R={R} A_lat={np.hypot(cf[1],cf[2]):.5f} A_formula={np.hypot(pa,pb):.5f} AxR={np.hypot(cf[1],cf[2])*R:.4f} core_share={abs(Icore)/abs(I):.2f}")
