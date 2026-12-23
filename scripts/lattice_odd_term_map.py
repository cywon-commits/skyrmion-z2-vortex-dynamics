"""All-order lattice anisotropy of the analytic texture as a function of pair angle alpha and far canting phase psi.
The analytic texture (exact BP n, London canting phase with zeros at +-b R e^{i alpha}, tanh cores, canting turned by psi) is laid
on the lattice without relaxation; the excess exchange energy (bonds inside r < Rd - 6) is averaged over random sub-cell shifts
and fitted to
   c0 + A cos(psi - 4 alpha) + A' cos(psi + 2 alpha) + even harmonics of (psi - alpha)  [the continuum energy of the ansatz].
n is exactly conformal here, so the third-order term gives A' = 0 (cubic_term_closed_form.py): an A' found on the lattice
comes from the higher odd orders of the gradient expansion.  Fifth order:
   sum_k (d_k.grad)^5 = (15/16) Re[e^{3 i th0} D^4 Dbar] = (15/16) Re[D^3 lap],
   E5 = -(3 s/(128 A_c)) Re Int n.D^3 lap e      (E3 = -(3 s/(8 A_c)) Re Int n.D^3 e),
and Dbar brings in the u component of the canting vector, hence a cos(psi + 2 alpha) term.
usage: python3 lattice_odd_term_map.py g R [b=0.67] [Rd/R=5] [nshift=8]"""
import numpy as np, sys
from defect_dyn_common import Disk, unit
g,R=float(sys.argv[1]),float(sys.argv[2]); b=float(sys.argv[3]) if len(sys.argv)>3 else 0.67
k=float(sys.argv[4]) if len(sys.argv)>4 else 5.; NSH=int(sys.argv[5]) if len(sys.argv)>5 else 8
c=1/(2*g); s=np.sqrt(1-c*c); xi=0.5*np.sqrt(g/(2*g-1)); Rd=k*R; rcut=Rd-6; SG=-1
def tex(x,y,alpha,psi):
    r2=x*x+y*y; n=np.stack([2*R*x,2*R*y,r2-R*R],-1)/(r2+R*R)[...,None]
    er=unit(np.array([1.,0,0])-n[...,:1]*n); w=(x+1j*y)/R; num=np.ones_like(w); f=np.ones_like(x)
    for z in (b*R*np.exp(1j*alpha),-b*R*np.exp(1j*alpha)): num=num*(w-z/R); f=f*np.tanh(np.abs(x+1j*y-z)/(np.sqrt(2)*xi))
    chi=SG*np.angle(num/(w*w-1))+psi; e=np.cos(chi)[...,None]*er+np.sin(chi)[...,None]*np.cross(n,er)
    sl=(s*f)[...,None]; cl=np.sqrt(1-sl*sl); return -n,cl*n+sl*e,cl*n-sl*e
D=Disk(g,Rd); Jc=D.Jm.tocoo(); Ii,Jj,W=Jc.row,Jc.col,Jc.data; gsv=np.where((D.sub[Ii]!=0)&(D.sub[Jj]!=0),2*c*c-1,-c)
rng=np.random.default_rng(3); sh=[u*np.array([1.,0])+v*np.array([.5,np.sqrt(3)/2]) for u,v in rng.random((NSH,2))]
masks=[]
for dl in sh:
    d=D.pos-dl; inn=np.hypot(*d.T)<rcut; masks.append((d,inn[Ii]&inn[Jj]))
def E(alpha,psi):
    tot=0.
    for d,mm in masks:
        FA,FB,FC=tex(d[:,0],d[:,1],alpha,psi); S=np.where((D.sub==0)[:,None],FA,np.where((D.sub==1)[:,None],FB,FC))
        tot+=0.5*np.sum(W[mm]*(np.sum(S[Ii[mm]]*S[Jj[mm]],1)-gsv[mm]))
    return tot/len(masks)
al=np.radians(np.arange(0,180,15.)); ps=np.radians(np.arange(0,360,30.))
T=np.array([[E(a,p) for p in ps] for a in al]); AL,PS=np.meshgrid(al,ps,indexing="ij"); a_,p_,y=AL.ravel(),PS.ravel(),T.ravel()
terms=[(1,4),(1,-2),(2,2),(4,4)]
M=[np.ones_like(a_)]
for m,kk in terms: M+=[np.cos(m*p_-kk*a_),np.sin(m*p_-kk*a_)]
M=np.stack(M,1); cf=np.linalg.lstsq(M,y,rcond=None)[0]; amp=[np.hypot(cf[1+2*i],cf[2+2*i]) for i in range(len(terms))]
print(f"g={g} R={R} b={b} Rd={k}R: s={s:.3f} xi_e={xi:.3f}; lattice, {NSH} shifts, 12 x 12 (alpha, psi)")
print("  "+", ".join(f"cos({m}psi{-kk:+d}alpha) {a:.5f}" for (m,kk),a in zip(terms,amp))+f"; residual {np.std(M@cf-y):.5f}; ptp {np.ptp(y):.4f}")
print(f"RESULT g={g} R={R} A={amp[0]:.5f} Ap={amp[1]:.5f} ratio={amp[1]/amp[0]:.3f} B2={amp[2]:.5f}")
