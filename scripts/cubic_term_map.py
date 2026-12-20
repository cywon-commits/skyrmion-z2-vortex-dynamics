"""Third-order gradient term E3 as a function of pair angle alpha and far canting phase psi (analytic texture, lattice fixed).
E3 = (1/(8 A_c)) Re I, I = Int [S_A.D^3 S_B + g S_B.D^3 S_C + S_C.D^3 S_A], D = d_x - i d_y (see cubic_gradient_term.py).
E3 is linear in the canting vector, so with the canting turned about the local n by psi:  I(alpha, psi) = e^{i psi} I+(alpha) + e^{-i psi} I-(alpha).
I+ and I- follow from psi = 0 and 90 deg.  Texture: BP n (invariant under the combined rotation), zeros at +-rho e^{i alpha}, core
amplitude tanh(r/(sqrt2 xi_e)); integral over r < 2.5 R on a grid h = 0.1 (the cores carry > 90%).
Printed: |I+|, |I-| and phases per alpha; E3(alpha, psi = 0) (far phase fixed in the lab), E3 minimised over psi, and the harmonics.
usage: python3 cubic_term_map.py g R [rho/R=0.67]"""
import numpy as np, sys
from defect_dyn_common import unit
g,R=float(sys.argv[1]),float(sys.argv[2]); rr_=float(sys.argv[3]) if len(sys.argv)>3 else 0.67
c=1/(2*g); s=np.sqrt(1-c*c); xi=0.5*np.sqrt(g/(2*g-1)); A_c=1.5*np.sqrt(3); SG=int(sys.argv[4]) if len(sys.argv)>4 else -1
h=0.1; rc=2.5*R; m=int(rc/h)+8; a=(np.arange(-m,m+1)+0.37)*h; X,Y=np.meshgrid(a,a,indexing="ij"); ins=X*X+Y*Y<rc*rc
r2=X*X+Y*Y; n=np.stack([2*R*X,2*R*Y,r2-R*R],-1)/(r2+R*R)[...,None]; xh=np.array([1.,0,0]); er=unit(xh-n[...,:1]*n); nu=np.cross(n,er); w=(X+1j*Y)/R
def D3(F):
    dx=lambda G: (np.roll(G,-1,0)-np.roll(G,1,0))/(2*h); dy=lambda G: (np.roll(G,-1,1)-np.roll(G,1,1))/(2*h)
    Dm=lambda G: dx(G)-1j*dy(G); return Dm(Dm(Dm(F.astype(complex))))
def Iof(alpha,psi):
    zs=[rr_*R*np.exp(1j*alpha),-rr_*R*np.exp(1j*alpha)]; num=np.ones_like(w); f=np.ones_like(X)
    for z in zs: num=num*(w-z/R); f=f*np.tanh(np.abs(X+1j*Y-z)/(np.sqrt(2)*xi))
    chi=SG*np.angle(num/(w*w-1))+psi; e=np.cos(chi)[...,None]*er+np.sin(chi)[...,None]*nu
    sl=(s*f)[...,None]; cl=np.sqrt(1-sl*sl); SA,SB,SC=-n,cl*n+sl*e,cl*n-sl*e
    d=np.sum(SA*D3(SB),-1)+g*np.sum(SB*D3(SC),-1)+np.sum(SC*D3(SA),-1); return np.sum(d[ins])*h*h
al=np.arange(0,180,15.); Ip=[]; Im=[]
for t in al:
    I0=Iof(np.radians(t),0.); I9=Iof(np.radians(t),np.pi/2); Ip.append((I0-1j*I9)/2); Im.append((I0+1j*I9)/2)
Ip,Im=np.array(Ip),np.array(Im); pre=1/(8*A_c)
print(f"g={g} R={R} rho={rr_*R:.2f} s={s:.3f} xi_e={xi:.3f} sign {SG}:  I(alpha,psi) = e^(i psi) I+ + e^(-i psi) I-")
print("  alpha   |I+|/(8A_c)  arg I+   |I-|/(8A_c)  arg I-    E3(psi=0)   E3 min over psi   psi_min")
E0=pre*(Ip+Im).real; K=Ip+np.conj(Im); Emin=-pre*np.abs(K); pmin=np.degrees(np.pi-np.angle(K))%360
for i,t in enumerate(al):
    print(f"  {t:5.0f}   {pre*abs(Ip[i]):.5f}    {np.degrees(np.angle(Ip[i])):7.1f}   {pre*abs(Im[i]):.5f}    {np.degrees(np.angle(Im[i])):7.1f}   {E0[i]:+.5f}    {Emin[i]:+.5f}        {pmin[i]:6.1f}")
ar=np.radians(al)
def harm(y,lab):
    M=np.stack([np.ones_like(ar)]+[f(mm*ar) for mm in (2,4,6) for f in (np.cos,np.sin)],1); cf=np.linalg.lstsq(M,y,rcond=None)[0]
    print(f"  {lab}: ptp {np.ptp(y):.5f}; "+", ".join(f"|U_{mm}| = {np.hypot(cf[1+2*i],cf[2+2*i]):.5f}" for i,mm in enumerate((2,4,6))))
harm(E0,"E3(alpha, psi=0)      "); harm(Emin,"E3 minimised over psi ")
print(f"RESULT g={g} R={R} ptp_psi0={np.ptp(E0):.5f} ptp_min={np.ptp(Emin):.5f} Ip={pre*np.abs(Ip).mean():.5f} Im={pre*np.abs(Im).mean():.5f}")
