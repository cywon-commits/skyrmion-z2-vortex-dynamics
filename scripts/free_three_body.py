"""Skyrmion and its two canting zeros all free: linear modes on the lattice versus the three-body gyro (Thiele) model.
Lattice: as linear_modes.py (all spins move, size constraint kappa (Phi - Phi0)^2/2, fixed edge ring) but with NO pins:
the zeros sit wherever the relaxation leaves them (lattice wells near rho_eq).  For each slow mode the orbits of the
skyrmion centre X (A_z-weighted centroid) and of the two zeros (Gaussian-weighted centroid in the canting amplitude) are read off by displacing
S0 + eps Re(dS e^{i theta}) at 8 phases.
Continuum three-body model (London energy, point gyros):
    E = 2 pi rho sum_i ln(|zeta_i - X|^2 + R^2) - 2 pi rho ln|zeta_1 - zeta_2|,   gyro G_X (skyrmion), G_v (each zero), same sense,
    G_X = 4 pi S (2c - 1)/A_c,  G_v = 4 pi S (1 - c)/A_c,  G_X + 2 G_v = 4 pi S/A_c (sum rule).
At rho* = R/sqrt3 the energy depends on X - Z only for a common zero shift Z, so the relative coordinate D = X - Z obeys a
two-body gyro problem with reduced gyro G_red = G_X 2G_v/(G_X + 2G_v):
    omega_rel = sqrt(K_xx K_yy)/G_red = omega_X (1 + G_X/(2 G_v)),   omega_X = sqrt(K_xx K_yy)/G_X (zeros pinned),
the zeros moving opposite to the skyrmion with amplitude ratio |dZ|/|dX| = G_X/(2 G_v) = (2c - 1)/(2(1 - c)), same sense.
The common translation (G_X X + 2 G_v Z)/(G_X + 2 G_v) and the pair breathing/rotation (rho, phi) are zero modes in the
continuum; on the lattice they are held by Peierls wells and the fixed edge.
usage: python3 free_three_body.py g R [Rd/R=8] [kappa=0.005] [nmodes=6]"""
import numpy as np, sys
from scipy.optimize import minimize
from defect_dyn_common import *
from lin_modes_core import slow_modes, sense
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 8.
kap=float(sys.argv[4]) if len(sys.argv)>4 else 0.005; nm=int(sys.argv[5]) if len(sys.argv)>5 else 6
D=Disk(g,k*R); A=D.sub==0; BC=~A; rs=R/np.sqrt(3); c=1/(2*g); A_c=3*np.sqrt(3)/2
n=bp(D.pos,R); S=D.ansatz(R,[rs+0j,-rs+0j]); S[A]=-n[A]
w=lambda Az: ((1+Az)/2)**2; Phi0=w(S[A,2]).sum()
mov=np.hypot(*D.pos.T)<k*R-2; idx=np.where(mov)[0]; St=S.copy()
def f(v):
    V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=D.Jm@St; dP=w(St[A,2]).sum()-Phi0
    H[A,2]+=kap*dP*(1+St[A,2])/2; Hf=H[idx]
    return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
r=minimize(f,S[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=100000,maxfun=200000,gtol=1e-10,ftol=1e-18,maxcor=40))
St[idx]=unit(r.x.reshape(-1,3)); S0=St.copy()
dP=w(S0[A,2]).sum()-Phi0; H0=D.Jm@S0; H0[A,2]+=kap*dP*(1+S0[A,2])/2
onz=np.zeros(D.N); onz[A]=kap*dP/2; pz=np.zeros(D.N); pz[A]=(1+S0[A,2])/2
def centre(S): ww=w(S[A,2]); return (ww[:,None]*D.pos[A]).sum(0)/ww.sum()
def zeros(S,prev,rad=3.0):
    # smooth zero locator: centroid of B, C sites within rad of the previous position with Gaussian weights in the
    # canting amplitude, w = exp(-(p/(0.35 s))^2) (no threshold kink, so small displacements respond linearly)
    p=D.amp(S,D.local_n(S)); out=[]
    for z in prev:
        sel=np.where(BC&(np.sum((D.pos-z)**2,1)<rad*rad))[0]; ww=np.exp(-(p[sel]/(0.35*D.sth))**2)
        out.append((ww[:,None]*D.pos[sel]).sum(0)/ww.sum())
    return np.array(out)
X0=centre(S0); Z0=np.array(D.track(D.amp(S0,D.local_n(S0)),[np.array([rs,0.]),np.array([-rs,0.])],rad=3.0))  # equilibrium zeros
for _ in range(5): Z0=zeros(S0,list(Z0))      # re-centre the windows on the smooth locator
GX=4*np.pi*(2*c-1)/A_c; Gv=4*np.pi*(1-c)/A_c; rho=g*(1-c*c)/np.sqrt(3)
KL=3*np.sqrt(2)*np.pi*rho/R**2; wX=KL/GX; wrel=wX*(1+GX/(2*Gv))
rz=[np.hypot(*(z-X0)) for z in Z0]
print(f"g={g} R={R} Rd={k}R free zeros: residual {np.abs((H0-np.sum(S0*H0,1)[:,None]*S0)[idx]).max():.1e}  X0=({X0[0]:.2f},{X0[1]:.2f})  "
      f"zeros at distance {rz[0]:.2f}, {rz[1]:.2f} (rho* = {rs:.2f})")
print(f"  three-body continuum: omega_X (pinned zeros) = {wX:.5f}, omega_rel (free zeros) = {wrel:.5f}, |dZ|/|dX| = {GX/(2*Gv):.2f} opposite, same sense")
for om,dS in slow_modes(D.Jm,S0,idx,nm,H0=H0,onz=onz,kap=kap,pz=pz):
    sc=0.05/np.abs(dS).max(); th=np.linspace(0,2*np.pi,8,endpoint=False); Xs=[];Zs=[]
    for t in th:
        Sx=unit(S0+sc*np.real(dS*np.exp(1j*t))); Xs.append(centre(Sx)-X0); Zs.append(zeros(Sx,list(Z0))-Z0)
    Xs=np.array(Xs); Zs=np.array(Zs); e=np.exp(-1j*th)
    cX=(Xs*e[:,None]).mean(0)*2; cZ=[(Zs[:,i,:]*e[:,None]).mean(0)*2 for i in range(2)]   # complex amplitudes (x, y)
    zc=0.5*(cZ[0]+cZ[1]); dz=0.5*(cZ[0]-cZ[1])
    corr=np.real(np.vdot(cX,zc))/(np.linalg.norm(cX)*np.linalg.norm(zc)+1e-30)
    sX="CCW" if sense(cX)>0 else "CW"; sZ=["CCW" if sense(z)>0 else "CW" for z in cZ]
    print(f"  omega {om:.5f}  |dX| {np.linalg.norm(cX):.3f} {sX}  zeros |dz1| {np.linalg.norm(cZ[0]):.3f} {sZ[0]}, |dz2| {np.linalg.norm(cZ[1]):.3f} {sZ[1]}  "
          f"common/X {np.linalg.norm(zc)/(np.linalg.norm(cX)+1e-30):.2f} (corr {corr:+.2f})  differential {np.linalg.norm(dz):.3f}")
