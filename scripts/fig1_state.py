"""State and relative mode for Fig. 1 of the manuscript: the relaxed free state (skyrmion + two canting vortices) on the lattice
and the orbits of the three objects in the relative mode.
Writes data/defect_dynamics/fig1_state_g{g}_R{R}.npz with, for the sites within 2.4 R of the skyrmion centre:
  pos (x, y relative to the flux centre X0), sub (0 A, 1 B, 2 C), n (collinear axis, local), evec (unit canting vector, sign
  flipped on C so that it is continuous), amp (canting amplitude / its bulk value), X0, Z0 (vortex positions),
and for the relative mode (the mode with the largest |Z| among those with Re dZ/dX < 0 and |X| > 0.02):
  omega, X (flux centre), Z (dipole centre of the vortices), z1, z2 (amplitude centroids): complex (x, y) amplitude vectors;
  the orbit of a coordinate q is Re[q e^{i omega t}].
usage: python3 scripts/fig1_state.py g R [Rd/R=8] [nmodes=8]"""
import numpy as np, sys, os
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 8.; nm=int(sys.argv[4]) if len(sys.argv)>4 else 8
kap=0.005; ns=setup(g,R,k,kap); eq=equilibrium(ns); fr=frame(ns,eq); D=ns["D"]; S0,X0,Z0=eq["S0"],eq["X0"],eq["Z0"]
b0=fr["b0"]; Xf=np.array([(ns["cenA"].real@b0),(ns["cenA"].imag@b0)])/b0.sum()            # flux centre
n=D.local_n(S0); t=S0-np.sum(S0*n,1)[:,None]*n; ev=unit(t+1e-300); ev[ns["Cs"]]*=-1; amp=D.amp(S0,n)/D.sth
sel=np.hypot(*(D.pos-Xf).T)<2.4*R
best=None
for om,dS in slow_modes(D.Jm,S0,eq["idx"],nm,H0=eq["H0"],onz=eq["onz"],kap=kap,pz=eq["pz"]):
    m=measure(ns,eq,fr,dS); r=rat(m["Z"],m["X"]); nX=np.linalg.norm(m["X"]); nZ=np.linalg.norm(m["Z"])
    print(f"w {om:.5f} |X| {nX:.3f} |Z| {nZ:.3f} dZ/dX {r.real:+.2f}{r.imag:+.2f}i res {m['res']:.2f}")
    if r.real<0 and nX>0.02 and (best is None or nZ>best[2]): best=(om,m,nZ)
om,m,_=best; print(f"relative mode: w {om:.5f}  dZ/dX {rat(m['Z'],m['X']).real:+.2f}")
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","defect_dynamics",f"fig1_state_g{g}_R{int(R)}.npz")
np.savez_compressed(out,pos=(D.pos-Xf)[sel].astype(np.float32),sub=D.sub[sel].astype(np.int8),n=n[sel].astype(np.float32),
                    evec=ev[sel].astype(np.float32),amp=amp[sel].astype(np.float32),X0=Xf,Z0=Z0-Xf,omega=om,
                    X=m["X"],Z=m["Z"],z1=m["z1"],z2=m["z2"],g=g,R=R)
print("zeros at",np.round(Z0-Xf,2).tolist(),"written",os.path.basename(out))
