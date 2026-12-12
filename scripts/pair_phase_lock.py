"""Is the pair axis locked to the far-field canting phase?  Combined-symmetry test.
In the continuum, rotating space by a about the skyrmion and spin by a about z maps the composite onto itself with the pair turned
by a and the far-field canting phase turned by a (the BP texture is invariant).  So the pair angle phi and the far phase theta_inf
can enter the energy only as phi - theta_inf (measured from the skyrmion's helicity).  The fixed edge ring holds theta_inf.
Test: start from the ansatz with the canting vector turned about n by a (edge ring included), relax, and read the pair axis.
Locking predicts phi(a) = phi(0) + a; a lattice origin of the orientation energy would keep phi(a) = phi(0) (mod 60 deg).
usage: python3 pair_phase_lock.py g R [Rd/R=5] [angles in deg ...]"""
import numpy as np, sys
from free3_common import *
g,R=float(sys.argv[1]),float(sys.argv[2]); k=float(sys.argv[3]) if len(sys.argv)>3 else 5.
angs=[float(a) for a in sys.argv[4:]] or [0.,30.,60.,90.,120.]
ns=setup(g,R,k); D,BC=ns["D"],ns["BC"]
print(f"g={g} R={R} Rd={k}R")
for a in angs:
    eq=equilibrium(ns,np.radians(a)); S0,X0=eq["S0"],eq["X0"]
    p=D.amp(S0,D.local_n(S0)); r=np.hypot(*(D.pos-X0).T); cand=np.where(BC&(r<2.5*R))[0]
    i1=cand[np.argmin(p[cand])]; far=cand[np.hypot(*(D.pos[cand]-D.pos[i1]).T)>4]; i2=far[np.argmin(p[far])]
    Z=ns["zeros_amp"](S0,[D.pos[i1],D.pos[i2]]); Z=ns["zeros_amp"](S0,list(Z))
    d=Z[0]-Z[1]; phi=np.degrees(np.arctan2(d[1],d[0]))%180; rr=[np.linalg.norm(z-X0) for z in Z]
    print(f"  far phase turned by {a:5.1f} deg: pair axis {phi:6.1f} deg (mod 180), zeros at {rr[0]:.2f}, {rr[1]:.2f} from the core;  "
          f"axis - phase = {(phi-a)%180:6.1f}")
