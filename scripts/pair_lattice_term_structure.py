"""(1) Symmetry structure of the lattice (third-order) term in the pair angle alpha and far canting phase psi, fitted to the held-edge
scan data (data/defect_dynamics/pair_psi_landscape_output.txt).
E3 is linear in the canting vector, so for the state at alpha = 0 with the canting turned by psi':  I = e^{i psi'} I_a + e^{-i psi'} I_b.
A state with the pair (and whatever deformation of n it carries) at alpha and far phase psi is the rigid combined rotation by alpha
of the alpha = 0 state with phase psi - alpha, and a rigid rotation multiplies I by e^{-3 i alpha}.  Hence exactly
  E3 = A cos(psi - 4 alpha + p_a) + A' cos(psi + 2 alpha + p_b).
For a conformal (BP) n only the ubar component enters (I_b = 0, cubic_term_closed_form.py): A' measures the non-conformal
deformation of n that turns with the pair.  The continuum shear coupling adds B cos(2(psi - alpha) + p_2).
(2) Zero radius b = rho_p/R from London + third-order term:  E(b) = 2 pi rho_n [2 ln(1 + b^2) - ln b] - 18 s |K(b)|/(A_c R).
usage: python3 pair_lattice_term_structure.py"""
import numpy as np, os
from cubic_term_closed_form import K, A_c
here=os.path.dirname(os.path.abspath(__file__)); rows=[]
for l in open(os.path.join(here,"..","data","defect_dynamics","pair_psi_landscape_output.txt")):
    s=l.split()
    if len(s)==7 and s[0] in ("0.0","20.0","45.0"):
        try: rows.append((float(s[3]),float(s[1]),float(s[2])))
        except ValueError: pass
r=np.array(rows); al=np.radians(r[:,0]); be=np.radians(r[:,1]); y=r[:,2]; print(len(r),"points (alpha = 0, 20, 45; psi = 0..330)")
def fit(terms,lab):
    M=[np.ones_like(al)]
    for (m,k) in terms: M+=[np.cos(m*be-k*al),np.sin(m*be-k*al)]
    M=np.stack(M,1); c=np.linalg.lstsq(M,y,rcond=None)[0]
    print(f"{lab}: "+", ".join(f"cos({m}psi{-k:+d}alpha) {np.hypot(c[1+2*i],c[2+2*i]):.4f}" for i,(m,k) in enumerate(terms))+f"; residual {np.std(M@c-y):.5f}")
fit([(1,4),(2,2)],"A + B         "); fit([(1,3),(2,2)],"k = 3 + B     "); fit([(1,4),(1,-2),(2,2)],"A + A' + B    ")
fit([(1,4),(1,-2),(2,2),(2,8),(2,-4)],"A + A' + B + (2psi-8alpha) + (2psi+4alpha)")
print("\nzero radius b = rho_p/R (London alone: 1/sqrt 3 = 0.577)")
bs=np.linspace(0.45,0.95,26)
for (g,R),bm in {(0.52,11):7.93/11,(0.53,11):7.40/11,(0.54,11):6.95/11,(0.55,11):6.99/11,(0.53,8):5.86/8,(0.53,16):10.01/16}.items():
    c=1/(2*g); s=np.sqrt(1-c*c); rho=g*s*s/np.sqrt(3); xi=0.5*np.sqrt(g/(2*g-1))
    Kb=np.array([abs(K(b,xi/R,L=8,h=0.01)) for b in bs]); E=2*np.pi*rho*(2*np.log(1+bs**2)-np.log(bs))-18*s*Kb/(A_c*R)
    i=np.argmin(E); p=np.polyfit(bs[i-1:i+2],E[i-1:i+2],2); print(f"  g={g} R={R:2d}: predicted {-p[1]/(2*p[0]):.3f}, measured {bm:.3f}")
