"""Closed form of the third-order gradient term for a BP skyrmion with canting zeros.
With w = z/R, P = 1 + |w|^2, conformal tangent frame u = P d_w n (u.u = 0, u.ubar = 2):
  d_w n = u/P,  d_w u = -(wbar/P) u,  d_wbar u = (w/P) u - (2/P) n,
canting vector E = (1/2)(psi u + psibar ubar), psi = F e^{i chi} (F = s x core profile).  Then, up to total derivatives,
  n.d_w^3 E = -(1/P^2) d_w^2 (P psibar)   ->   Int n.d_w^3 E d^2w = -6 Int wbar^2 psibar / P^3 d^2w,
  E3 = -(3/A_c) Re Int n.d_z^3 E d^2r = (18/(A_c R)) Re Int wbar^2 psibar/(1+|w|^2)^3 d^2w.
London phase with zeros at w_j: e^{i chi} = e^{i psi0} prod (w - w_j)/|w - w_j|.  Two zeros at +-b e^{i alpha}:
  E3 = (18 s K(b)/(A_c R)) cos(psi0 + 4 alpha),  K(b) = Int vbar^2 (vbar^2 - b^2) f / (|v^2 - b^2| (1+|v|^2)^3) d^2v  (real, < 0).
So A = 18 s |K(b)|/(A_c R); point zeros at b = 0.67: K = -0.0597, A = 0.414 s a/R.
usage: python3 cubic_term_closed_form.py"""
import numpy as np
A_c=1.5*np.sqrt(3)
def K(b,xi_over_R=0.0,L=10.0,h=0.005):
    a=(np.arange(-int(L/h),int(L/h)+1)+0.5)*h; X,Y=np.meshgrid(a,a,indexing="ij"); v=X+1j*Y; vb=np.conj(v); F=np.ones_like(X)
    if xi_over_R>0:
        for z in (b,-b): F=F*np.tanh(np.abs(v-z)/(np.sqrt(2)*xi_over_R))
    return (np.sum(vb**2*(vb**2-b*b)/np.abs(v*v-b*b)*F/(1+np.abs(v)**2)**3)*h*h).real
if __name__=="__main__":
    print("point zeros:  b   K(b)   18|K|/A_c")
    for b in (0.3,0.5,0.6,0.67,0.8,1.0,1.5): k=K(b); print(f"  {b:4.2f}  {k:+.5f}  {18*abs(k)/A_c:.4f}")
    print("tanh cores, b = 0.67:  g  R  A (closed form)   A (grid integral of the full expression, cubic_term_map.py)")
    for g,R,tab in ((0.53,8,0.01253),(0.53,11,0.01040),(0.53,16,0.00772),(0.53,22,0.00577),(0.52,11,0.00800),(0.55,11,0.01383),(0.60,11,0.01907)):
        c=1/(2*g); s=np.sqrt(1-c*c); xi=0.5*np.sqrt(g/(2*g-1)); A=18*s*abs(K(0.67,xi/R))/(A_c*R); print(f"  {g}  {R:3d}  {A:.5f}   {tab:.5f}   ratio {A/tab:.3f}")
