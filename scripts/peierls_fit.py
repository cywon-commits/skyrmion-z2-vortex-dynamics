"""Peierls well of the canting zeros against the core size, and the free/pinned boundary g*(R).
Input: the RESULT lines of common_mode_scan.py (data/defect_dynamics/common_mode_scan_output.txt).  K_w is read twice per run
(from the share dZ/dX and from the frequency of the common mode); the geometric mean is fitted, the spread is the error bar.
Form [estimate]: the well is the lattice Fourier component of the core energy, so K_w/rho_n ~ A exp(-kappa xi_e) (or
A K0(kappa xi_e)); a core profile with its nearest complex singularity at r = i sqrt2 xi gives kappa = sqrt2 G, with
G = 4 pi/3 (B-C superlattice) -> 5.9 or G = 4 pi/sqrt3 (triangular lattice) -> 10.3.
lambda = K_w R^2/(2 pi rho_n) = (R^2/2 pi)(K_w/rho_n);  lambda = 1 gives xi*(R) = [ln A + ln(R^2/2 pi)]/kappa, i.e.
xi* grows like (2/kappa) ln R: the free-zero window g < g*(R) shrinks towards g = 1/2 only logarithmically.
usage: python3 peierls_fit.py [file]"""
import re, sys, numpy as np
from scipy.special import k0
from scipy.optimize import curve_fit, brentq
fn=sys.argv[1] if len(sys.argv)>1 else "../data/defect_dynamics/common_mode_scan_output.txt"
rows=[]
for l in open(fn):
    if l.startswith("RESULT"):
        d={k:float(v) for k,v in re.findall(r"(\S+)=([^\s]+)",l)}
        if np.isfinite(d["K_w(share)"]) and d["K_w(share)"]>0 and d["K_w(freq)"]>0: rows.append(d)
rows.sort(key=lambda d: (d["R"],d["g"]))
xi=np.array([d["xi_e"] for d in rows]); R=np.array([d["R"] for d in rows]); rho=np.array([d["rho_n"] for d in rows])
Ks=np.array([d["K_w(share)"] for d in rows]); Kf=np.array([d["K_w(freq)"] for d in rows]); Kw=np.sqrt(Ks*Kf)
print("  g     R   xi_e   K_w(share) K_w(freq)  K_w/rho_n   lambda")
for d,k in zip(rows,Kw):
    print(f"  {d['g']:.2f} {d['R']:4.0f}  {d['xi_e']:.3f}  {d['K_w(share)']:.5f}   {d['K_w(freq)']:.5f}   {k/d['rho_n']:.4f}    {k*d['R']**2/(2*np.pi*d['rho_n']):.2f}")
y=np.log(Kw/rho); p=np.polyfit(xi,y,1); res=y-np.polyval(p,xi)
print(f"fit K_w/rho_n = {np.exp(p[1]):.0f} exp(-{-p[0]:.2f} xi_e), rms {np.std(res):.2f} in ln (over a factor {Kw.max()/Kw.min():.0f} in K_w)")
f=lambda x,lnA,a: lnA+np.log(k0(a*x)); (lnA,a),_=curve_fit(f,xi,y,p0=[6,8])
print(f"fit K_w/rho_n = {np.exp(lnA):.0f} K0({a:.2f} xi_e), rms {np.std(y-f(xi,lnA,a)):.2f};  estimates sqrt2 G = 5.92 (G = 4pi/3), 10.26 (4pi/sqrt3)")
for Rv in sorted(set(R)):
    s=R==Rv; print(f"  R = {Rv:.0f}: mean ln residual {np.mean(res[s]):+.2f} ({s.sum()} points)")
gx=lambda x: 4*x*x/(8*x*x-1)                                   # g from xi_e = (1/2) sqrt(g/(2g - 1))
print("boundary lambda = 1:   R    xi*    g*      (lattice crossing)")
for Rv in (8,11,16,22,32,64):
    xs=(p[1]+np.log(Rv*Rv/(2*np.pi)))/(-p[0])
    cross=""
    s=np.where(R==Rv)[0]
    if len(s)>1:
        lam=Kw[s]*Rv**2/(2*np.pi*rho[s]); gg=np.array([rows[i]["g"] for i in s]); j=np.where((lam[:-1]<1)&(lam[1:]>=1))[0]
        if len(j): jj=j[0]; t=(np.log(1)-np.log(lam[jj]))/(np.log(lam[jj+1])-np.log(lam[jj])); cross=f"{gg[jj]+t*(gg[jj+1]-gg[jj]):.3f}"
    print(f"                    {Rv:3d}  {xs:.3f}  {gx(xs):.3f}   {cross}")
