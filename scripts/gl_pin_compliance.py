"""Reads the gl_canting_stiffness.py lines and interprets the core term as the compliance of a point-pinned vortex core.
Picture: a skyrmion displacement X puts a force F_i = H_i X on each pinned zero (H_i: Hessian of the per-zero London potential
2 pi rho ln(|zeta - X|^2 + R^2), H_xx = 3 pi rho/(2R^2), H_yy = 3 pi rho/R^2 at rho* = R/sqrt3).  If the far-field vortex centre
can shift relative to the pin by delta = chi F, the energy relaxes by chi |F|^2/2 per zero, so K_aa = 2 H_aa (1 - chi H_aa),
u_aa ~ chi H_aa: the core term is anisotropic with u_yy/u_xx = H_yy/H_xx = 2, and chi rho/xi^2 should be a slowly varying number.
Per-axis image factors at Rd = 4R from london_disk_images.py: f_xx = 0.860, f_yy = 0.925.
usage: python3 gl_pin_compliance.py file"""
import sys, re, numpy as np
fx,fy=0.860,0.925
print(" R     h     rho*/xi  u_xx    u_yy   u_yy/u_xx   chi rho/xi^2 (xx)  (yy)")
for line in open(sys.argv[1]):
    m=re.search(r"R=([\d.]+) xi=([\d.]+) h=([\d.]+).*Kxx/L ([\d.]+) Kyy/L ([\d.]+)",line)
    if not m or "cov" in line: continue
    R,xi,h,kx,ky=map(float,m.groups()); rs=R/np.sqrt(3); ux,uy=fx/kx-1,fy/ky-1
    print(f"{R:5.1f} {h:.3f}  {rs/xi:5.2f}   {ux:.3f}  {uy:.3f}   {uy/ux:.2f}        {ux*2*rs*rs/(np.pi*xi*xi):.2f}            {uy*rs*rs/(np.pi*xi*xi):.2f}")
