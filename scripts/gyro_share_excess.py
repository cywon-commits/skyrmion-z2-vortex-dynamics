"""Where does the excess of the static skyrmion gyro share over 2c - 1 come from?

Reads static_gyro_g*_R*.npz (state S0 with zeros pinned at +-R/sqrt3 on the x axis, and the per-site
Berry-curvature density `dens` for shifting the skyrmion with the zeros held).
Local-moment picture: -(G^B + G^C) = sum_{B,C sites} c_i q_n(x_i) + (terms with grad c), c_i = S_i . n(x_i).
The excess over 2c G^A is split into
  smooth : sum (c_i - c) q_n outside discs of radius RC around the zeros,
  cores  : the same sum inside the discs (c -> 1 at a zero),
  rest   : measured excess minus both (the grad-c x connection terms),
and c_i - c outside the cores is compared with the gradient formula (|grad e|^2 - |grad n|^2)/(16 g).
usage: python3 gyro_share_excess.py [RC in units of xi_e, default 3]
"""
import glob, re, sys, os
import numpy as np
from scipy.spatial import cKDTree
from defect_dyn_common import bp

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "defect_dynamics")
RCX = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
print(f"# excess of the skyrmion share, in units of -G^A; core discs of radius {RCX} xi_e around the two zeros")
print("# g R Rd/R | measured (G_X/-G^A)-(2c-1) | smooth  cores  rest | formula smooth | rms(c_i-c) outside cores: lattice-vs-formula corr, slope")
for f in sorted(glob.glob(os.path.join(DATA, "static_gyro_g*_R*.npz"))):
    m = re.search(r"g([\d.]+)_R(\d+)", f)
    g, R = float(m[1]), float(m[2])
    d = np.load(f)
    pos, sub, S0, dens = d["pos"], d["sub"], d["S0"], d["dens"]
    c = 1 / (2 * g)
    xi = 0.5 * np.sqrt(g / (2 * g - 1))
    n = bp(pos, R)
    if np.mean(np.sum(n[sub == 0] * S0[sub == 0], 1)) > 0:
        n = -n                                   # convention S_A = -n
    GA = dens[sub == 0].sum()
    meas = -(dens[sub != 0].sum()) / GA - 2 * c
    r2 = np.sum(pos**2, 1)
    qn = 4 * R * R / (r2 + R * R)**2             # |q_n| per unit area; sum over a sublattice = integral / A_c
    A_c = 1.5 * np.sqrt(3)
    GAc = np.sum(qn[sub == 0])                   # same normalisation as |G^A| (finite disk included)
    rs = R / np.sqrt(3)
    dz = np.minimum(np.hypot(pos[:, 0] - rs, pos[:, 1]), np.hypot(pos[:, 0] + rs, pos[:, 1]))
    core = dz < RCX * xi
    ci = np.sum(S0 * n, 1)
    BC = sub != 0
    smooth = np.sum(((ci - c) * qn)[BC & ~core]) / GAc
    cores = np.sum(((ci - c) * qn)[BC & core]) / GAc
    # gradient formula with the measured e field (per sublattice, 6 same-sublattice neighbours at distance sqrt3)
    form = np.zeros(len(pos)); ok = np.zeros(len(pos), bool)
    for sb in (1, 2):
        idx = np.where(sub == sb)[0]
        e = S0[idx] - ci[idx, None] * n[idx]
        e /= np.linalg.norm(e, axis=1)[:, None]
        tr = cKDTree(pos[idx])
        dd, nb = tr.query(pos[idx], k=7)
        full = np.all(np.abs(dd[:, 1:] - np.sqrt(3)) < 1e-6, 1)
        ge2 = np.sum((e[nb[:, 1:]] - e[:, None, :])**2, axis=(1, 2)) / 9.0     # sum |de|^2 / (3 L^2), L^2 = 3
        form[idx] = (ge2 - 2 * qn[idx]) / (16 * g)
        ok[idx] = full
    sel = BC & ~core & ok
    fsm = np.sum((form * qn)[sel]) / GAc
    x, y = form[sel], (ci - c)[sel]
    w = qn[sel]
    corr = np.cov(x, y, aweights=w)[0, 1] / np.sqrt(np.cov(x, aweights=w) * np.cov(y, aweights=w))
    slope = np.sum(w * x * y) / np.sum(w * x * x)
    Rd = np.sqrt(r2.max()) / R
    print(f"{g:5.2f} {R:3.0f} {Rd:4.1f} | {meas:+.4f} | {smooth:+.4f} {cores:+.4f} {meas-smooth-cores:+.4f} | {fsm:+.4f} | {corr:+.3f} {slope:.3f}")
