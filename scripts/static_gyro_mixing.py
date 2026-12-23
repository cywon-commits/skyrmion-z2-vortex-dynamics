"""Static measurement of the mixed gyro block between the skyrmion centre X and one zero Z_1.
A sites are held at -n_BP(r - X); B, C relax; the two zeros (at +-rho on the x axis) are held by soft Gaussian fields along n
(h0 exp(-|r - z|^2/w^2) on B, C sites) so that a zero can be shifted continuously.  Central differences in X and in the
centre of the first Gaussian give  Omega_ab = sum_i S_i . (d_a S_i x d_b S_i),  a, b in (Xx, Xy, Zx, Zy).
Prediction (claude/gradient-induced-moment, sec. 7), in the convention Omega_XxXy = -(G_X + 2 kappa):
    Omega_XiZj = (kappa/2) (eps_ij + b^2 tau_ij) r,    b = rho/R,  tau = xy + yx,   r = response of the zero to its pin
    antisymmetric part (O_xy - O_yx)/2 = r kappa/2,   symmetric part (O_xy + O_yx)/2 = r b^2 kappa/2,   O_xx = O_yy = 0
kappa is read from the same state: 2 kappa = -Omega_XxXy - (2c - 1)|G^A|;  r from Omega_ZxZy = -r^2 G_v (sign as Omega_XX).
usage: python3 static_gyro_mixing.py g R [Rd/R=5] [rho/R=0.577] [h0=0.3] [w=1.0] [d=0.2]"""
import numpy as np, sys
from scipy.optimize import minimize
from defect_dyn_common import *
g, R = float(sys.argv[1]), float(sys.argv[2])
k = float(sys.argv[3]) if len(sys.argv) > 3 else 5.
bz = float(sys.argv[4]) if len(sys.argv) > 4 else 1 / np.sqrt(3)
h0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
ws = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
dl = float(sys.argv[7]) if len(sys.argv) > 7 else 0.2
D = Disk(g, k * R); c = 1 / (2 * g); rs = bz * R
BCi = np.where(D.sub != 0)[0]; Am = D.sub == 0


def state(X, z1, Sinit=None):
    zs = [z1, np.array([-rs, 0.])]
    n = bp(D.pos, R, X)
    S = D.ansatz(R, [complex(*z) for z in zs], X) if Sinit is None else Sinit.copy()
    S[Am] = -n[Am]
    amp = sum(h0 * np.exp(-np.sum((D.pos - z)**2, 1) / ws**2) for z in zs)
    he = (amp[:, None] * n)[BCi]
    St = S.copy()

    def f(v):
        V = v.reshape(-1, 3); nr = np.linalg.norm(V, axis=1)[:, None]; u = V / nr; St[BCi] = u
        H = D.Jm @ St; Hf = H[BCi] - he
        return 0.5 * np.sum(St * H) - np.sum(he * u), ((Hf - np.sum(Hf * u, 1)[:, None] * u) / nr).ravel()
    r = minimize(f, S[BCi].ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=40000, maxfun=80000, gtol=1e-9, ftol=1e-17, maxcor=40))
    St[BCi] = unit(r.x.reshape(-1, 3))
    return St, float(np.abs(r.jac).max())


def locate(S, X, zguess, rad=2.5):
    """Zero of the canting order parameter psi = (+-)(S - (S.n) n).(e1 + i e2) (B: +, C: -) by a linear fit within rad."""
    n = bp(D.pos, R, X); xh = np.array([1., 0, 0])
    e1 = unit(xh - (n @ xh)[:, None] * n); e2 = np.cross(n, e1)
    sg = np.where(D.sub == 1, 1., -1.)
    psi = sg * (np.sum(S * e1, 1) + 1j * np.sum(S * e2, 1))
    z = np.array(zguess, float)
    for _ in range(3):
        m = (D.sub != 0) & (np.hypot(D.pos[:, 0] - z[0], D.pos[:, 1] - z[1]) < rad)
        Amat = np.stack([np.ones(m.sum()), D.pos[m, 0] - z[0], D.pos[m, 1] - z[1]], 1)
        co, *_ = np.linalg.lstsq(Amat, psi[m], rcond=None)
        Mm = np.array([[co[1].real, co[2].real], [co[1].imag, co[2].imag]])
        z = z - np.linalg.solve(Mm, [co[0].real, co[0].imag])
    return z


z0 = np.array([rs, 0.])
S0, res0 = state((0., 0.), z0)
zeq = locate(S0, (0., 0.), z0)
res = [res0]; dS = {}; dZ = {}
for name, (dX, dz) in dict(Xx=((dl, 0), (0, 0)), Xy=((0, dl), (0, 0)), Zx=((0, 0), (dl, 0)), Zy=((0, 0), (0, dl))).items():
    Sp, r1 = state(tuple(dX), z0 + np.array(dz), S0); Sm, r2 = state(tuple(-np.array(dX)), z0 - np.array(dz), S0)
    dS[name] = (Sp - Sm) / (2 * dl); res += [r1, r2]
    dZ[name] = (locate(Sp, tuple(dX), zeq) - locate(Sm, tuple(-np.array(dX)), zeq)) / (2 * dl)
Rz = np.stack([dZ["Zx"], dZ["Zy"]], 1)        # d(zero)/d(pin centre)
Rx = np.stack([dZ["Xx"], dZ["Xy"]], 1)        # d(zero)/dX at fixed pins
raw = {k_: v.copy() for k_, v in dS.items()}
Ri = np.linalg.inv(Rz)
dS["Zx"] = raw["Zx"] * Ri[0, 0] + raw["Zy"] * Ri[1, 0]
dS["Zy"] = raw["Zx"] * Ri[0, 1] + raw["Zy"] * Ri[1, 1]
dS["Xx"] = raw["Xx"] - dS["Zx"] * Rx[0, 0] - dS["Zy"] * Rx[1, 0]
dS["Xy"] = raw["Xy"] - dS["Zx"] * Rx[0, 1] - dS["Zy"] * Rx[1, 1]
print(f"zero at ({zeq[0]:.3f}, {zeq[1]:.3f}) (pin at {rs:.3f}, 0); d(zero)/d(pin) = {np.round(Rz, 3).tolist()}; d(zero)/dX = {np.round(Rx, 3).tolist()}")
print("  (derivatives below are converted to the zero's own position at fixed X, and to X at fixed zero 1)")
bz = np.hypot(*zeq) / R
Om = lambda a, b, m=slice(None): float(np.sum(S0[m] * np.cross(dS[a][m], dS[b][m])))
GA = Om("Xx", "Xy", Am); Gv = 4 * np.pi * (1 - c) / A_c
OXX = Om("Xx", "Xy"); kap = 0.5 * (-OXX - (2 * c - 1) * GA)
OZZ = Om("Zx", "Zy"); r = np.sqrt(max(-OZZ / Gv, 0))
O = {a + b: Om("X" + a, "Z" + b) for a in "xy" for b in "xy"}
print(f"g={g} R={R:g} Rd={k:g}R rho/R={bz:.3f} soft pins h0={h0} w={ws} d={dl}: max gradient {max(res):.1e}")
print(f"  G^A = {GA:+.4f};  Omega_XxXy = {OXX:+.4f}  ->  2 kappa/|G^A| = {2*kap/GA:+.4f}  (share excess with these pins)")
print(f"  Omega_ZxZy = {OZZ:+.4f}  (-G_v = {-Gv:+.4f})  ->  response r = {r:.3f}")
print(f"  Omega_XZ: xx {O['xx']:+.5f}  xy {O['xy']:+.5f}  yx {O['yx']:+.5f}  yy {O['yy']:+.5f}")
an, sy = 0.5 * (O['xy'] - O['yx']), 0.5 * (O['xy'] + O['yx'])
print(f"  antisymmetric part {an:+.5f}  prediction r kappa/2 = {r*kap/2:+.5f}   ratio {an/(r*kap/2):.2f}")
print(f"  symmetric part     {sy:+.5f}  prediction r b^2 kappa/2 = {r*bz*bz*kap/2:+.5f}   ratio {sy/(r*bz*bz*kap/2):.2f}")
