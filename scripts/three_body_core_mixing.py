"""Free three-body modes with the finite-core gyro mixing between the skyrmion (X) and the zeros (Z_k).

Point zeros:  Gamma = diag(G_X, G_v, G_v) J.  With canting cores of weight I = int (c(r) - c) d^2r that move with the zeros,
    Gamma_XX     = (G_X + sum_k kappa_k) J,            kappa_k = 2 I q_n(Z_k) / A_c,   q_n = 4 R^2/(rho^2 + R^2)^2
    Gamma_X,Zk   = (kappa_k/2) (-J + b^2 tau_k),       b = rho_k/R,  tau_k = r t + t r  (r, t: radial, tangential unit vectors at Z_k)
    Gamma_Zk,X   = -Gamma_X,Zk^T,   Gamma_Zk,Zk = G_v J
(the J parts keep the sum rule G_X + 2 G_v for a common translation; tau is the shear of the background flow of the
skyrmion, strain/(q_n/2) = b^2).  Energy: London, Hessian at the measured zero radius (as in free_three_body.py).
kappa is calibrated from the static excess of the skyrmion share at rho* = R/sqrt3 (gyro_share_excess.py), scaled by
q_n(rho)/q_n(rho*):  eps = sum_k kappa_k/(4 pi/A_c);  two values: cores + smooth part, and the full measured excess.
"""
import numpy as np
from scipy.linalg import eig

A_c = 1.5 * np.sqrt(3)
J = np.array([[0, -1.], [1, 0]])


def model(g, R, rho_z, eps):
    c = 1 / (2 * g)
    rho_n = g * (1 - c * c) / np.sqrt(3)
    GX, Gv = 4 * np.pi * (2 * c - 1) / A_c, 4 * np.pi * (1 - c) / A_c

    def london(q):
        X, z1, z2 = q[0:2], q[2:4], q[4:6]
        return 2 * np.pi * rho_n * (np.log(np.sum((z1 - X)**2) + R * R) + np.log(np.sum((z2 - X)**2) + R * R)) \
            - 2 * np.pi * rho_n * np.log(np.linalg.norm(z1 - z2))
    q0 = np.array([0, 0, rho_z, 0, -rho_z, 0.])
    h = 1e-3
    K = np.zeros((6, 6))
    I6 = np.eye(6) * h
    for i in range(6):
        for j in range(6):
            K[i, j] = (london(q0 + I6[i] + I6[j]) - london(q0 + I6[i] - I6[j]) - london(q0 - I6[i] + I6[j]) + london(q0 - I6[i] - I6[j])) / (4 * h * h)
    qs, q = 4 * R * R / (R * R / 3 + R * R)**2, 4 * R * R / (rho_z**2 + R * R)**2
    kap = 0.5 * eps * (4 * np.pi / A_c) * q / qs
    b2 = (rho_z / R)**2
    tau = np.array([[0, 1.], [1, 0]])              # zeros on the x axis: r = +-x, t = +-y
    Gam = np.zeros((6, 6))
    Gam[0:2, 0:2] = (GX + 2 * kap) * J
    for k in (1, 2):
        Gam[2 * k:2 * k + 2, 2 * k:2 * k + 2] = Gv * J
        M = 0.5 * kap * (-J + b2 * tau)
        Gam[0:2, 2 * k:2 * k + 2] = M
        Gam[2 * k:2 * k + 2, 0:2] = -M.T
    w, v = eig(K, 1j * Gam)
    out = []
    for kk in range(6):
        if np.isfinite(w[kk]) and w[kk].real > 1e-7 and abs(w[kk].imag) < 1e-6 * abs(w[kk].real):
            vv = v[:, kk]
            X = vv[0:2]; Zc = 0.5 * (vv[2:4] + vv[4:6]); Zd = 0.5 * (vv[2:4] - vv[4:6])
            ratio = (np.vdot(X, Zc) / np.vdot(X, X)).real if np.linalg.norm(X) > 1e-9 else np.nan
            out.append((w[kk].real, ratio, np.linalg.norm(Zd) / max(np.linalg.norm(Zc), 1e-30)))
    return sorted(out), -GX / (2 * Gv)


if __name__ == "__main__":
    # g, R, measured zero radius, lattice relative-mode frequency (free_three_body_output.txt), eps (cores+smooth, full) from gyro_share_excess_output.txt (RC = 3 xi_e)
    cases = [(0.53, 11, 7.37, 0.00605, 0.0070, 0.0094), (0.56, 11, 6.50, 0.00898, 0.0083, 0.0097),
             (0.56, 16, 9.30, 0.00436, 0.0047, 0.0060), (0.60, 11, 6.26, 0.01065, 0.0094, 0.0113)]
    print("# relative mode (common motion of the zeros against X): frequency and dZ_common/dX; differential mode listed apart")
    print("# g R rho | lattice w | eps: w_rel, dZ/dX (differential-mode w)")
    for g, R, rz, wl, e1, e2 in cases:
        line = f"{g:5.2f} {R:3d} {rz:5.2f} | {wl:.5f} |"
        for eps in (0.0, e1, e2):
            ms, r0 = model(g, R, rz, eps)
            rel = [m for m in ms if m[2] < 0.5]
            dif = [m for m in ms if m[2] >= 0.5]
            dw = f"{dif[-1][0]:.5f}" if dif else "none > 0"
            line += f" eps={eps:.4f}: {rel[-1][0]:.5f} {rel[-1][1]:+.2f} ({dw})" if rel else " (no relative mode)"
        print(line + f"   [point zeros: dZ/dX = {r0:+.2f}]")
