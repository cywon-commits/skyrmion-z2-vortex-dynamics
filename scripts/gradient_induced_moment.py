"""Gradient-induced net moment of the canted three-sublattice state (hard-mode response).

Checks, on exact lattice spiral states, the second-order-gradient formulas

    delta c   = (|grad e|^2 - |grad n|^2) / (16 g)          (moment along n: 2 delta c)
    eta       = (2 g^2 - 1) (grad n . grad e) / 4           (moment along e: 2 c eta)

which generalise the L-elimination of Dombre and Read (PRB 39, 6797, eq. 28) from g = 1
to the canted phase g > 1/2.  A spiral S_i(r) = Rot(z, q.r) s_i has body angular
velocity omega = q z; with n = -s_A at angle chi from z and e in the (z, n) plane,
omega.n = q cos(chi), omega.e = q sin(chi), so
    |grad e|^2 - |grad n|^2 = q^2 (cos^2 chi - sin^2 chi),  grad n . grad e = -q^2 sin chi cos chi.
The body vectors s_B, s_C are relaxed at fixed s_A and fixed azimuth of e (three hard modes).
Model: J_AB = J_AC = 1, J_BC = g, S = 1, a = 1.
"""
import numpy as np
from scipy.optimize import minimize

DEL = [np.array([np.cos(2 * np.pi * k / 3), np.sin(2 * np.pi * k / 3)]) for k in range(3)]


def energy_cell(sA, sB, sC, g, qvec):
    # pair (i -> j) neighbours sit at +DEL for cyclic (A->B, B->C, C->A), -DEL otherwise
    ph = np.array([qvec @ d for d in DEL])
    gam, kap = np.cos(ph).mean(), np.sin(ph).mean()
    z = np.array([0., 0., 1.])

    def pair(si, sj):
        # s_i . Rot(z, phi) s_j = s_i^z s_j^z + cos(phi) s_i_perp . s_j_perp - sin(phi) z . (s_i x s_j)
        return si[2] * sj[2] + gam * (si[:2] @ sj[:2]) - kap * (z @ np.cross(si, sj))
    return 3 * (pair(sA, sB) + g * pair(sB, sC) + pair(sC, sA))


def relax(g, q, chi, qdir=0.0):
    c = 1 / (2 * g)
    s = np.sqrt(1 - c * c)
    n = np.array([np.sin(chi), 0., np.cos(chi)])
    e0 = np.array([np.cos(chi), 0., -np.sin(chi)])          # e.z = -sin chi (sign convention below)
    y = np.array([0., 1., 0.])
    sA = -n
    qvec = q * np.array([np.cos(qdir), np.sin(qdir)])

    def build(p):
        th, eta, zeta = p          # canting, common in-plane rotation, common out-of-plane tilt
        sB = np.cos(th + eta) * n + np.sin(th + eta) * e0
        sC = np.cos(th - eta) * n - np.sin(th - eta) * e0
        sB = sB + zeta * y
        sC = sC + zeta * y
        return sB / np.linalg.norm(sB), sC / np.linalg.norm(sC)

    f = lambda p: energy_cell(sA, *build(p), g, qvec)
    r = minimize(f, [np.arccos(c), 0., 0.], method='BFGS', options={'gtol': 1e-13})
    sB, sC = build(r.x)
    m = sA + sB + sC
    return dict(c=0.5 * (sB + sC) @ n, m_e=m @ e0, m_y=m @ y, c0=c)


if __name__ == '__main__':
    print('# spiral check of gradient-induced moments; columns: g chi q | dc/q^2 lattice, formula | m_e/q^2 lattice, formula | m_y/q^2')
    for g in (0.53, 0.56, 0.62, 0.8, 1.0):
        c = 1 / (2 * g)
        for chi_deg in (0, 30, 60, 90):
            chi = np.radians(chi_deg)
            for q in (0.05, 0.1, 0.2):
                o = relax(g, q, chi)
                dc = (o['c'] - c) / q**2
                dc_f = (np.cos(chi)**2 - np.sin(chi)**2) / (16 * g)
                # with e0 chosen so that omega.e = -q sin chi: grad n . grad e = +q^2 sin chi cos chi
                me_f = 2 * c * (2 * g * g - 1) * (np.sin(chi) * np.cos(chi)) / 4
                print(f'{g:5.2f} {chi_deg:3d} {q:5.2f} | {dc:+.5f} {dc_f:+.5f} | {o["m_e"]/q**2:+.5f} {me_f:+.5f} | {o["m_y"]/q**2:+.2e}')
    # third order: out-of-plane moment m_perp = (1/24) Re[e2 . D^3 E], E = s e, e2 = n x e (= +y here).
    # On a spiral: m_perp = -(s/24) q^3 cos(3 phi_q) cos(chi).
    print('# out-of-plane moment; columns: g chi phi_q q | m_y/q^3 lattice, formula -(s/24) cos(3 phi_q) cos(chi)')
    for g in (0.53, 0.62, 1.0):
        s = np.sqrt(1 - 1 / (4 * g * g))
        for chi_deg, phi_deg in ((0, 0), (30, 0), (60, 0), (0, 20), (0, 30), (0, 60), (30, 45)):
            for q in (0.05, 0.1):
                o = relax(g, q, np.radians(chi_deg), np.radians(phi_deg))
                f = -(s / 24) * np.cos(3 * np.radians(phi_deg)) * np.cos(np.radians(chi_deg))
                print(f'{g:5.2f} {chi_deg:3d} {phi_deg:3d} {q:5.2f} | {o["m_y"]/q**3:+.5f} {f:+.5f}')
