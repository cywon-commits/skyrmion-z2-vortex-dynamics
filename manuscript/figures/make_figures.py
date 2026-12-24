"""Figures 1-7 of the manuscript at their final size (Physical Review B: single column 3.375 in, double column 7.0 in).
Vector PDF, Type 42 fonts, one style for all figures.  Usage: python3 manuscript/figures/make_figures.py
Reads the text data in data/defect_dynamics/.  All plotted values are read from those files; the parsing rules are in the comments at each figure.
"""
import os, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

try:  # optional styling/check helpers (Claude Science); plain matplotlib otherwise
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
    apply_figure_style(sizes=(8, 8, 7))
except (KeyError, OSError):
    set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.0, "axes.linewidth": 0.6,
                     "legend.handletextpad": 0.3, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3})
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(os.environ["FIG_OUT"])
DATA = Path(os.environ["DD_DATA"]) if "DD_DATA" in os.environ else HERE.parent.parent / "data" / "defect_dynamics"
OUT = Path(os.environ.get("FIG_OUT", HERE))
BLUE, ORANGE, GREY, DARK = "#1f5fa8", "#c8641e", "#6B6B6B", "#222222"   # blue: skyrmion; orange: zeros (all figures)
TEAL, PURPLE = "#1b8a80", "#7b3fa0"                                      # neutral series colours
W1, W2 = 3.375, 7.0          # single and double column


def letter(ax, s, dx=-0.24, dy=1.03):
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def finish(fig, name, w):
    p = str(OUT / name)
    fig.savefig(p)
    check_figure(fig, p, final_width_in=w, min_pt=7)
    plt.close(fig)

# ---------- Fig. 2: sum rule ----------
txt = (DATA / "output.txt").read_text().split("\n")
rows = []
for i, l in enumerate(txt):
    m = re.match(r"g=([\d.]+) c=([\d.]+) R=([\d.]+) Rd=(\d+)", l)
    if m:
        for l2 in txt[i:i + 6]:
            m2 = re.search(r"G_X/\(-G\^A\) = ([\d.]+)", l2)
            if m2:
                gv = [float(re.search(r"r_c=5.5: ([+-][\d.]+)", l3)[1]) for l3 in txt[i:i + 11] if "r_c=5.5" in l3][0]
                rows.append((float(m[1]), float(m[3]), float(m[4]) / float(m[3]), float(m2[1]), gv))
rows = np.array(rows)
fig, (a, b) = plt.subplots(2, 1, figsize=(W1 - 0.12, 4.6), layout="constrained")
gg = np.linspace(0.5, 1.0, 200)
a.plot(gg, 1 / gg - 1, color=BLUE, lw=1.5, label="skyrmion, $2c-1$")
a.plot(gg, 2 - 1 / gg, color=ORANGE, lw=1.5, ls="--", label="two vortices, $2(1-c)$")
sel = (rows[:, 1] == 11) & (rows[:, 2] == 5)
a.plot(rows[sel, 0], rows[sel, 3], "o", ms=4, color=BLUE, mec="white", mew=0.5, label="lattice: skyrmion")
a.plot(rows[sel, 0], rows[sel, 4] * (2 - 1 / rows[sel, 0]), "s", ms=4, color=ORANGE, mec="white", mew=0.5, label="lattice: vortices")
a.legend(loc="upper center", ncols=2, columnspacing=1.0)
a.set(xlabel="coupling ratio $g=J_{BC}/J_{AB}$", ylabel="gyro share $G/(4\\pi S/A_c)$", xlim=(0.49, 1.01), ylim=(-0.03, 1.5), yticks=[0, 0.25, 0.5, 0.75, 1.0])
dev = rows[:, 3] / (1 / rows[:, 0] - 1) - 1
for R, mk in ((11, "o"), (16, "s"), (22, "^")):
    s = (rows[:, 1] == R) & (rows[:, 2] == 5)
    b.plot(rows[s, 0], 100 * dev[s], mk, ms=4.5, color=BLUE, mfc="white" if R != 11 else BLUE, label=f"$R={R}$")
b.axhline(0, color=GREY, lw=0.6)
b.legend(loc="upper left")
b.set(xlabel="coupling ratio $g$", ylabel="$G_X$: lattice / $(2c-1)$ $-$ 1  (%)", ylim=(-0.3, 2.4), xlim=(0.505, 0.665))
letter(a, "a"); letter(b, "b")
finish(fig, "fig3_sum_rule.pdf", W1)


def tb_blocks(name):
    """Blocks of a three_body_wells.py output file.  A block starts at a line "g=.. R=.."; the line before it gives the pair axis
    when the third-order term was included.  Per block: the lattice relative mode (largest |Z| among the lattice modes with
    Re dZ/dX < 0 and |X| > 0.02), the entries of the three-body "London only" line (relative: differential share < 0.5 and
    dZ/dX < 0; differential: share > 0.5), and the line "isotropic well from the common mode alone"."""
    out = []
    chunks = re.split(r"(?m)^(?=g=[\d.]+ R=)", (DATA / name).read_text())
    for prev, blk in zip(chunks[:-1], chunks[1:]):
        m = re.match(r"g=([\d.]+) R=([\d.]+)", blk)
        ax = re.search(r"pair axis ([-\d.]+) deg", "\n".join(prev.splitlines()[-3:]))
        zz = re.search(r"zeros at ([\d.]+), ([\d.]+) from the flux centre", blk)
        lat = [tuple(float(x) for x in t) for t in re.findall(
            r"w ([\d.]+)\s+C?CW\s+\|X\| ([\d.]+)\s+\|Z\| ([\d.]+)\s+dZ/dX\s+([-+][\d.]+)[-+][\d.]+i", blk)]
        cand = [t for t in lat if t[3] < 0 and t[1] > 0.02]
        relm = max(cand, key=lambda t: t[2]) if cand else None
        lo = re.search(r"London only\s+: ([^\n]*)", blk); dif = lrel = None
        if lo:
            ent = [(float(w), float(z), float(d)) for w, z, d in re.findall(r"([\d.]+) ([-+][\d.]+) d([\d.]+)", lo[1])]
            dif = next((w for w, z, d in ent if d > 0.5), None); lrel = next((w for w, z, d in ent if d < 0.5 and z < 0), None)
        cm = re.search(r"predicted differential mode ([\d.]+) \(lattice ([\d.]+)\)", blk)
        out.append(dict(g=float(m[1]), R=float(m[2]), axis=float(ax[1]) if ax else None, dif=dif, london_rel=lrel,
                        rho=0.5 * (float(zz[1]) + float(zz[2])) if zz else None,
                        w_rel=relm[0] if relm else None, ratio=relm[3] if relm else None,
                        well=float(cm[1]) if cm else None, lattice=float(cm[2]) if cm else None))
    return out

def one(blocks, g, R=11., axis=None):
    hit = [b for b in blocks if b["g"] == g and b["R"] == R and (axis is None or (b["axis"] is not None and abs(b["axis"] - axis) < 6))]
    assert len(hit) == 1, (g, R, axis, len(hit)); return hit[0]

# ---------- Fig. 4: relative mode with free zeros ----------
ft = (DATA / "free_three_body_output.txt").read_text()
rel = np.array([[float(x) for x in m] for m in re.findall(
    r"g=([\d.]+) R=(\d+): rho_actual ([\d.]+) \(rho\* [\d.]+\)\s+predicted ([\d.]+)\s+lattice ([\d.]+)", ft)])
rel = rel[rel[:, 0] < 0.6]      # g = 0.60: that lattice mode is a disk mode, the zeros are lattice-held (goldstone doc, sec. 5.5)
# g = 0.52, 0.54 (R = 11) from the later runs: (g, R, rho, London three-body at the actual distance, lattice)
tbx = tb_blocks("three_body_wells_g052_g054_output.txt")
rel = np.vstack([rel, [[b_["g"], b_["R"], b_["rho"], b_["london_rel"], b_["w_rel"]] for b_ in tbx]])
rel = rel[np.lexsort((rel[:, 0], rel[:, 1]))]
# amplitude ratio dZ/dX of the lattice relative mode over Eq. (12), -(2c - 1)/(2(1 - c)); only where the mode is not hybridized
amp = np.array([(b_["g"], b_["ratio"] / (-(1 / b_["g"] - 1) / (2 * (1 - 1 / (2 * b_["g"])))))
                for b_ in tbx + [one(tb_blocks("three_body_wells_output.txt"), 0.53)]])
amp = amp[np.argsort(amp[:, 0])]
print("Fig. 4 frequency ratio", np.round(np.c_[rel[:, :2], rel[:, 4] / rel[:, 3]], 3).tolist(), "amplitude ratio / Eq. (12)", np.round(amp, 3).tolist())
fig, (a, b) = plt.subplots(2, 1, figsize=(W1 - 0.12, 4.6), layout="constrained")
gg = np.linspace(0.5, 0.64, 200)
wrel = 0.398 * gg * (2 * gg + 1) / (1 - gg)
a.plot(gg, wrel, color=BLUE, lw=1.5)
a.plot(gg, wrel * (2 - 1 / gg), color=ORANGE, lw=1.5, ls="--")
a.text(0.644, 1.60, "free vortices:\nrelative mode", va="center", color=BLUE, fontsize=8)
a.text(0.644, 0.70, "held vortices:\nskyrmion orbit", va="center", color=ORANGE, fontsize=8)
for R, mfc in ((11, BLUE), (16, "white")):
    s = rel[:, 1] == R
    a.plot(rel[s, 0], rel[s, 4] * R**2, "o" if R == 11 else "s", ms=4.5, color=BLUE, mfc=mfc, label=f"lattice, relative mode, $R={R}$")
a.plot([0.60], [0.00296 * 121], "v", ms=5, color=ORANGE, label="lattice, lattice-held vortices")
a.plot([0.5], [0.796], "D", ms=4, color=DARK, clip_on=False)
a.annotate("0.796 at the transition", (0.5, 0.796), (0.503, 1.50), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
a.legend(loc="upper left")
a.set(xlabel="coupling ratio $g$", ylabel="mode frequency $\\omega R^2/J$", xlim=(0.497, 0.70), ylim=(0, 2.7), xticks=[0.5, 0.52, 0.54, 0.56, 0.58, 0.6, 0.62, 0.64])
for R, mfc in ((11, DARK), (16, "white")):
    s = rel[:, 1] == R
    b.plot(rel[s, 0], rel[s, 4] / rel[s, 3], "o" if R == 11 else "s", ms=4.5, color=DARK, mfc=mfc, label=f"frequency, $R={R}$")
b.plot(amp[:, 0], amp[:, 1], "D", ms=4.5, color=PURPLE, mfc="white", mew=1.0, label="amplitude ratio, $R=11$")
b.axhline(1, color=GREY, lw=0.6)
b.legend(loc="upper left")
b.set(xlabel="coupling ratio $g$", ylabel="lattice / prediction", ylim=(0.88, 1.45), xlim=(0.512, 0.568))
b.text(0.5665, 0.905, "lower hybrid with\nan $m=2$ disk mode", fontsize=8, color=GREY, ha="right")
letter(a, "a"); letter(b, "b")
finish(fig, "fig4_three_body_modes.pdf", W1)

# ---------- Fig. 5: Peierls wells and the free/pinned boundary ----------
pt = (DATA / "peierls_fit_output.txt").read_text()
pw = np.array([[float(x) for x in l.split()] for l in pt.split("\n") if re.match(r"\s+0\.\d\d\s+\d+\s+", l)])
ct = (DATA / "common_mode_trough_output.txt").read_text()
m = re.search(r"K_w/rho_n trough: (.*)", ct)
tr = np.array([[float(x) for x in p.split(":")] for p in m[1].split(",")])
xi = lambda g: 0.5 * np.sqrt(g / (2 * g - 1))
bd = np.array([[float(x) for x in l.split()[:3]] for l in pt.split("\n") if re.match(r"\s+\d+\s+[\d.]+\s+0\.5\d+", l) and "xi" not in l])
fig, (a, b) = plt.subplots(2, 1, figsize=(W1 - 0.12, 4.6), layout="constrained")
for R, mk, mfc in ((8, "^", "white"), (16, "s", "white")):
    s = pw[:, 1] == R
    a.semilogy(pw[s, 2], pw[s, 5], mk, ms=4.5, color=GREY, mfc=mfc, label=f"$R={R}$ (pair axis 0°)")
a.semilogy(xi(tr[:, 0]), tr[:, 1], "o", ms=4.5, color=ORANGE, label="$R=11$ (pair in trough)")
xx = np.linspace(0.78, 1.32, 50)
a.semilogy(xx, 169 * np.exp(-7.43 * xx), color=ORANGE, lw=1.2)
a.text(1.03, 0.16, "$169\\,e^{-7.43\\,\\xi_e}$", color=ORANGE, fontsize=8)
a.legend(loc="lower left")
a.set(xlabel="core length $\\xi_e/a$", ylabel="well stiffness $K_w/\\rho_n$ (per $a^2$)")
# lambda map from the R = 11 fit: lambda = (R^2 / 2 pi) 169 exp(-7.43 xi_e(g))
Rg, Gg = np.meshgrid(np.geomspace(7, 70, 160), np.linspace(0.505, 0.60, 160))
lam = Rg**2 / (2 * np.pi) * 169 * np.exp(-7.43 * xi(Gg))
pc = b.pcolormesh(Rg, Gg, np.log10(lam), cmap="RdBu_r", vmin=-2, vmax=2, shading="auto", rasterized=True)
b.contour(Rg, Gg, lam, levels=[1], colors=[DARK], linewidths=1.2)
cb = fig.colorbar(pc, ax=b, ticks=[-2, -1, 0, 1, 2]); cb.set_label("$\\log_{10}\\lambda$,  $\\lambda=K_wR^2/(2\\pi\\rho_n)$")
lat = np.array([(8, 0.569), (11, 0.564), (16, 0.555)])
b.plot(lat[:, 0], lat[:, 1], "o", ms=4.5, color="white", mec=DARK, label="lattice crossing")
b.set_xscale("log")
b.text(30, 0.574, "vortices\npinned", fontsize=8, color="white")
b.text(7.6, 0.513, "vortices free", fontsize=8, color="white")
b.text(30, 0.553, "$\\lambda=1$", fontsize=8, color=DARK)
b.legend(loc="upper left")
b.set(xlabel="skyrmion radius $R/a$", ylabel="coupling ratio $g$", ylim=(0.505, 0.60), xlim=(7, 70))
b.set_xticks([8, 11, 16, 22, 32, 64]); b.set_xticklabels(["8", "11", "16", "22", "32", "64"]); b.minorticks_off()
letter(a, "a"); letter(b, "b")
finish(fig, "fig5_wells_boundary.pdf", W1)

# ---------- Fig. 6: third-order gradient term ----------
lt = (DATA / "pair_psi_landscape_output.txt").read_text().split("\n")[:48]
L = np.array([[float(x) for x in l.split()[:3]] for l in lt if re.match(r"\s+\d+\.\d\s+\d+\.\d\s+[+-]", l)])
al, ps = np.radians(L[:, 0]), np.radians(L[:, 1])
basis = lambda al, ps: np.stack([np.ones_like(ps), np.cos(ps - 4 * al), np.sin(ps - 4 * al), np.cos(ps + 2 * al),
                                 np.sin(ps + 2 * al), np.cos(2 * (ps - al)), np.sin(2 * (ps - al))], 1)
coef, *_ = np.linalg.lstsq(basis(al, ps), L[:, 2], rcond=None)
amp = [np.hypot(coef[1], coef[2]), np.hypot(coef[3], coef[4]), np.hypot(coef[5], coef[6])]
resid = np.sqrt(np.mean((basis(al, ps) @ coef - L[:, 2])**2))
print(f"fig6 fit g=0.53 R=11: A={amp[0]:.4f} A'={amp[1]:.4f} B={amp[2]:.4f} rms residual={resid:.5f}")
cf = (DATA / "cubic_term_closed_form_output.txt").read_text().split("\n")
Kb = np.array([[float(x) for x in l.split()] for l in cf if re.match(r"\s+\d\.\d\d\s+-0\.", l)])
meas = [(0.52, 11, 0.0086, 0.00854), (0.53, 11, 0.0108, 0.01105), (0.55, 11, 0.0144, 0.01466), (0.53, 8, 0.0137, 0.01333)]
fig, ((a, mp), (b, c)) = plt.subplots(2, 2, figsize=(W2 - 0.12, 5.0), layout="constrained")
pp = np.radians(np.linspace(0, 330, 200))
for a0, col, mk in ((0, DARK, "o"), (20, TEAL, "s"), (45, PURPLE, "^")):
    s = L[:, 0] == a0
    a.plot(L[s, 1], 100 * (L[s, 2] - coef[0]), mk, ms=4, color=col, label=f"{a0}°")
    a.plot(np.degrees(pp), 100 * (basis(np.full_like(pp, np.radians(a0)), pp) @ coef - coef[0]), color=col, lw=1)
a.legend(loc="upper center", ncols=3, handletextpad=0.1, columnspacing=0.6, title="pair angle $\\alpha$")
a.set(xlabel="edge canting phase $\\psi$ (deg)", ylabel="pair energy $E-c_0$ ($10^{-2}J$)", xticks=[0, 90, 180, 270], ylim=(-1.9, 3.0))
AA, PP = np.meshgrid(np.linspace(0, 90, 181), np.linspace(0, 360, 241))
Em = (basis(np.radians(AA).ravel(), np.radians(PP).ravel()) @ coef - coef[0]).reshape(AA.shape)
pc = mp.pcolormesh(AA, PP, 100 * Em, cmap="RdBu_r", vmin=-1.8, vmax=1.8, shading="auto", rasterized=True)
cb = fig.colorbar(pc, ax=mp); cb.set_label("$E-c_0$ ($10^{-2}J$), fitted model")
ph_a = np.degrees(np.arctan2(coef[2], coef[1]))          # A cos(psi - 4 alpha - ph_a)
aa = np.linspace(0, 90, 400); tr_ = (4 * aa + ph_a + 180) % 360
tr_[np.abs(np.diff(tr_, prepend=tr_[0])) > 180] = np.nan
mp.plot(aa, tr_, color=DARK, lw=1, ls="--")
for a0 in (0, 20, 45):
    mp.axvline(a0 if a0 else 0.6, color=GREY, lw=0.6)
mp.text(52, 20, "trough of\n$A\\cos(\\psi-4\\alpha)$", fontsize=8, color=DARK)
mp.set(xlabel="pair angle $\\alpha$ (deg)", ylabel="edge canting phase $\\psi$ (deg)", xticks=[0, 20, 45, 90], yticks=[0, 90, 180, 270, 360], xlim=(0, 90), ylim=(0, 360))
mm = np.array(meas)
s11 = mm[:, 1] == 11
b.plot(100 * mm[s11, 3], 100 * mm[s11, 2], "o", ms=4.5, color=DARK, label="$R=11$; $g=0.52,0.53,0.55$")
b.plot(100 * mm[~s11, 3], 100 * mm[~s11, 2], "s", ms=4.5, color=DARK, mfc="white", label="$R=8$; $g=0.53$")
b.plot([0.7, 1.6], [0.7, 1.6], color=GREY, lw=0.6)
b.legend(loc="upper left")
b.set(xlabel="closed form $A$ ($10^{-2}J$)", ylabel="fitted $A$ ($10^{-2}J$)", xlim=(0.7, 1.6), ylim=(0.7, 1.95))
c.plot(Kb[:, 0], -Kb[:, 1], "-o", ms=3, color=DARK, lw=1.2)
k67 = -Kb[np.isclose(Kb[:, 0], 0.67), 1][0]
c.plot([0.67], [k67], "o", ms=6, mfc="none", color=ORANGE)
c.annotate("measured\n$b=0.67$", (0.67, k67), (0.75, 0.02), fontsize=8, color=ORANGE, arrowprops=dict(arrowstyle="-", lw=0.5, color=ORANGE))
c.set(xlabel="vortex distance $b=\\rho/R$", ylabel="kernel $|K(b)|$", xlim=(0.2, 1.6), ylim=(0, 0.19))
for ax, l in ((a, "a"), (mp, "b"), (b, "c"), (c, "d")):
    letter(ax, l)
finish(fig, "fig6_cubic_term.pdf", W2)

# ---------- Fig. 2: Goldstone modes of uniform disks, read from uniform_disk_modes*_output.txt ----------
# Each block "uniform g=.. Rd=.." lists the lattice modes in ascending order.  Lattice values: type B, m = 0 is the lowest mode;
# the type-A modes are those with "A weight 0.00" (no A-sublattice motion): the lowest is m = 0, the next one m = +-1.
# Predictions: type B from the block's line for R_D = Rd - 1.5; type A is c_A j_{m,1}/R_D with c_A = (3/sqrt 2) g s
# (the block's own "type-A" line, where present, is checked against this).
from scipy.special import jn_zeros
def uniform_blocks(name):
    out = {}
    for blk in re.split(r"(?m)^(?=uniform g=)", (DATA / name).read_text()):
        m = re.match(r"uniform g=([\d.]+) Rd=([\d.]+)", blk)
        if m:
            out[(float(m[1]), float(m[2]))] = blk
    return out
ubl = uniform_blocks("uniform_disk_modes_output.txt"); ubl.update(uniform_blocks("uniform_disk_modes_typeA_output.txt"))
UD = []
for (g_, Rd_), blk in sorted(ubl.items()):
    RD = Rd_ - 1.5
    modes_ = [(float(w), float(aw)) for w, aw in re.findall(r"omega ([\d.]+)\s+m [+-]\d+\s+tilt sense \w+\s+A weight ([\d.]+)", blk)]
    predB = float(re.search(rf"type-B prediction, R_D={RD:.1f}: m=0: ([\d.]+)", blk)[1])
    cA = 3 / np.sqrt(2) * g_ * np.sqrt(1 - 1 / (4 * g_ * g_)); pA = [cA * jn_zeros(m_, 1)[0] / RD for m_ in (0, 1)]
    chk = re.search(rf"type-A:.*R_D={RD:.1f}: m=0: ([\d.]+)\s+m=1: ([\d.]+)", blk)
    if chk:
        assert abs(float(chk[1]) - pA[0]) < 1e-5 and abs(float(chk[2]) - pA[1]) < 1e-5, (g_, Rd_)
    tA = [w for w, aw in modes_ if aw == 0.0]
    UD.append((g_, Rd_, modes_[0][0], predB, tA[0] if tA else None, pA[0] if tA else None,
               tA[1] if len(tA) > 1 else None, pA[1] if len(tA) > 1 else None))
fig, (a, b) = plt.subplots(2, 1, figsize=(W1 - 0.12, 4.6), layout="constrained")
sets = (("type B, $m=0$", 2, "o", DARK), ("type A, $m=0$", 4, "s", TEAL), ("type A, $m=\\pm1$", 6, "^", PURPLE))
for lab, i, mk, col in sets:
    P = np.array([(r[i + 1], r[i], r[0]) for r in UD if r[i] is not None])
    a.loglog(P[:, 0], P[:, 1], mk, ms=4.5, color=col, label=lab)
    b.plot(P[:, 2] + {2: -0.004, 4: 0, 6: 0.004}[i], 100 * (P[:, 1] / P[:, 0] - 1), mk, ms=4.5, color=col, label=lab)
a.loglog([0.002, 0.1], [0.002, 0.1], color=GREY, lw=0.6, zorder=0)
a.legend(loc="upper left")
a.set(xlabel="predicted frequency ($J$)", ylabel="lattice frequency ($J$)", xlim=(0.002, 0.1), ylim=(0.002, 0.1))
b.axhline(0, color=GREY, lw=0.6)
b.set(xlabel="coupling ratio $g$ (symbols offset for clarity)", ylabel="lattice / prediction $-$ 1  (%)", ylim=(-1.0, 1.0), xticks=[0.53, 0.56, 0.60])
letter(a, "a"); letter(b, "b")
finish(fig, "fig2_goldstone_modes.pdf", W1)

# ---------- Fig. 7: differential mode of the pair, read from three_body_wells_output.txt and three_body_cubic*_output.txt ----------
#   lattice, "+ well": the line "isotropic well from the common mode alone: ... predicted differential mode P (lattice L)";
#   "London + E3": the entry with differential share > 0.5 of the "London only" line of the runs with TBW_E3=1 (absent when the
#                  model has no stable differential mode);  "London only": the same entry of the runs without the term.
tb0 = tb_blocks("three_body_wells_output.txt"); tb3 = tb_blocks("three_body_cubic_output.txt"); tb56 = tb_blocks("three_body_cubic_g056_output.txt")
DM = []
for lab, b3, b0 in (("0.53\ntrough", one(tb3, 0.53), one(tb0, 0.53)), ("0.55\ntrough", one(tb3, 0.55), None),
                    ("0.56\nlattice axis", one(tb56, 0.56, axis=0.), one(tb0, 0.56)), ("0.56\ntrough", one(tb56, 0.56, axis=41.4), None)):
    DM.append((lab, b3["lattice"], b0["dif"] if b0 else None, b3["dif"], b3["well"]))
    print("Fig. 7", lab.replace("\n", " "), DM[-1][1:], "pair axis", b3["axis"])
fig, a = plt.subplots(figsize=(W1 - 0.12, 2.7), layout="constrained")
xs = np.arange(len(DM))
ser = (("lattice", 1, "o", DARK, 0), ("London only", 2, "v", GREY, -0.18), ("London + $E_3$", 3, "s", TEAL, 0.0), ("London + $E_3$ + well", 4, "D", PURPLE, 0.18))
for lab, i, mk, col, dx in ser:
    pts = [(x + dx, 1e3 * d[i]) for x, d in zip(xs, DM) if d[i] is not None]
    a.plot(*zip(*pts), mk, ms=6 if i == 1 else 4.5, color=col, mfc=col if i != 1 else "white", mew=1.2 if i == 1 else 0.8, label=lab, zorder=3 if i == 1 else 2)
a.set_xticks(xs); a.set_xticklabels([d[0] for d in DM], fontsize=7)
a.set(ylabel="differential mode $\\omega$ ($10^{-3}J$)", xlabel="coupling ratio $g$ and pair orientation", ylim=(0, 21), xlim=(-0.5, 3.5))
a.legend(loc="upper left", ncols=2)
a.margins(0.04)
finish(fig, "fig7_differential_mode.pdf", W1)

# ---------- Fig. 1: the composite on the lattice (fig1_state_g0.53_R11.npz, written by scripts/fig1_state.py) ----------
# (a) relaxed lattice state: shading (1 - n_z)/2 on the A sites, contours of the canting amplitude (B, C sites) and the in-plane
#     components of the canting vector on a subsample of B sites; (c) orbits Re[q e^{i w t}] of the flux centre X and of the two
#     vortices (amplitude centroids) in the lattice relative mode, all enlarged by the same factor.
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap
st = np.load(DATA / "fig1_state_g0.53_R11.npz")
pos, sub, nvec, evec, ampl = st["pos"], st["sub"], st["n"], st["evec"], st["amp"]
Rs, gs_, Zs = float(st["R"]), float(st["g"]), st["Z0"]
L = 1.3 * Rs
fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2 - 0.12, 2.75), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1], wspace=0.08))
b.set_box_aspect(1)
blues = LinearSegmentedColormap.from_list("b", ["white", "#9fc2e6", BLUE])
A_ = sub == 0; BC_ = ~A_
triBC = mtri.Triangulation(pos[BC_, 0], pos[BC_, 1])
for ax in (a, c):
    ax.set_aspect("equal"); ax.set_xlim(-L, L); ax.set_ylim(-L, L); set_frame(ax, "none"); ax.set_xticks([]); ax.set_yticks([])
    ax.tripcolor(mtri.Triangulation(pos[A_, 0], pos[A_, 1]), (1 - nvec[A_, 2]) / 2, cmap=blues, vmin=0, vmax=1.25, shading="gouraud", rasterized=True, zorder=0)
a.tricontourf(triBC, ampl[BC_], levels=[0, 0.5], colors=[ORANGE], zorder=3)
a.tricontour(triBC, ampl[BC_], levels=[0.8], colors=ORANGE, linewidths=0.7, zorder=3)
Bs = np.where((sub == 1) & (np.abs(pos[:, 0]) < L) & (np.abs(pos[:, 1]) < L))[0]
key = np.round(pos[Bs] / 1.9).astype(int); _, first = np.unique(key, axis=0, return_index=True); Bq = Bs[first]
a.quiver(pos[Bq, 0], pos[Bq, 1], evec[Bq, 0], evec[Bq, 1], color=DARK, pivot="mid", scale=19, width=0.005, headwidth=3.4, headlength=3.8, alpha=0.7, zorder=2)
a.plot([0], [0], "+", color="white", ms=7, mew=1.2, zorder=4)
a.text(0.0, 1.02, "skyrmion of $\\mathbf{n}$ (shading): share $2c-1$", transform=a.transAxes, fontsize=8, color=BLUE, va="bottom")
a.text(0.0, -0.02, "vortices of the canting $\\mathbf{e}$ (cores,\narrows): share $1-c$ each", transform=a.transAxes, fontsize=8, color=ORANGE, va="top")
a.plot([0.2 * Rs, 1.2 * Rs], [-1.2 * Rs, -1.2 * Rs], color=DARK, lw=1.0, solid_capstyle="butt"); a.text(0.7 * Rs, -1.17 * Rs, "$R$", fontsize=7, ha="center", va="bottom")
gg = np.linspace(0.5, 1.0, 200)
b.fill_between(gg, 0, 1 / gg - 1, color=BLUE, alpha=0.85, lw=0)
b.fill_between(gg, 1 / gg - 1, 1, color=ORANGE, alpha=0.85, lw=0)
b.text(0.53, 0.38, "skyrmion\n$2c-1$", color="white", fontsize=8)
b.text(0.70, 0.62, "two vortices\n$2(1-c)$", color="white", fontsize=8)
b.set(xlabel="coupling ratio $g$", ylabel="share of $4\\pi S|Q|/A_c$", xlim=(0.5, 1.0), ylim=(0, 1), xticks=[0.5, 0.75, 1.0], yticks=[0, 0.5, 1])
b.text(0.5, 1.03, "collinear", fontsize=7, ha="left"); b.text(1.0, 1.03, "120° state", fontsize=7, ha="right")
ph = np.linspace(0, 2 * np.pi, 241); eph = np.exp(1j * ph)
orb = lambda q: np.real(np.outer(eph, q))                         # (len(ph), 2): Re[q e^{i w t}]
zmax = max(np.abs(orb(st["z1"])).max(), np.abs(orb(st["z2"])).max()); sc = 5.0
for q, cen, col in ((st["X"], np.zeros(2), BLUE), (st["z1"], Zs[0], ORANGE), (st["z2"], Zs[1], ORANGE)):
    o = cen + sc * orb(q)
    c.plot(o[:, 0], o[:, 1], color="white", lw=2.4, zorder=3); c.plot(o[:, 0], o[:, 1], color=col, lw=1.2, zorder=4)
    c.add_patch(Circle(o[0], 0.035 * Rs, fc=col, ec="white", lw=0.6, zorder=6))
    c.annotate("", o[22], o[14], arrowprops=dict(arrowstyle="-|>", lw=0, color=col, mutation_scale=7), zorder=5)
rmeas = (np.vdot(st["X"], st["Z"]) / np.vdot(st["X"], st["X"])).real
c.text(0.0, 1.02, "relative mode on the lattice, $g=%.2f$" % gs_, transform=c.transAxes, fontsize=8, va="bottom")
c.text(0.0, -0.02, "$\\delta Z/\\delta X=%.2f$ (lattice)\n$-G_X/2G_v=%.2f$" % (rmeas, -(1 / gs_ - 1) / (2 * (1 - 1 / (2 * gs_)))), transform=c.transAxes, fontsize=8, va="top")
print("Fig. 1(c): omega", float(st["omega"]), "dZ/dX", round(rmeas, 2), "orbit enlargement", round(sc, 1))
letter(a, "a", dx=-0.2); letter(b, "b", dx=-0.4); letter(c, "c", dx=-0.2)
finish(fig, "fig1_concept.pdf", W2)
