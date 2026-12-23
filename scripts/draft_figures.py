"""Draft figures 2, 4, 5, 6 of the defect-dynamics outline, from the text data in data/defect_dynamics/.
Usage: python3 scripts/draft_figures.py [outdir]
"""
import os, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:  # optional styling/check helpers (Claude Science); plain matplotlib otherwise
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})

DATA = Path(os.environ["DD_DATA"]) if "DD_DATA" in os.environ else Path(__file__).resolve().parent.parent / "data" / "defect_dynamics"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else Path(".")
apply_figure_style(sizes=(9, 8, 7))
BLUE, ORANGE, GREY, DARK = "#1f5fa8", "#c8641e", "#6B6B6B", "#222222"
W = 7.2
FW = W - 0.12


def finish(fig, name):
    p = str(OUT / name)
    fig.savefig(p)
    check_figure(fig, p, final_width_in=W, min_pt=7)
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
fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 2.9), layout="constrained")
gg = np.linspace(0.5, 1.0, 200)
a.plot(gg, 1 / gg - 1, color=BLUE, lw=1.5)
a.plot(gg, 2 - 1 / gg, color=ORANGE, lw=1.5, ls="--")
a.text(0.80, 0.30, "skyrmion, $2c-1$", color=BLUE, fontsize=8)
a.text(0.62, 0.80, "two zeros, $2(1-c)$", color=ORANGE, fontsize=8)
sel = (rows[:, 1] == 11) & (rows[:, 2] == 5)
a.plot(rows[sel, 0], rows[sel, 3], "o", ms=4, color=BLUE, mec="white", mew=0.5, label="skyrmion, zeros pinned")
a.plot(rows[sel, 0], rows[sel, 4] * (2 - 1 / rows[sel, 0]), "s", ms=4, color=ORANGE, mec="white", mew=0.5, label="zeros, solid angle within $5.5a$")
a.legend(loc="upper right", title="lattice, $R=11$")
a.set(xlabel="coupling ratio $g=J_{BC}/J_{AB}$", ylabel="share of gyro coupling $G/(4\\pi S/A_c)$", xlim=(0.49, 1.01), ylim=(-0.03, 1.55), yticks=[0, 0.25, 0.5, 0.75, 1.0])
a.set_title("Shares along the transition")
dev = rows[:, 3] / (1 / rows[:, 0] - 1) - 1
for R, mk in ((11, "o"), (16, "s"), (22, "^")):
    s = (rows[:, 1] == R) & (rows[:, 2] == 5)
    b.plot(rows[s, 0], 100 * dev[s], mk, ms=4.5, color=BLUE, mfc="white" if R != 11 else BLUE, label=f"$R={R}$")
b.axhline(0, color=GREY, lw=0.6)
b.legend(loc="upper left")
b.set(xlabel="coupling ratio $g$", ylabel="$G_X$: lattice / $(2c-1)$ $-$ 1  (%)", ylim=(-0.3, 2.4), xlim=(0.505, 0.665))
b.set_title("Deviation of the skyrmion share")
panel_letter(a, "a"); panel_letter(b, "b")
finish(fig, "fig2_sum_rule_draft.png")

# ---------- Fig. 4: relative mode with free zeros ----------
ft = (DATA / "free_three_body_output.txt").read_text()
rel = np.array([[float(x) for x in m] for m in re.findall(
    r"g=([\d.]+) R=(\d+): rho_actual ([\d.]+) \(rho\* [\d.]+\)\s+predicted ([\d.]+)\s+lattice ([\d.]+)", ft)])
rel = rel[rel[:, 0] < 0.6]      # g = 0.60: that lattice mode is a disk mode, the zeros are lattice-held (goldstone doc, sec. 5.5)
fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 2.9), layout="constrained")
gg = np.linspace(0.5, 0.64, 200)
wrel = 0.398 * gg * (2 * gg + 1) / (1 - gg)
a.plot(gg, wrel, color=BLUE, lw=1.5)
a.plot(gg, wrel * (2 - 1 / gg), color=ORANGE, lw=1.5, ls="--")
a.text(0.644, 1.60, "free zeros:\nrelative mode", va="center", color=BLUE, fontsize=8)
a.text(0.644, 0.70, "pinned zeros:\nskyrmion orbit", va="center", color=ORANGE, fontsize=8)
for R, mfc in ((11, BLUE), (16, "white")):
    s = rel[:, 1] == R
    a.plot(rel[s, 0], rel[s, 4] * R**2, "o" if R == 11 else "s", ms=4.5, color=BLUE, mfc=mfc, label=f"lattice, relative mode, $R={R}$")
a.plot([0.60], [0.00296 * 121], "v", ms=5, color=ORANGE, label="lattice, lattice-held zeros")
a.plot([0.5], [0.796], "D", ms=4, color=DARK, clip_on=False)
a.annotate("0.796 at the transition", (0.5, 0.796), (0.512, 0.45), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
a.legend(loc="upper left")
a.set(xlabel="coupling ratio $g$", ylabel="mode frequency $\\omega R^2/J$", xlim=(0.497, 0.70), ylim=(0, 2.3), xticks=[0.5, 0.52, 0.54, 0.56, 0.58, 0.6, 0.62, 0.64])
a.set_title("Three-body modes (zeros at $\\rho^*=R/\\sqrt{3}$)")
for R, mfc in ((11, BLUE), (16, "white")):
    s = rel[:, 1] == R
    b.plot(rel[s, 0], rel[s, 4] / rel[s, 3], "o" if R == 11 else "s", ms=4.5, color=BLUE, mfc=mfc, label=f"$R={R}$")
b.axhline(1, color=GREY, lw=0.6)
b.legend(loc="upper right")
b.set(xlabel="coupling ratio $g$", ylabel="lattice / prediction", ylim=(0.9, 1.1), xlim=(0.515, 0.575))
b.text(0.5585, 1.062, "lower hybrid with\nan $m=2$ disk mode", fontsize=8, color=GREY, ha="right")
b.set_title("Relative mode at the measured zero radius")
panel_letter(a, "a"); panel_letter(b, "b")
finish(fig, "fig4_three_body_modes_draft.png")

# ---------- Fig. 5: Peierls wells and the free/pinned boundary ----------
pt = (DATA / "peierls_fit_output.txt").read_text()
pw = np.array([[float(x) for x in l.split()] for l in pt.split("\n") if re.match(r"\s+0\.\d\d\s+\d+\s+", l)])
ct = (DATA / "common_mode_trough_output.txt").read_text()
m = re.search(r"K_w/rho_n trough: (.*)", ct)
tr = np.array([[float(x) for x in p.split(":")] for p in m[1].split(",")])
xi = lambda g: 0.5 * np.sqrt(g / (2 * g - 1))
bd = np.array([[float(x) for x in l.split()[:3]] for l in pt.split("\n") if re.match(r"\s+\d+\s+[\d.]+\s+0\.5\d+", l) and "xi" not in l])
fig, (a, b) = plt.subplots(1, 2, figsize=(FW, 2.9), layout="constrained")
for R, mk, mfc in ((8, "^", "white"), (16, "s", "white")):
    s = pw[:, 1] == R
    a.semilogy(pw[s, 2], pw[s, 5], mk, ms=4.5, color=GREY, mfc=mfc, label=f"$R={R}$ (pair axis 0°)")
a.semilogy(xi(tr[:, 0]), tr[:, 1], "o", ms=4.5, color=BLUE, label="$R=11$ (pair in trough)")
xx = np.linspace(0.78, 1.32, 50)
a.semilogy(xx, 169 * np.exp(-7.43 * xx), color=BLUE, lw=1.2)
a.text(1.03, 0.16, "$169\\,e^{-7.43\\,\\xi_e}$", color=BLUE, fontsize=8)
a.legend(loc="lower left")
a.set(xlabel="core length $\\xi_e/a$", ylabel="well stiffness $K_w/\\rho_n$ (per $a^2$)")
a.set_title("Peierls well of a canting zero")
# lambda map from the R = 11 fit: lambda = (R^2 / 2 pi) 169 exp(-7.43 xi_e(g))
Rg, Gg = np.meshgrid(np.geomspace(7, 70, 160), np.linspace(0.505, 0.60, 160))
lam = Rg**2 / (2 * np.pi) * 169 * np.exp(-7.43 * xi(Gg))
pc = b.pcolormesh(Rg, Gg, np.log10(lam), cmap="RdBu_r", vmin=-2, vmax=2, shading="auto", rasterized=True)
b.contour(Rg, Gg, lam, levels=[1], colors=[DARK], linewidths=1.2)
cb = fig.colorbar(pc, ax=b, ticks=[-2, -1, 0, 1, 2]); cb.set_label("$\\log_{10}\\lambda$,  $\\lambda=K_wR^2/(2\\pi\\rho_n)$")
lat = np.array([(8, 0.569), (11, 0.564), (16, 0.555)])
b.plot(lat[:, 0], lat[:, 1], "o", ms=4.5, color="white", mec=DARK, label="lattice crossing")
b.set_xscale("log")
b.text(26, 0.588, "zeros pinned", fontsize=8, color="white")
b.text(7.6, 0.513, "zeros free", fontsize=8, color="white")
b.text(30, 0.553, "$\\lambda=1$", fontsize=8, color=DARK)
b.legend(loc="upper left")
b.set(xlabel="skyrmion radius $R/a$", ylabel="coupling ratio $g$", ylim=(0.505, 0.60), xlim=(7, 70))
b.set_xticks([8, 11, 16, 22, 32, 64]); b.set_xticklabels(["8", "11", "16", "22", "32", "64"]); b.minorticks_off()
b.set_title("Free/pinned map")
panel_letter(a, "a"); panel_letter(b, "b")
finish(fig, "fig5_wells_boundary_draft.png")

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
fig, ((a, mp), (b, c)) = plt.subplots(2, 2, figsize=(FW, 5.4), layout="constrained")
pp = np.radians(np.linspace(0, 330, 200))
for a0, col, mk in ((0, BLUE, "o"), (20, ORANGE, "s"), (45, DARK, "^")):
    s = L[:, 0] == a0
    a.plot(L[s, 1], 100 * (L[s, 2] - coef[0]), mk, ms=4, color=col, label=f"{a0}°")
    a.plot(np.degrees(pp), 100 * (basis(np.full_like(pp, np.radians(a0)), pp) @ coef - coef[0]), color=col, lw=1)
a.legend(loc="upper center", ncols=3, handletextpad=0.1, columnspacing=0.6, title="pair angle $\\alpha$")
a.set(xlabel="edge canting phase $\\psi$ (deg)", ylabel="pair energy $E-c_0$ ($10^{-2}J$)", xticks=[0, 90, 180, 270], ylim=(-1.9, 3.0))
a.set_title("$E(\\alpha,\\psi)$: lattice and 3-harmonic fit")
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
mp.set_title("Fitted landscape (cuts of panel a: grey lines)")
mm = np.array(meas)
s11 = mm[:, 1] == 11
b.plot(100 * mm[s11, 3], 100 * mm[s11, 2], "o", ms=4.5, color=BLUE, label="$R=11$; $g=0.52,0.53,0.55$")
b.plot(100 * mm[~s11, 3], 100 * mm[~s11, 2], "s", ms=4.5, color=BLUE, mfc="white", label="$R=8$; $g=0.53$")
b.plot([0.7, 1.6], [0.7, 1.6], color=GREY, lw=0.6)
b.legend(loc="upper left")
b.set(xlabel="closed form $A$ ($10^{-2}J$)", ylabel="fitted $A$ ($10^{-2}J$)", xlim=(0.7, 1.6), ylim=(0.7, 1.95))
b.set_title("Amplitude of $\\cos(\\psi-4\\alpha)$")
c.plot(Kb[:, 0], -Kb[:, 1], "-o", ms=3, color=BLUE, lw=1.2)
k67 = -Kb[np.isclose(Kb[:, 0], 0.67), 1][0]
c.plot([0.67], [k67], "o", ms=6, mfc="none", color=ORANGE)
c.annotate("measured zeros\n$b=0.67$", (0.67, k67), (0.75, 0.02), fontsize=8, color=ORANGE, arrowprops=dict(arrowstyle="-", lw=0.5, color=ORANGE))
c.set(xlabel="zero radius $b=\\rho/R$", ylabel="kernel $|K(b)|$", xlim=(0.2, 1.6), ylim=(0, 0.19))
c.set_title("$A=18\\,s\\,|K(b)|\\,a/(A_cR)$")
for ax, l in ((a, "a"), (mp, "b"), (b, "c"), (c, "d")):
    panel_letter(ax, l)
finish(fig, "fig6_cubic_term_draft.png")
