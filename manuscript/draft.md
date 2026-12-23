# Where the gyrotropic coupling of a skyrmion goes at a collinear–coplanar transition

Draft v0.1, 2026-12-23. Working title. Decided 2026-12-23: this is a paper of its own, and the third-order gradient term stays in it as one section (Sec. 6). Figures 1–7 exist as drafts in `figures/`.
Status tags used in this draft: [P] proved, [N] checked against the lattice, [E] estimate. They are to be removed before submission.
Units: J_AB = J_AC = J = 1, S = 1, lattice constant a = 1, ħ = 1.

## Abstract

A skyrmion of a collinear ferrimagnet feels a gyrotropic (Magnus) coupling proportional to its net spin density. We follow this coupling through a continuous transition to a coplanar canted state on the triangular lattice, where the net spin density falls and finally vanishes. The coupling is not lost. A sum rule fixed by the sublattice winding numbers hands it over, in the ratio (2c − 1) : 2(1 − c), from the texture of the collinear axis to the 2|Q| zeros of the canting field that the skyrmion must carry. How the partition shows up depends on whether the zeros are free. With free zeros the skyrmion and the zeros counter-rotate in a relative mode whose frequency stays finite at the transition, ω_rel R² → 0.796 J; with zeros held by the lattice the skyrmion orbits them at a frequency that vanishes there. One number, the ratio λ of the Peierls well of a zero core to the London attraction, separates the two regimes, and the boundary g*(R) depends on the skyrmion radius only logarithmically. The leading lattice correction to the continuum picture is the third-order gradient term of the exchange energy, for which we give a closed form on the skyrmion texture: it selects the orientation of the pair of zeros and sets the frequency of their differential mode, and it vanishes as a/R.

## 1. Introduction

The gyrotropic term of Thiele's equation ties the motion of a magnetic texture to its topology: for a ferromagnetic skyrmion G = 4πQ s, with s the spin density. In ferrimagnets the same charge is weighted by the net spin density, which can be tuned through zero at the angular-momentum compensation point, and sublattice-resolved Thiele equations show that the coupling of each sublattice survives there and produces a finite-frequency gyration of the sublattice textures against each other (Chudnovsky and Garanin 2026).

Here we ask the same question for a transition at which the order-parameter space itself changes. On the mirror line of the three-coupling triangular antiferromagnet the collinear ferrimagnet (S², one sublattice opposite to two) turns continuously into a coplanar canted state (SO(3)) at g = J_BC/J_AB = 1/2, and the net moment falls as 2c − 1 with c = 1/(2g), vanishing at the 120° state g = 1. The companion paper shows that a skyrmion of charge Q of the collinear axis n forces 2|Q| zeros of the canting field e (ℤ₂ vortices of the frame) in the canted phase. The skyrmion therefore arrives in the canted phase as a composite of three objects for Q = 1. Three points distinguish this from the two-sublattice ferrimagnet. (i) The shares of the gyro coupling move continuously along the transition and are fixed by c alone. (ii) The partner that receives the coupling is not a second skyrmion but a pair of point defects of another field, at a distance of order R and bound logarithmically. (iii) The zeros have cores of size ξ_e comparable to the lattice constant except close to the transition, so the lattice decides whether they move.

The questions are then: where the coupling sits, which modes reveal it, and how much of the continuum answer survives on a lattice. Section 2 sets up the model and the continuum description, Sec. 3 gives the symmetry statements and the sum rule, Sec. 4 the three-body dynamics, Sec. 5 the lattice wells of the zeros and the free/pinned boundary, Sec. 6 the third-order gradient term, and Sec. 7 the measurement on a finite disk.

## 2. Model and continuum description

H = Σ_⟨ij⟩ J_ij S_i·S_j on the triangular lattice with three sublattices, J_AB = J_AC = 1, J_BC = g. For g > 1/2 the ground state is coplanar,

S_A = −n,  S_B,C = c n ± s e,  c = 1/(2g),  s = √(1 − c²),  e ⊥ n,

and it breaks SO(3) completely. The magnetic cell has area A_c = 3√3/2. Dynamics is Landau–Lifshitz, dS/dt = −S × ∂E/∂S, without damping.

Twisting the frame (n, e, ν = n × e) about each of its axes costs [P]

ρ_n = g s²/√3 (about n; the stiffness of the canting phase),  ρ_e = (√3/2) c,  ρ_ν = (c + g)/√3 = ρ_n + ρ_e.

The last identity is the planar-order identity of the companion paper. The canting amplitude heals over ξ_e = ½√(g/(2g − 1)), which diverges at the transition. The continuum description of a skyrmion of radius R with its zeros requires a ≪ ξ_e ≪ R/√3; in the lattice calculations below g = 0.52–0.62 and R = 8–22.

The collinear axis carries a Belavin–Polyakov texture n(r) of radius R. In the London limit the canting phase φ sees the skyrmion as a background charge: its covariant gradient has curl 2πΣ_k δ(r − ζ_k) − q_n, with q_n the skyrmion density, so two zeros ζ_1,2 accompany Q = 1. Their energy is

E_L = 2πρ_n Σ_k ln(|ζ_k − X|² + R²) − 2πρ_n ln|ζ_1 − ζ_2|,   (1)

with X the skyrmion centre, minimal for zeros opposite each other at ρ* = R/√3.

An isolated skyrmion is not stable in this model. In all lattice calculations its size is held by a constraint on the flux (a multiplier μ), which is carried through the model calculations where it matters (Sec. 7).

## 3. Symmetry: modes and the sum rule

**Goldstone modes [P, N].** Three generators are broken, rotations about n, e and ν. The net spin density s_net = (2c − 1)/A_c points along n, so ⟨[Q_e, Q_ν]⟩ ∝ s_net ≠ 0 and the counting of Watanabe and Murayama gives one type-B mode (the pair e, ν: precession of the tilt of n, ω ∝ k²) and one type-A mode (rotation about n, the canting phase, ω ∝ k):

s_net ω_B = √(ρ_e ρ_ν) k²,  ω_A = c_A k,  c_A = (3/√2) g s.

The type-A inertia is the susceptibility along n, χ_n = 1/(3gA_c). On uniform disks with a fixed edge the lowest modes of both types agree with these expressions within 1% for g = 0.53–0.60 without any fitted number (Fig. 3). The type-A velocity vanishes at the transition as √(2g − 1).

**Sum rule [P, N].** The Berry phase of the lattice is a sum over sublattices. For a texture translated rigidly, each sublattice contributes 4π per cell times its own winding number, and in the canted phase the windings are (−Q, Q, Q) for (A, B, C) for every g > 1/2. Hence

G_tot = 4π|Q|/A_c for all g,   (2)

although s_net falls to zero. With S_B,C = c n ± s e the density splits into a part carried by the texture of n and a part concentrated at the zeros of e, where c → 1:

G_X = 4π(2c − 1)/A_c,  G_v = 4π(1 − c)/A_c per zero,  G_X + 2|Q| G_v = 4π|Q|/A_c.   (3)

The statement needs no London limit: G_v follows from ∫∇c × ∇φ = 2π(c − 1) around a zero whatever the core profile. A static lattice measurement, shifting the skyrmion with the zeros held, gives G_X within 1–2% of (2c − 1) for g = 0.52–0.65, and the sublattice solid angle around a zero converges to 4π(1 − c) (Fig. 2). The small excess of G_X, 0.3–1.1% of the total and falling with R, is a finite-core effect: the density q_n that overlaps the canting cores of the held zeros is counted with the skyrmion. It is of order (ξ_e/R)² ln(R/ξ_e) and disappears for point zeros [N].

The observable consequence of Eq. (3) is not a Hall angle, since a composite whose zeros are held by the lattice has no steady drift, but the frequencies and amplitude ratios of its internal modes.

## 4. Three-body dynamics

With coordinates X, ζ_1, ζ_2, gyro couplings (G_X, G_v, G_v) of the same sense and the energy (1), the equations of motion are G_a ẑ × q̇_a = −∂E_L/∂q_a.

**Zeros held.** The skyrmion orbits in the potential of the two zeros at

ω_X = √(K_xx K_yy)/G_X,  K_xx = 3πρ_n/R², K_yy = 6πρ_n/R² (zeros at ρ*, both together).

Since ρ_n ∝ s², ω_X → 0 at the transition.

**Zeros free [P, N].** E_L depends only on differences, so the common displacement Z of the zeros and X form a two-body problem with reduced coupling G_red = G_X·2G_v/(G_X + 2G_v):

ω_rel = ω_X (1 + G_X/2G_v) = 0.398 g(2g + 1)/((1 − g)R²),  δZ/δX = −G_X/2G_v.   (4)

Now G_red → 2G_v ∝ s² cancels ρ_n ∝ s², and ω_rel R² → 0.796 at the transition: the partner with the small gyro coupling takes over the motion. On the lattice (linear modes of relaxed states, disk radius 8R) the relative mode at g = 0.53, R = 11 has ω = 0.00605 against 0.00613 from Eq. (4) evaluated at the measured zero radius, and δZ/δX = −8.25 against −7.83; at g = 0.56 the relative motion is hybridised with an m = 2 disk mode (Sec. 7) and its lower branch lies within 5% of Eq. (4) for R = 11 and 16 (Fig. 4); at g = 0.60 the zeros are held by the lattice (Sec. 5) and no relative mode exists at these radii. The canting cores that travel with the zeros add a mixed gyro term between X and ζ_k; calibrated on the static excess of Sec. 3 it moves the frequency by 0.5–2% and the ratio at g = 0.53 to −8.0…−8.1 [E; the mixed term itself has not been measured].

**Precession of the pair [P, N].** Zeros displaced radially from ρ* precess about the skyrmion; the sense reverses across ρ* and the pair is at rest at equilibrium. The reversal is seen at g = 0.52, and the rate at ρ ≈ 10 agrees within 15%.

The common translation and the rotation of the pair about X are zero modes of Eq. (1). Whatever frequency they have on the lattice is a lattice effect, which makes them the probes of Secs. 5 and 6.

## 5. How the lattice holds the zeros

**Peierls well of a zero [N].** The common translation responds to an isotropic well ½K_w|δζ|² for each zero. Reading K_w from the zero share δZ/δX and from the frequency of this mode (two independent readings, within 30%) for g = 0.54–0.62 and R = 8, 11, 16 gives

K_w/ρ_n ≃ 169 exp(−7.43 ξ_e)  (R = 11, pair in the trough of Sec. 6; rms 0.05 in the logarithm over a factor 40),   (5)

with the other radii within 30% (Fig. 5a). The well is the lattice Fourier component of the core energy at the first shell of the B–C superlattice, |G| = 4π/3, with its minimum on an A site; a rigid lattice sum of a Ginzburg–Landau core reproduces the slope (8.4). The prefactor is larger than the rigid sum by about 2 because the relaxed cores are 10–21% narrower than ξ_e.

**The boundary [P for the structure, N].** Compare the well with the London curvature 2πρ_n/R²:

λ = K_w R²/(2πρ_n).   (6)

ρ_n cancels, so λ depends on R and ξ_e only. For λ ≪ 1 the zeros are free and Eq. (4) holds; for λ ≫ 1 the skyrmion orbits nearly stationary zeros at ω_X while the zeros gyrate separately at K_w/G_v. The London scale falls as R⁻² while the well is a core-scale quantity, so at fixed g larger skyrmions have pinned zeros. Setting λ = 1 in Eq. (5),

ξ*(R) = ln(A R²/2π)/κ,  g* − ½ ≈ κ²/(16 ln²(A R²/2π)),

so the window of free zeros closes towards g = ½ only logarithmically in R. The model gives g* = 0.573, 0.562, 0.552 for R = 8, 11, 16; the lattice crossings are 0.569, 0.564, 0.555 (Fig. 5b). At g = 0.60 the zeros move with 0.18 of the skyrmion displacement and the skyrmion orbits at 0.82 ω_X.

In the continuum limit a/ξ_e → 0 the zeros are always free. The statement "the zeros take over the motion at the transition" therefore holds for ξ_e ≳ ξ*(R).

## 6. The third-order gradient term

**Origin [P].** The three bonds from a site of one sublattice to its neighbours of another are 120° apart. Their first moment vanishes, their second is isotropic, and the third is a C₃ tensor that changes sign when the two sublattices are exchanged:

Σ_k (δ_k·∇)³ = (3/4) Re[D³],  D = ∂_x − i∂_y.

The exchange energy therefore has a third-order gradient term, noted for the 120° state by Dombre and Read (1989, their Eq. (29)). For the canted state we find, up to total derivatives,

E_3 = (1/4A_c) Re ∫ (S_A − gN)·D³E d²r → −(3s/8A_c) Re ∫ n·D³e d²r,  N = (S_B + S_C)/2, E = (S_B − S_C)/2,   (7)

which reduces at g = 1 to the Dombre–Read term with the same coefficient (1/8 in our units). It is linear in the canting vector, independent of the registry of the texture on the lattice, of relative order a/R, and it is the lowest term that knows the lattice directions.

**Closed form on the skyrmion [P, N].** In the conformal frame of the Belavin–Polyakov texture (w = z/R) and with the London phase of two zeros at ±b e^{iα},

E_3 = (18/A_c R) Re ∫ w̄² ψ̄/(1 + |w|²)³ d²w = −A cos(ψ_0 + 4α),  A = 18 s |K(b)| a/(A_c R),   (8)

where ψ is the canting field in the frame, ψ_0 its phase at the edge and K(b) a number (K(0.67) = −0.060, so A = 0.41 s a/R). The kernel |w|²/(1 + |w|²)³ peaks at r = 0.71R, where the zeros sit. The form follows from symmetry alone: E_3 is linear in e, and a state (α, ψ) is the combined rotation of (0, ψ − α), which multiplies the integral by e^{−3iα}; only cos(ψ − 4α) and cos(ψ + 2α) are allowed, and the second vanishes for a conformal n.

**Pair-orientation energy [N].** Holding the edge canting phase at ψ and the pair at angle α, the relaxed lattice energy is

E(α, ψ) = c_0 + A cos(ψ − 4α) + A′ cos(ψ + 2α) + B cos 2(ψ − α),   (9)

with A = 0.0086, 0.0108, 0.0144 for g = 0.52, 0.53, 0.55 at R = 11, within 1–3% of Eq. (8) (Fig. 6). The landscape does not depend on the registry (five offsets, |U_4| = 0.0100 each) or on how the zeros are held. A′ ≈ 0.2A is the second term allowed by symmetry; B is the continuum shear coupling ½ρ_n(e·∂n)², which vanishes for a conformal texture. With the edge phase fixed the pair sees cos 4α: a peak-to-trough energy 2A and a preferred axis set by ψ.

**Consequences [N].** (i) The differential mode of the pair, a zero mode of Eq. (1) apart from the breathing, acquires its frequency from E_3: at g = 0.53, R = 11 the lattice gives 0.0070, London alone 0.0042, London with Eq. (8) 0.0080 (Fig. 7). (ii) E_3 pushes the zeros outward from ρ*; this accounts for 30–60% of the observed shift (b = 0.63–0.73 against 0.577). (iii) At g = 0.56, R = 11 a pair started on a lattice axis stays on the maximum of E_3, held by the wells of Sec. 5, 0.020 above the state in the trough.

**Hierarchy of lattice corrections.** The Peierls well depends on the registry and falls as e^{−κξ_e}; the third-order term does not depend on the registry and falls as s a/R. Since A/ρ_n ∝ a/(sR), the third-order term grows relative to the London energy towards the transition, and the continuum limit is to be taken at fixed s with a/R → 0.

**Induced moments [P, N].** The same gradient expansion gives the moments that a texture induces through the hard modes: the canting changes by δc = (|∇e|² − |∇n|²)/(16g), the B, C pair rotates in the plane by (2g² − 1)(∇n·∇e)/4, and the third-order term tilts it out of the plane, m_⊥ = (1/24) Re[ν·D³E]. Exact lattice spirals confirm the three expressions within 1%. At g = 1 the first two are the result of eliminating the magnetisation in Dombre and Read's derivation, and their dynamical third-order term is the coupling of these moments to the angular velocity. For the composite studied here the effect on the gyro shares is below 1% at R = 11.

## 7. Measuring on a finite disk

On a disk of radius R_D with a fixed edge the skyrmion orbit mixes with the type-B rotation of the disk, because a global spin rotation of the Belavin–Polyakov texture is a Möbius map that shifts its centre. With zeros held, two coordinates (X and a rotation β with envelope J_0) give [P, N]

(1 + η) ω² − (ω_X0 − ω_β0) ω − ω_X0 ω_β0 = 0,  η = C²/(G_X G_β),

and the edge holds the tail of the texture with K_bd = 32πρ_B R²/R_D⁴, ρ_B = √(ρ_e ρ_ν). Both modes agree with the lattice within 10–15% for R_D/R = 4–10. The symmetry of the state (π rotation in space times π spin rotation) lets the m = 0 and m = 2 envelopes mix with X and forbids m = ±1. This section can move to an appendix.

## 8. Discussion

*What is new and what is not.* The existence of the third-order term and its form at g = 1 are Dombre and Read's. New are its extension along the canted line, the closed form on a skyrmion, and its role in the orientation and dynamics of the zeros. The sublattice-resolved Thiele picture is that of the ferrimagnet literature; new are the continuously moving shares, the transfer to point defects of a different field, and the lattice criterion λ.

*Scope.* Checked for g = 0.52–0.62, R = 8–16 (some R = 22), disks of 5–12 R, fixed or canting-free edges. Statements about g = 1 are extrapolations: beyond g ≈ 0.57–0.65 the zeros are locked to the lattice at these radii. Damping and driving are not treated.

*Open points.* (a) The amplitude ratio of the upper hybrid mode at g = 0.56 (lattice −9.1, model −6.2…−6.7). (b) The remaining 40–70% of the outward shift of the zeros. (c) The relaxation part of A′ (about 0.1A). (d) A formula for the core width. (e) A direct measurement of the mixed gyro term between the skyrmion and a zero.

*Materials.* [To be written: ferrimagnets near compensation with a noncollinear instability; what remains when anisotropy or DMI lowers the symmetry to U(1).]

## Figures

1. Concept: skyrmion and two zeros, shares of the gyro coupling, orbits of the relative mode. (`figures/fig1_concept_draft.png`; schematic)
2. Sum rule: skyrmion share and zero share against 2c − 1 and 2(1 − c); deviation of the skyrmion share for R = 11, 16, 22. (`figures/fig2_sum_rule_draft.png`)
3. Goldstone modes of uniform disks against the predictions, and their deviation (below 1%). (`figures/fig3_goldstone_modes_draft.png`)
4. Three-body modes: ω R² against g for free and held zeros; lattice against Eq. (4) at the measured zero radius. (`figures/fig4_three_body_modes_draft.png`)
5. Wells and boundary: K_w/ρ_n against ξ_e; map of λ with the line λ = 1 and the lattice crossings. (`figures/fig5_wells_boundary_draft.png`)
6. Third-order term: cuts of E(α, ψ) with the fit of Eq. (9); fitted landscape; fitted A against Eq. (8); the kernel K(b). (`figures/fig6_cubic_term_draft.png`)
7. Differential mode of the pair at R = 11: lattice, London, London with E_3, and with the well read from the common mode; g = 0.56 in both pair orientations. (`figures/fig7_differential_mode_draft.png`)

## References (bibliographic data checked through Crossref unless marked)

- T. Dombre and N. Read, Phys. Rev. B 39, 6797 (1989). doi:10.1103/PhysRevB.39.6797 (read in full)
- E. M. Chudnovsky and D. A. Garanin, arXiv:2603.06477 (2026) (read in full, extracted text)
- D. A. Garanin and E. M. Chudnovsky, arXiv:2604.07605 (2026) (introduction only)
- B. Pradenas and O. Tchernyshyov, Phys. Rev. Lett. 132, 096703 (2024). doi:10.1103/PhysRevLett.132.096703
- L. Cai, E. M. Chudnovsky and D. A. Garanin, Phys. Rev. B 86, 024429 (2012). doi:10.1103/PhysRevB.86.024429 (not read in full)
- H. Watanabe and H. Murayama, Phys. Rev. Lett. 108, 251602 (2012); arXiv:1203.0609 (content checked through an automatic summary of the arXiv text: n_BG − n_NGB = ½ rank ρ, type-A and type-B modes; doi:10.1103/PhysRevLett.108.251602)
- Y. Hidaka, Phys. Rev. Lett. 110, 091601 (2013); arXiv:1203.1494 (abstract read in the arXiv text: number of modes = broken charges − ½ rank⟨[Q_a, Q_b]⟩; doi:10.1103/PhysRevLett.110.091601)
- A. A. Thiele, Phys. Rev. Lett. 30, 230 (1973). doi:10.1103/PhysRevLett.30.230 (bibliographic data only; text not read)
- A. A. Belavin and A. M. Polyakov, JETP Lett. 22, 245 (1975) (no DOI)
- Companion paper (collinear–noncollinear defect correspondence), in preparation.
