# Changes

## v1.0-prb-draft (2026-12-23) — wording, layout and figures only; no calculation changed
- Target: Physical Review B, Regular Article. `main.tex` for REVTeX 4.2 (`prb, reprint, longbibliography`); falls back to a two-column article
  class where REVTeX is not installed (this build: fallback only, 11 pages, no overfull boxes, no undefined references).
- Text rewritten from `draft.md` v0.1: grade tags removed and verbs matched to the grades; precise values moved to Tables I-III,
  captions and Appendices A-C; "zeros" renamed "canting vortices" throughout (text and figures).
- Figures 1-7 redrawn at final size (3.375 in / 7.0 in), vector PDF, Type 42 fonts, one colour convention
  (blue = skyrmion, orange = canting vortices). Script: `manuscript/figures/make_figures.py`.
- Boundary values g* in Table II now use the same fit as Eq. (13) (169 exp(-7.43 xi_e)): 0.571, 0.559, 0.549
  (the notes quote 0.573, 0.562, 0.552 from the all-radii fit 437 exp(-8.47 xi_e)).
- `refs.bib`: 12 entries resolved through Crossref or arXiv; `companion` is a placeholder.

## v0.1 (2026-12-23) — `draft.md`, prose draft with grade tags

## v1.1-prb-revtex (2026-12-24)
- Compiled with REVTeX 4.2f (2022/06/05; aps, prb, reprint) and apsrev4-2.bst: 10 pages, 0 overfull boxes, 0 undefined
  references, 0 BibTeX warnings, all fonts embedded, no Type 3. `main.pdf` is this build.
- Layout only, no change of text, numbers or figures: Eq. (1) spacing tightened (was 2.3 pt overfull in the PRB column);
  float placement specifiers removed (REVTeX default); Fig. 1 defined before Sec. I and Fig. 6 before Sec. VI C so that
  no column float waits behind a two-column float (that had left half-empty columns).
- Remaining REVTeX warnings: two "float is stuck" notices (floats land on the next page, no gap), hyperref `\\` in title.

## v1.2 (2026-12-24): items approved by the author
- Finite disks: Sec. VII moved to Appendix C (label `app:disk`); numerical details are now Appendix D. No change of content.
- Fig. 2 and Fig. 7 now read their values from the data files (parsing rules in `figures/make_figures.py`). The parsed values
  equal the ones typed in before, except that Fig. 7 gains one point that is in the file and had been left out
  (g = 0.56, trough: London + E3 = 0.00745).
- Fig. 1(a), (c): schematic replaced by the relaxed lattice state and the lattice relative mode at g = 0.53, R = 11
  (`scripts/fig1_state.py`, `data/defect_dynamics/fig1_state_g0.53_R11.npz`).
- New calculation: relative mode at g = 0.52 and 0.54 (R = 11, 8R), `three_body_wells_g052_g054_output.txt`.
  dZ/dX = -12.68 (Eq. (12): -12.00) and -6.95 (-5.75); frequency 5.31 (5.38) and 7.33 (6.79) x 10^-3.
  Text, Table I and Fig. 4(b) changed accordingly: agreement within 6% holds at g = 0.52, 0.53 (lambda < 0.03);
  at g = 0.54 (lambda ~ 0.2) the ratio is 21% and the frequency 8% above the prediction.
- Fig. 6(b) kept as the fitted landscape (caption already says so). Affiliation: postal code removed.
