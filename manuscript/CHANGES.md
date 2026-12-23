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
