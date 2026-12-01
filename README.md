# resolution-gap-two-sided

**How fine can a hidden ripple be? A two-sided logarithmic law for the resolution gap of the arrow of time**

Code, stored results and computer-assisted proofs for the paper by Taishi Namba (2026).

**Paper:** T. Namba, *How fine can a hidden ripple be? A two-sided logarithmic law for the resolution gap of the arrow of time*, preprint, Zenodo (2026), [doi:10.5281/zenodo.23746971](https://doi.org/10.5281/zenodo.23746971).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23746555.svg)](https://doi.org/10.5281/zenodo.23746555)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neginyan/resolution-gap-two-sided/blob/main/demo/hidden_ripple_demo.ipynb)
[![verify](https://github.com/neginyan/resolution-gap-two-sided/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/resolution-gap-two-sided/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Version 1.1 (2026-10-29).** Version 1.0 treated the Gaussian average over v in the window lemmas as an exact period average; for states whose background v-width is only a few σ a correction is needed. Version 1.1 closes this: a computer-assisted lemma shows that every state with a small gap has τ = k′²V > 80, where the correction is below 10⁻¹³ relative, and every certificate is rerun with input perturbations of 10⁻⁶. It also removes the start condition (P8), which now follows from (P0)–(P7). The standing condition L_w ≤ σ⁻¹ᐟ², already used in v1.0, is now listed as (P0), and the statement of the limit now separates what is proved from what is derived; otherwise the theorems are unchanged. The v1.0 certificates are kept in the repository.

> **Version 1.2 (2026-10-30).** In the certificate of the narrow-width lemma (Lemma 20) one factor, |1 − n²τ|e^{−n²τ/2}, is not monotone in τ; it is now bounded by its supremum over each cell, every cell still closes and the smallest margin is 2.78 (stated as 2.80 in v1.1). Every certificate was then audited at about two million interior points of its cells, with no other violation. Version 1.2 also removes (P5) for strips and weakens it to x ≥ 10⁻¹² for windows with at most six harmonics (Appendix E). The bounds of the theorems are unchanged.

> **Version 1.3 (2026-10-31).** The comb's upper bound U_P√ℓ ≤ 1 + 6.0 lnℓ/ℓ now holds for every σ ≤ 10⁻²⁴, not only down to 10⁻¹⁰⁰⁰⁰⁰: beyond the cells every factor is carried as its leading monomial in k₀ and e^{−k₀²} with an exact constant, so U_P√ℓ → 1 is proved and the limit 1 needs only ε(S′_C) → 0. (P5) is removed for windows with at most 16 harmonics and weakened to x ≥ 10⁻¹² for at most 20 (Appendix F). The paper also states explicitly that the comb is in the class only when |ε(S′_C)| ≤ ε̄ (P6), a condition v1.2 left implicit. The bounds of the theorems are unchanged.

> **Version 1.4 (2026-11-01).** Paper E's remainder along the comb is now bounded, |ε(S′_C)| ≤ 276.4 k₀⁻² e^{−3k₀²/2}(1.103) ≤ 5.62 × 10⁻⁷ for every σ ≤ 10⁻²⁴ (Appendix G), so the comb satisfies (P6) and the upper limit limsup g_min√ℓ ≤ 1 is proved on every class with a remainder bound ε̄ ≥ 5.62 × 10⁻⁷; along the comb g√ℓ → 1 without any condition. The evenness condition (P1) is removed (any phases), and (P5) is removed for windows with at most 20 harmonics (Appendix F). The bounds of the theorems are unchanged.

> **Note (2026-11-01, after v1.4).** In Appendix F, two explanatory sentences about Lemma 44 (one in its proof and one in the observer picture at the end of the appendix) say that the effective wavenumber does not grow with the number of harmonics N. Lemma 44 itself is correct as stated (sup x f* ≤ 1.1483 for every N ≤ 24 that was computed), and Theorem 45 (at most 20 harmonics) uses only that range, so no theorem is affected. For N → ∞ the sentences are not true: x f* grows without bound as x → 0 (the rate, stated in v1.5 as ln(1/x)/4, is corrected in the note below). The next version corrects them; corrected in v1.5.

> **Version 1.5 (2026-11-01).** (P5) is removed for windows with any number of harmonics, provided the damping exponent of the harmonics is K ≥ 0.003 (Appendix F); since K ≥ x, every window with x ≥ 0.003 is covered whatever its profile. A bound on the number of harmonics alone cannot reach x → 0: one harmonic at the scale of the blur carries v-information of order Q̄² at every x, and a lower bound on K removes it. The two explanatory sentences of v1.4 noted above are corrected. The bounds of the theorems are unchanged.

> **Note (2026-11-02, after v1.5).** Two explanatory remarks of v1.5 give the wrong growth rate for the largest effective wavenumber with every harmonic allowed: the derivation remark in the proof of Lemma 44 (Appendix F) and the Version 1.5 paragraph of the introduction say that x f* grows like ln(1/x)/4 as x → 0. The correct rate is ln(1/x)/2 − (3/2) ln ln(1/x) + O(1) (for example x f* = 9.64 at x = 10⁻¹², where ln(1/x)/4 = 6.91). The remark is marked as a derivation and is not used by any theorem, so no theorem, certificate or stated bound is affected. It will be corrected in the next version.

> **Note (2026-11-23, after v1.5).** Numerical searches after publication found states in case 3 for which Conjecture 18, k_eff² ≤ ½ ln(1/Q) + C, fails, with the excess growing roughly linearly in ln(1/σ). In these states a fine harmonic sits in a narrower w-window inside a coarser ripple, so Q, which is set by where the v-information sits, does not see the finer w-scale. The resolution gap stays large there (g between 1.3 and 3.8), so the logarithmic law itself is not affected, and since Conjecture 18 is stated as a conjecture, no proved result of the paper is affected. A repaired form, k_eff² ≤ ½ ln(W₂/σ²) + C for states with A/(A+B) < 2σ, held on every state tested so far and is under study.

> **Note (2026-11-24, after v1.5).** The abstract, Section 7 and the summary below say that case 3 is reduced to a single conjectured inequality (Conjecture 18). That is too strong. The step from Conjecture 18 and Theorem AT2 to paper E's Conjecture 1 in case 3 also uses two facts that the paper does not prove for general case-3 states: a lower bound on the state factor F_c (proved only for the window class, Lemma BJ1), and the floor Q ≥ σ²/C stated in the same paragraph. No theorem of the paper uses this step, so no proved result is affected. Both facts will be stated as open steps in the next version.

> **Note (2026-11-30, after v1.5).** The repaired form mentioned in the note of 2026-11-23, k_eff² ≤ ½ ln(W₂/σ²) + C for states with A/(A+B) < 2σ, also fails, and it is no longer pursued. Later searches found states that break it within its condition: a small cluster whose ripple in the stable direction changes sign several times, hidden at the floor of a deep valley in the unstable direction and spread along a wide Gaussian envelope in the stable direction. The excess grows in proportion to ln(1/A). These states belong to case 2 (Q ≈ 1), so Conjecture 18 as stated is not affected by them, and their resolution gap stays at g ≥ 1, so the logarithmic law itself is not affected. The lower side of the law with the power ℓ^(−1/2) has since been proved for every state by a route that uses neither Conjecture 18 nor its repaired form ([Paper L](https://doi.org/10.5281/zenodo.24585504)).

## The result in brief

An observer who sees a pendulum's phase space through a Gaussian blur of width σ cannot always resolve the arrow of time near the hyperbolic top. The *resolution gap* g measures by how much. The companion paper ([paper E](https://doi.org/10.5281/zenodo.23617343)) showed that g is not bounded below uniformly in σ: a hidden ripple of the right fineness makes it shrink, like 1/√ln(1/σ) on the strips it searched.

This paper asks how fine such a hidden ripple can be, and answers it on the **periodic windows**: states that carry, inside a narrow window, any periodic profile, from a single cosine (the strip) to a comb of thin teeth.

- **Two-sided theorem** [proof, computer-assisted]. Under explicit assumptions (P0), (P2)–(P7), for every 10⁻¹⁰⁰⁰⁰⁰ ≤ σ ≤ 10⁻²⁴,

  (1 − ε̄)(1 − 1.7 lnℓ/ℓ) ≤ g_min √ℓ ≤ (1 + |ε(S′_C)|)(1 + 6.0 lnℓ/ℓ),  ℓ = ln(1/σ).

  The lower side is certified on 421 cells covering the whole range and all |ε| ≤ ε̄ ≤ 0.1; the upper side on 1464 cells along an explicit comb sequence, in exact interval arithmetic.
- **Fewer assumptions** [proof, computer-assisted]. The profile need not be even (any phases). For strips, for windows with at most 20 harmonics, and for windows with any number of harmonics whose damping exponent is K ≥ 0.003 (so every window with x ≥ 0.003), the lower bound holds without (P5) (Appendices E and F).
- **The limit** [proof, computer-assisted]. On every class with a remainder bound ε̄ ∈ [5.62 × 10⁻⁷, 0.1], 1 − ε̄ ≤ liminf g_min √ln(1/σ) ≤ limsup g_min √ln(1/σ) ≤ 1, and along the comb g√ln(1/σ) → 1 without any condition. The limit of the infimum without a class bound on paper E's remainder is not claimed.
- **A sharper lens** [derivation]. At leading order, the comb at blur σ is the strip at blur σ/256. Combs fall below the best Gaussian mixtures already at σ ≈ 1.4 × 10⁻³ [numerical].
- **General states.** A decorrelation dichotomy and a three-case split are proved for every state. The remaining case is reduced to one conjectured inequality, so paper E's Conjecture 1 remains open.

Every statement in the paper carries its status: proof, computer-assisted proof, derivation, numerical, or conjecture.

## Demo

The [Colab notebook](demo/hidden_ripple_demo.ipynb) runs on a CPU in under a minute. It shows:
- the proved band closing towards 1, with the certified cell values and the evaluator's strips and combs inside it;
- the "256 times sharper lens": strip and comb windows side by side, with the leading-order identity recomputed;
- three cells of the upper certificate recomputed in interval arithmetic (h < 0).

## Verify

```bash
pip install -r requirements.txt
python verification/run_all.py              # about 5 minutes
python verification/run_all.py --recompute  # every certificate and the full interior-point audit (a few hours, one core)
```

`run_all.py` runs 77 checks:
- the SHA-256 hashes in `MANIFEST.sha256`;
- the stored certificates, with representative cells recomputed (30 lower cells, 184 upper cells);
- the lemma checks against the evaluator;
- 236 numbers of the paper against the stored results;
- the demo notebook;
- the v1.1 lemmas: the narrow-width lemma, the θ_τ corrections, the chain with perturbed inputs, the removal of (P8), and the upper side in θ_τ form;
- the v1.2 additions: the certificates of Appendix E (removing (P5)) and a reduced interior-point audit of every certificate (`certificates/bp_audit.py`);
- the v1.3 additions: the cells and cases of Appendix F (`br_cells.py`, `br_windows.py`) and the comb's upper bound beyond k₀ = 240 (`bs_upper_tail.py`, checked against a direct 300-digit evaluation in `bs_upper_tail_stress.py`).
- the v1.4 additions: the bound of paper E's remainder along the comb (`bt_eps.py`, Appendix G) and Appendix F with any phases and at most 20 harmonics (`br_cells.py`, `br_windows.py` in phase mode, `bl_theta.py`).
- the v1.5 additions: windows with any number of harmonics when K ≥ K₀ (`bw_k0cert.py`: rigorous budgeted sums, (x, q)-cells, the effective wavenumber by enumeration).

With `--recompute`, all 421 lower cells, all 1464 upper cells, the class membership, the monotonicity table, the full interior-point audit and every run behind Appendix F are recomputed.

The upper certificate uses 60-digit decimal interval arithmetic with outward rounding, so it is independent of the CPU and is compared exactly. Floating-point checks are compared with a stated relative tolerance; each check prints which kind it is.

## Repository layout

| folder | content |
|---|---|
| `src/` | the evaluator of paper E and shared tools |
| `certificates/` | the computer-assisted proofs: lower side (`bh_cert_cells.py` with `bf_cert_p.py`, tail `bh_tail.py`), upper side (`bf_cert_upper.py` with `ba_ivl.py`, `ba_cert.py`), class membership (`bg_members.py`, `bh_members_fc.py`), monotonicity table (`bi_monotone_table.py`); v1.1: narrow width (`bk_narrow_lemma.py`, `bl_narrow80.py`), θ_τ corrections (`bl_theta.py`), perturbed chain (`bl_chain.py`), start condition (`bj_lemma.py`, `bl_bj1.py`), upper side (`bm_bl7.py`); v1.3: Appendix F (`br_cells.py`, `br_windows.py`), the comb beyond k₀ = 240 (`bs_upper_tail.py`, `bs_upper_tail_stress.py`); v1.4: the remainder along the comb (`bt_eps.py`); v1.5: any number of harmonics with K ≥ K₀ (`bw_k0cert.py`) |
| `experiments/` | scripts for the numerical results: comb searches, comparison with mixtures, lemma checks, leading-order formulas |
| `results/` | stored results; `MANIFEST.sha256` lists their SHA-256 |
| `verification/` | `run_all.py`, the single entry point |
| `paper/` | LaTeX source of the paper (REVTeX 4.2) |
| `demo/` | Colab notebook |

## Related work by the author

- T. Namba, *Is the resolution gap of the arrow of time uniform?*, Zenodo (2026), [doi:10.5281/zenodo.23617343](https://doi.org/10.5281/zenodo.23617343) (paper E; code: [resolution-gap-log-law](https://github.com/neginyan/resolution-gap-log-law)).
- T. Namba, *A resolution gap for the coarse-grained arrow of time in nonlinear Hamiltonian flows*, Zenodo (2026), [doi:10.5281/zenodo.23320603](https://doi.org/10.5281/zenodo.23320603).
- T. Namba, *Sharp criterion for the coarse-grained arrow of time in Hamiltonian dynamics*, v1.2, Zenodo (2026), [doi:10.5281/zenodo.23258135](https://doi.org/10.5281/zenodo.23258135).

## Use of AI assistants

The study was carried out with AI assistants: Anthropic Claude (planning, computations, certificates, code, verification and drafting), Google Gemini and OpenAI ChatGPT (review of the manuscript). Their roles are described in the acknowledgments of the paper. The author directed the research and takes full responsibility for it.

## Citation

Please cite the paper ([doi:10.5281/zenodo.23746971](https://doi.org/10.5281/zenodo.23746971)) and this repository; see `CITATION.cff`.
The code is archived at Zenodo: [doi:10.5281/zenodo.23746555](https://doi.org/10.5281/zenodo.23746555) (all versions).

## License

MIT © 2026 Taishi Namba
