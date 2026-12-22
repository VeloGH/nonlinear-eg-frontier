# No Superlinear Acceleration for Unanchored Extragradient on Nonlinear Saddle-Point and Cocoercive Problems

[![Paper](https://img.shields.io/badge/Paper-25_pages_PDF-b31b1b.svg)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean_4-46_theorems_(64_total)_|_0_sorry-blue.svg)](lean/NonlinearEGImpossibility.lean)
[![Verification](https://img.shields.io/badge/Verification-109%2F109_checks_passing-2ea44f.svg)](src/verify_all.py)
[![License](https://img.shields.io/badge/License-MIT-555555.svg)](LICENSE)

**Universal impossibility via chained catapults** proving that superlinear long-step acceleration for unanchored Extragradient (such as Mellin $r=1$ at $O(T^{-4/3})$ and Hurwitz-Reflected EAG at $O(T^{-2})$ on linear skew-symmetric games) is strictly a linear phenomenon and collapses completely under nonlinearity.

---

## Core Results

| Result | Operator Class | Schedule Scope | Worst-Case Lower Bound / Witness |
| :--- | :--- | :--- | :--- |
| **Theorem 1 & Lemma 1** | Linear skew-symmetric rotations $`F_\omega(z) = \omega J z`$ | All real unequal $`(\alpha_t, \beta_t) \in \mathbb{R}^{2T}`$ (equal $`h_t \ge 0`$ in Lem. 1) | $`\mathcal{V}_{\mathrm{lin}} \ge [4\max(1/2, S)]^{-1}`$; exact Poisson–Jensen $`\beta`$-identity $`\int_0^\infty \omega^{-2}\log\lvert M(i\omega)\rvert^2 d\omega = \pi\lvert\beta\rvert`$ ($`\alpha\beta \ge 0`$); universal $`\ell_1`$-budget $`\sum_{\lvert\beta_t\rvert \le T/\log T} \lvert\beta_t\rvert \le 10T`$; tail-energy dominance $`\mathcal{V}_{\mathrm{lin}}(h) \ge [4\binom{M+2}{2}\max(1/2, T_M)]^{-1}`$ |
| **Proposition 2 & Lemma 2** | **Native** 1-cocoercive linear rotations $`F_\omega^{\mathrm{coco}}(z) = \omega^2 z + \omega\sqrt{1-\omega^2}Jz`$ | **All** $`h \in \mathbb{R}_{\ge 0}^T`$ (zero reliance on $`\mathcal{V}_{\mathrm{lin}}`$) | $`\mathcal{V}_{\mathrm{coco}}(h) \ge \mathcal{V}_{\mathrm{coco\text{-}lin}}(h) \ge [4\max(1/2, S_{\mathrm{coco}})]^{-1}`$ ($`S_{\mathrm{coco}} = \sum(2h_t + h_t^2)`$); exact half-plane Poisson–Jensen identity $`\Psi_R(h)`$; native $`\ell_1`$-budget $`\sum_{h_t \le T/\log T} h_t \le 25T`$; native tail-energy dominance $`[4\binom{M+5}{5}\max(1/2, S_{\mathrm{coco},M})]^{-1}`$ |
| **Theorem 2 & Lemma 3** | Pairwise monotone 1-Lipschitz PEP | **All** $`h \in \mathbb{R}_{\ge 0}^T`$ | $`\mathcal{V}_{\mathrm{PEP\text{-}mono\text{-}1Lip}}(h) = \Omega\left(T^{-1} (\log_2 T)^{-3}\right)`$ via the $`\pi/2`$-angle chained catapult (explodes Mellin $`r=1`$ to $`2.56 \times 10^6`$ at $`T=4096`$, $`7.84 \times 10^{10}\times`$ above linear) |
| **Theorem 3(a) & Lemma 5** | **Global** 1-cocoercive & monotone 1-Lipschitz (Kirszbraun) | **All** $`h \in \mathbb{R}_{\ge 0}^T`$ (zero balance assumption) | $`\mathcal{V}_{\mathrm{mono\text{-}1Lip}}(h) = \Omega\left(T^{-4/3}(\log_2 T)^{-8/3}\right)`$ and $`\mathcal{V}_{\mathrm{coco}}(h) = \Omega\left(T^{-4/3}(\log_2 T)^{-17/3}\right)`$ via the all-pairs-proved zero-deficit ($`\mu = 1.05/h`$) Kirszbraun chained catapult |
| **Theorem 3(b), Lemma 6 & Corollary 1** | **Global** 1-cocoercive & monotone 1-Lipschitz (Kirszbraun) | $`C_{\mathrm{bal}}`$-quadratically regular $`h`$ (Def. 1, $`H \ge 100`$, $`h_{k_{j+1}} \le \frac{1}{C_{\mathrm{coco}}} h_{k_j}^2`$); plus Mellin $`r=1`$ ($`H = T^{0.36}`$) & Silver ($`H = T^{0.72}`$) | $`\mathcal{V}_{\mathrm{mono\text{-}1Lip}}(h) = \Omega\left(T^{-1}(\log_2 T)^{-3}\right)`$ and $`\mathcal{V}_{\mathrm{coco}}(h) = \Omega\left(T^{-1}(\log_2 T)^{-6}\right)`$ via the all-pairs-proved Full-$`H^2`$ Kirszbraun catapult (bit-exact `cv = 0.0`); **Corollary 1** proves $`\mathcal{V}_{\mathrm{mono\text{-}1Lip}}(h) \ge \mathcal{V}_{\mathrm{coco}}(h) = \Omega(T^2) \to \infty`$ for both Mellin $`r=1`$ (bit-reversal) and Silver stepsizes |
| **Theorem 4** | Explicit closed-form $`C^{1,1}`$ global convex–concave saddle ($`c_1 \ge 0`$) & 1D 1-smooth convex | Mellin $`r=1`$, Hurwitz-Reflected EAG, clustered long-step schedules | Breaks Mellin $`r=1`$ by **472.9×** at $`T=2048`$ (`3.870e-02` vs. `8.185e-05`, $`F_\Phi(0)=0`$) with exact single-firing Huber hinges; 1D convex $`f_\mu`$ explodes Hurwitz-Reflected EAG to **2.874 × 10⁵** at $`T=512`$ |

---

## Repository Structure

```text
nonlinear-eg-frontier/
├── paper/
│   ├── main.tex                          # Complete 25-page LaTeX manuscript
│   └── main.pdf                          # Compiled PDF with all 4 figures & 4 tables
├── lean/
│   ├── lean-toolchain                    # Pinned toolchain: leanprover/lean4:v4.37.1
│   └── NonlinearEGImpossibility.lean     # Self-contained Lean 4 formalization (46 substantive theorems, 64 total, 0 sorry)
├── src/
│   ├── schedules.py                      # Constant, Mellin r=1, Silver, critical h^{-2}-tail, and Hurwitz-Reflected schedules
│   ├── catapults.py                      # All 3 chained catapults, explicit C^{1,1} saddle, 2D hinge, 1D convex witnesses
│   ├── bm_pep.py                         # 6D Burer-Monteiro PEP solver (monotone 1-Lipschitz & 1-cocoercive)
│   ├── verify_all.py                     # 109-check deterministic end-to-end verification + 203-schedule fuzz suite
│   └── generate_figures.py               # Reproduces all 4 publication figures from results/verified_metrics.json
├── figures/
│   ├── fig1_impossibility_landscape.png
│   ├── fig2_chained_catapult_verification.png
│   ├── fig3_explicit_saddle_and_1d_blowup.png
│   └── fig4_critical_h2_frontier.png
├── results/
│   └── verified_metrics.json             # Exact numerical metrics produced by src/verify_all.py
├── LICENSE                               # MIT License
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Run the 109-Check Verification Suite & Regenerate Figures
```bash
pip install -r requirements.txt
python src/verify_all.py
python src/generate_figures.py
```

### 2. Machine-Check All 46 Substantive Lean 4 Theorems (Zero Dependencies)
Requires Lean 4 (`v4.37.1` or compatible Lean 4 with core `grind`; zero external Mathlib dependencies):
```bash
lean lean/NonlinearEGImpossibility.lean
```
All checked theorems depend exclusively on the standard Lean axioms `[propext, Classical.choice, Quot.sound]`, with zero `sorry` and zero warnings.

### 3. Recompile the Paper
```bash
tectonic paper/main.tex
```

---

## Transparency of Proof Scope

- **Machine-checked in Lean 4 (46 substantive theorems across Sections 1–8; 64 total declarations including ordered-ring helpers):** Universal skew-symmetric linear energy floor (Theorem 1.1), $`Q_1(x)`$ polynomial lower bounds (Lemma 1 algebraic core), native 1-cocoercive rotation modulus expansion, linear floor, Weierstrass bound, and tail-dominance polynomial bounds (Proposition 2.1 & Lemma 2 algebraic core), exact Korpelevich contraction/expansion identity (Proposition 1), $`\pi/2`$-angle catapult core inequalities (Lemma 3), exact Kirszbraun 1-cocoercivity equivalence, exact Zero-Deficit cross-block trigonometric identity, and both 1-cocoercive catapult step cores (Lemmas 4–6), global monotonicity, sharp 1-Lipschitzness ($`L_H = 1 - \omega^2`$ in 2D and $`L_H + \omega_{\max} \le 1`$ in $`\mathbb{R}^{2M+2}`$), and equilibrium condition $`F_\Phi(0)=0`$ ($`c_1 \ge 0`$) of the explicit $`C^{1,1}`$ saddle and Huber-clipped hinge, plus global 1-cocoercivity and sign-flip amplification law on the 1D asymmetric quadratic (Theorem 4).
- **Analytic proofs in the paper:** Exact skew-symmetric Poisson–Jensen $`\beta`$-identity and $`\ell_1`$-budget (Theorem 1.2–1.3), exact half-plane 1-cocoercive Poisson–Jensen identity $`\Psi_R(h)`$ and native $`\ell_1`$-budget (Proposition 2.2–2.3), native 1-cocoercive exponential lower bound avoiding $`(h,\omega)=(2,1/2)`$ and downward-induction tail-energy dominance (Lemmas 1–2), complete all-pairs feasibility proofs for all three catapults (Lemmas 3, 5, 6), dyadic pigeonholing and AM–GM chaining (Theorems 2–3), and single-scale asymptotic global divergence of Mellin $`r=1`$ and Silver stepsizes (Corollary 1).
- **Deterministic numerical verification (`src/verify_all.py`):** 109/109 checks covering quadrature verification of both Poisson–Jensen identities (skew-symmetric and native 1-cocoercive $`\Psi_R(h)`$), exact $`O(N^2)`$ all-pairs checks on all catapult trajectories plus 203 adversarial fuzz schedules (103 Zero-Deficit + 100 Full-$`H^2`$, zero violations), single-scale Mellin $`r=1`$ and Silver Full-$`H^2`$ verification (Corollary 1), random-pair global checks on the explicit $`C^{1,1}`$ saddle, 6D Burer–Monteiro PEP phase transitions at $`H = 1/L`$ and $`H = 2/L`$, and the midpoint-shifted critical $`h^{-2}`$-tail frontier.
