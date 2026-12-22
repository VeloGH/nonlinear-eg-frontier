/-!
# Formal Machine-Checked Proofs for the Nonlinear Extragradient Impossibility Frontier

Self-contained Lean 4 formalization (zero external dependencies, zero `sorry`, zero custom axioms)
of the core algebraic, geometric, and spectral theorems establishing impossibility of superlinear
acceleration for unanchored Extragradient on nonlinear 1-cocoercive and monotone 1-Lipschitz operators:

  * Section 1 (`eg_imag_modulus_sq`, `eg_gamma_le_alpha_sq`, `eg_gamma_le_two_prod`,
               `eg_imag_factor_ge_linear`, `weierstrass_prod_lower_bound`,
               `eg_universal_linear_floor`):
      Universal Linear-Rotation Energy Floor for arbitrary real unequal schedules `(alpha_t, beta_t)`.
  * Section 2 (`q1_ge_three_quarters`, `q1_ge_one_minus_x`, `q1_ge_seven_of_ge_three`,
               `q1_ge_half_sq_plus_one`, `two_point_q1_product_ge`):
      Exact polynomial lower bounds for `Q_1(x) = 1 - x + x^2` powering the Two-Regime Tail-Energy Lemma.
  * Section 3 (`korpelevich_exact_identity`, `korpelevich_contraction_le_one`,
               `korpelevich_expansion_gt_one`):
      Exact Korpelevich Lyapunov identity showing the sharp phase transition at `h = 1`.
  * Section 4 (`pi2_catapult_mono_origin`, `pi2_catapult_mono_prev`, `pi2_catapult_lip_prev`,
               `pi2_catapult_lip_origin`, `pi2_catapult_post_mono`):
      Exact pairwise monotonicity and 1-Lipschitzness of the `pi/2`-Angle Chained Catapult step.
  * Section 5 (`kirszbraun_equivalence`, `coco_boundary_rot_exact`, `coco_strict_rot_slack`,
               `coco_full_h2_constraints`, `coco_zero_deficit_constraints`,
               `coco_zero_deficit_post_inner`):
      Exact Kirszbraun 1-cocoercivity equivalence, strictly 1-cocoercive rotation slack,
      and both the Full-`H^2` and Zero-Deficit (`mu = 1/h`) Kirszbraun Chained Catapult steps.
  * Section 6 (`saddle_2d_monotone`, `saddle_2d_sharp_1lip`, `saddle_block_1lip`,
               `huber_clip_monotone`, `huber_clip_1lip`):
      Global monotonicity and sharp 1-Lipschitzness (`L_H = 1 - omega^2` in 2D,
      `L_H + omega_max <= 1` in `R^{2M+2}`) of the explicit closed-form `C^{1,1}` convex-concave
      saddle operator with Huber-clipped hinges.
  * Section 7 (`asym_1d_cocoercive`, `asym_1d_sign_flip_step`):
      Global 1-cocoercivity and exact sign-flip amplification law `x_+ = (1 - beta + alpha*beta*mu) x`
      on the 1D `1`-smooth convex asymmetric quadratic.
  * Section 8 (`coco_rot_modulus_sq`, `coco_rot_ge_linear`, `coco_weierstrass_floor`,
               `coco_rot_ge_three_sixteenths`, `coco_rot_ge_28_at_6`,
               `coco_rot_ge_quarter_sq`, `coco_rot_ge_four_ninths_of_ge_seven`,
               `coco_zero_deficit_cross_block_exact`, `huber_clip_zero_of_nonpos`):
      Native 1-cocoercive linear spectral floor `S_coco = sum(2*h + h^2)`, algebraic cores of the
      1-cocoercive Tail-Energy Dominance Lemma (avoiding the isolated zero at `(h, omega) = (2, 1/2)`),
      exact Zero-Deficit cross-block nonnegativity identity, and `c1 >= 0` saddle origin condition.
-/

namespace NonlinearEGImpossibility

open Lean.Grind

/-- Linearly ordered commutative ring extending Lean 4 core's `Lean.Grind.CommRing` and `LE`.
    Satisfied by `ℤ`, `ℚ`, and `ℝ`. -/
class OrderedCommRing (R : Type) extends CommRing R, LE R where
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : R}, a ≤ b → b ≤ a → a = b
  add_le_add_left : ∀ {a b : R} (c : R), a ≤ b → c + a ≤ c + b
  mul_nonneg : ∀ {a b : R}, (0 : R) ≤ a → (0 : R) ≤ b → (0 : R) ≤ a * b
  zero_le_one : (0 : R) ≤ (1 : R)
  le_total : ∀ a b : R, a ≤ b ∨ b ≤ a

section OrderLemmas

variable {R : Type} [OCR : OrderedCommRing R]

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  have hc1 : a + c = c + a := by grind
  have hc2 : b + c = c + b := by grind
  rw [hc1, hc2]
  exact OCR.add_le_add_left c h

theorem add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OCR.le_trans (add_le_add_right h1 c) (OCR.add_le_add_left b h2)

theorem add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h := add_le_add ha hb
  have hz : (0 : R) + 0 = 0 := by grind
  rw [hz] at h
  exact h

theorem le_add_of_nonneg_right {a b : R} (hb : (0 : R) ≤ b) : a ≤ a + b := by
  have h := OCR.add_le_add_left a hb
  have hz : a + 0 = a := by grind
  rw [hz] at h
  exact h

theorem le_add_of_nonneg_left {a b : R} (ha : (0 : R) ≤ a) : b ≤ a + b := by
  have h := add_le_add_right ha b
  have hz : (0 : R) + b = b := by grind
  rw [hz] at h
  exact h

theorem sub_nonneg_of_le {a b : R} (h : a ≤ b) : (0 : R) ≤ b - a := by
  have h1 := add_le_add_right h (-a)
  have hz : a + (-a) = 0 := by grind
  have hs : b + (-a) = b - a := by grind
  rw [hz, hs] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : (0 : R) ≤ b - a) : a ≤ b := by
  have h1 := add_le_add_right h a
  have hz : (0 : R) + a = a := by grind
  have hs : (b - a) + a = b := by grind
  rw [hz, hs] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : R} (ha : a ≤ 0) : (0 : R) ≤ -a := by
  have h := sub_nonneg_of_le ha
  have hs : (0 : R) - a = -a := by grind
  rw [hs] at h
  exact h

theorem mul_le_mul_of_nonneg_left {a b c : R} (h : a ≤ b) (hc : (0 : R) ≤ c) :
    c * a ≤ c * b := by
  have hsub : (0 : R) ≤ b - a := sub_nonneg_of_le h
  have hmul : (0 : R) ≤ c * (b - a) := OCR.mul_nonneg hc hsub
  have heq : c * (b - a) = c * b - c * a := by grind
  rw [heq] at hmul
  exact le_of_sub_nonneg hmul

theorem mul_le_mul_of_nonneg_right {a b c : R} (h : a ≤ b) (hc : (0 : R) ≤ c) :
    a * c ≤ b * c := by
  have h1 := mul_le_mul_of_nonneg_left h hc
  have e1 : c * a = a * c := by grind
  have e2 : c * b = b * c := by grind
  rw [e1, e2] at h1
  exact h1

theorem sq_nonneg (a : R) : (0 : R) ≤ a * a := by
  rcases OCR.le_total 0 a with h | h
  · exact OCR.mul_nonneg h h
  · have hn : (0 : R) ≤ -a := neg_nonneg_of_nonpos h
    have hmul : (0 : R) ≤ (-a) * (-a) := OCR.mul_nonneg hn hn
    have heq : (-a) * (-a) = a * a := by grind
    rw [heq] at hmul
    exact hmul

theorem two_nonneg : (0 : R) ≤ (2 : R) := by
  have h := add_nonneg OCR.zero_le_one OCR.zero_le_one
  have e : (1 : R) + 1 = 2 := by grind
  rw [e] at h
  exact h

theorem four_nonneg : (0 : R) ≤ (4 : R) := by
  have h := add_nonneg (two_nonneg (R := R)) (two_nonneg (R := R))
  have e : (2 : R) + 2 = 4 := by grind
  rw [e] at h
  exact h

theorem sum_sq_nonneg (a b : R) : (0 : R) ≤ a * a + b * b :=
  add_nonneg (sq_nonneg a) (sq_nonneg b)

theorem mul_le_mul_nonneg {a b c d : R}
    (ha : (0 : R) ≤ a) (hc : (0 : R) ≤ c) (hab : a ≤ b) (hcd : c ≤ d) :
    a * c ≤ b * d := by
  have hb : (0 : R) ≤ b := OCR.le_trans ha hab
  exact OCR.le_trans (mul_le_mul_of_nonneg_right hab hc) (mul_le_mul_of_nonneg_left hcd hb)

theorem le_of_mul_le_mul_pos_left {a b c : R} (hstrict : c * a ≤ c * b)
    (hcancel : ∀ x : R, (0 : R) ≤ c * x → (0 : R) ≤ x) : a ≤ b := by
  have hsub : (0 : R) ≤ c * b - c * a := sub_nonneg_of_le hstrict
  have heq : c * b - c * a = c * (b - a) := by grind
  rw [heq] at hsub
  exact le_of_sub_nonneg (hcancel (b - a) hsub)

/-- Helper: nonnegative part `max(0, x)` using decidable order or explicit case split. -/
def posPart [DecidableRel (· ≤ · : R → R → Prop)] (x : R) : R :=
  if (0 : R) ≤ x then x else 0

theorem posPart_nonneg [DecidableRel (· ≤ · : R → R → Prop)] (x : R) :
    (0 : R) ≤ posPart x := by
  unfold posPart
  split
  · assumption
  · exact OCR.le_refl 0

theorem le_posPart [DecidableRel (· ≤ · : R → R → Prop)] (x : R) :
    x ≤ posPart x := by
  unfold posPart
  split
  · exact OCR.le_refl x
  · rename_i h
    rcases OCR.le_total 0 x with h1 | h2
    · exact absurd h1 h
    · exact h2

end OrderLemmas

-- =============================================================================
-- SECTION 1: UNIVERSAL LINEAR-ROTATION ENERGY FLOOR (THEOREM 1a)
-- =============================================================================
section LinearRotationFloor

variable {R : Type} [OCR : OrderedCommRing R]

/-- Squared modulus of one arbitrary unequal-stepsize EG step `(a, b)` on `i*omega`
    with `u = omega^2`: `|1 - i b omega - a b omega^2|^2 = (1 - a b u)^2 + b^2 u`. -/
def egImagSq (a b u : R) : R :=
  (1 - a * b * u) * (1 - a * b * u) + b * b * u

/-- Linear energy coefficient `gamma(a, b) = b * (2*a - b)`. -/
def egGamma (a b : R) : R := b * (2 * a - b)

/-- Theorem 1.1: Exact expansion of `|M_t(i*omega)|^2` for arbitrary real `(a, b)`. -/
theorem eg_imag_modulus_sq (a b u : R) :
    egImagSq a b u = 1 - egGamma a b * u + (a * b) * (a * b) * (u * u) := by
  unfold egImagSq egGamma
  grind

/-- Theorem 1.2: Universal upper bound `gamma(a, b) <= a^2` via `a^2 - b(2a-b) = (a - b)^2 >= 0`. -/
theorem eg_gamma_le_alpha_sq (a b : R) : egGamma a b ≤ a * a := by
  apply le_of_sub_nonneg
  have h : a * a - egGamma a b = (a - b) * (a - b) := by
    unfold egGamma; grind
  rw [h]
  exact sq_nonneg (a - b)

/-- Theorem 1.3: Whenever `gamma(a, b) >= 0`, we have `gamma(a, b) <= 2*a*b`
    and `0 <= a*b`, linking the linear energy `S` directly to the catapult product `a*b`. -/
theorem eg_gamma_le_two_prod (a b : R) : egGamma a b ≤ 2 * (a * b) := by
  apply le_of_sub_nonneg
  have h : 2 * (a * b) - egGamma a b = b * b := by
    unfold egGamma; grind
  rw [h]
  exact sq_nonneg b

theorem eg_prod_nonneg_of_gamma_nonneg {a b : R} (hg : (0 : R) ≤ egGamma a b) :
    (0 : R) ≤ 2 * (a * b) :=
  OCR.le_trans hg (eg_gamma_le_two_prod a b)

/-- Theorem 1.4: Pointwise linear lower bound `|M_t(i*omega)|^2 >= 1 - g*u` whenever
    `g >= egGamma a b` and `u >= 0` (in particular for `g = max(0, egGamma a b)`). -/
theorem eg_imag_factor_ge_linear {a b u g : R} (hu : (0 : R) ≤ u) (hg : egGamma a b ≤ g) :
    1 - g * u ≤ egImagSq a b u := by
  rw [eg_imag_modulus_sq]
  have h1 : (0 : R) ≤ (g - egGamma a b) * u := OCR.mul_nonneg (sub_nonneg_of_le hg) hu
  have h2 : (0 : R) ≤ (a * b * u) * (a * b * u) := sq_nonneg (a * b * u)
  apply le_of_sub_nonneg
  have heq : (1 - egGamma a b * u + a * b * (a * b) * (u * u)) - (1 - g * u) =
      (g - egGamma a b) * u + (a * b * u) * (a * b * u) := by grind
  rw [heq]
  exact add_nonneg h1 h2

/-- Product of `egImagSq a b u` across an arbitrary schedule `sched : List (R × R)`. -/
def egImagProd (u : R) : List (R × R) → R
  | [] => 1
  | (a, b) :: rest => egImagSq a b u * egImagProd u rest

/-- Sum of upper bounds `gs : List R` (e.g. `gamma_t^+`). -/
def listSum : List R → R
  | [] => 0
  | x :: rest => x + listSum rest

/-- Theorem 1.5 (Weierstrass Product Lower Bound for Arbitrary Schedules):
    If every step `(a_t, b_t)` has nonnegative upper bound `g_t >= egGamma a_t b_t`
    and `u >= 0` satisfies `u * sum(g_t) <= 1`, then `egImagProd u sched >= 1 - u * sum(g_t)`. -/
theorem weierstrass_prod_lower_bound (u : R) (hu : (0 : R) ≤ u) :
    ∀ (sched : List (R × R)) (gs : List R),
      sched.length = gs.length →
      (∀ i (h1 : i < sched.length) (h2 : i < gs.length),
        (0 : R) ≤ gs[i] ∧ egGamma (sched[i]).1 (sched[i]).2 ≤ gs[i]) →
      u * listSum gs ≤ 1 →
      1 - u * listSum gs ≤ egImagProd u sched
  | [], [], _, _, _ => by
      simp [egImagProd, listSum]
      have h : (1 : R) - u * 0 = 1 := by grind
      rw [h]
      exact OCR.le_refl 1
  | (a, b) :: srest, g :: grest, hlen, hdom, hsum => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      have h0 := hdom 0 (by simp) (by simp)
      simp only [List.getElem_cons_zero] at h0
      have hg_nonneg : (0 : R) ≤ g := h0.1
      have hgamma_le : egGamma a b ≤ g := h0.2
      have hrest_dom : ∀ i (h1 : i < srest.length) (h2 : i < grest.length),
          (0 : R) ≤ grest[i] ∧ egGamma (srest[i]).1 (srest[i]).2 ≤ grest[i] := by
        intro i h1 h2
        have hi := hdom (i + 1) (by simpa using h1) (by simpa using h2)
        simpa using hi
      have hsum_rest_nonneg : (0 : R) ≤ listSum grest := by
        clear hsum hgamma_le hg_nonneg h0 hdom a b g
        induction grest generalizing srest with
        | nil => simp [listSum]; exact OCR.le_refl 0
        | cons x xs ih =>
          cases srest with
          | nil => simp at hlen
          | cons p ps =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
            have hx := hrest_dom 0 (by simp) (by simp)
            simp only [List.getElem_cons_zero] at hx
            have hxs : (0 : R) ≤ listSum xs := ih ps hlen (by
              intro i h1 h2
              have hi := hrest_dom (i + 1) (by simpa using h1) (by simpa using h2)
              simpa using hi)
            simp only [listSum]
            exact add_nonneg hx.1 hxs
      have hug_nonneg : (0 : R) ≤ u * g := OCR.mul_nonneg hu hg_nonneg
      have hurest_nonneg : (0 : R) ≤ u * listSum grest := OCR.mul_nonneg hu hsum_rest_nonneg
      have hsum_split : u * listSum (g :: grest) = u * g + u * listSum grest := by
        simp only [listSum]; grind
      rw [hsum_split] at hsum
      have hurest_le : u * listSum grest ≤ 1 :=
        OCR.le_trans (le_add_of_nonneg_left hug_nonneg) hsum
      have hug_le : u * g ≤ 1 :=
        OCR.le_trans (le_add_of_nonneg_right hurest_nonneg) hsum
      have ih := weierstrass_prod_lower_bound u hu srest grest hlen hrest_dom hurest_le
      have hfac : 1 - g * u ≤ egImagSq a b u := eg_imag_factor_ge_linear hu hgamma_le
      have hfac' : 1 - u * g ≤ egImagSq a b u := by
        have e : u * g = g * u := by grind
        rw [e]; exact hfac
      have h1_nonneg : (0 : R) ≤ 1 - u * g := sub_nonneg_of_le hug_le
      have h2_nonneg : (0 : R) ≤ 1 - u * listSum grest := sub_nonneg_of_le hurest_le
      have hmul : (1 - u * g) * (1 - u * listSum grest) ≤
          egImagSq a b u * egImagProd u srest :=
        mul_le_mul_nonneg h1_nonneg h2_nonneg hfac' ih
      have hweier : 1 - (u * g + u * listSum grest) ≤
          (1 - u * g) * (1 - u * listSum grest) := by
        apply le_of_sub_nonneg
        have heq : (1 - u * g) * (1 - u * listSum grest) - (1 - (u * g + u * listSum grest)) =
            (u * g) * (u * listSum grest) := by grind
        rw [heq]
        exact OCR.mul_nonneg hug_nonneg hurest_nonneg
      simp only [egImagProd]
      rw [hsum_split]
      exact OCR.le_trans hweier hmul

/-- Theorem 1.6 (Universal Linear-Rotation Energy Floor):
    At any `u >= 0` with `2 * u * sum(g_t) <= 1`, the squared spectral norm satisfies
    `2 * egImagProd u sched >= 1`, hence `u * egImagProd u sched >= u / 2 = 1 / (4 * max(1/2, S))`. -/
theorem eg_universal_linear_floor (u : R) (hu : (0 : R) ≤ u)
    (sched : List (R × R)) (gs : List R)
    (hlen : sched.length = gs.length)
    (hdom : ∀ i (h1 : i < sched.length) (h2 : i < gs.length),
      (0 : R) ≤ gs[i] ∧ egGamma (sched[i]).1 (sched[i]).2 ≤ gs[i])
    (h2sum : 2 * (u * listSum gs) ≤ 1) :
    1 ≤ 2 * egImagProd u sched := by
  have hsum_nonneg : (0 : R) ≤ listSum gs := by
    clear h2sum
    induction gs generalizing sched with
    | nil => simp [listSum]; exact OCR.le_refl 0
    | cons x xs ih =>
      cases sched with
      | nil => simp at hlen
      | cons p ps =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
        have hx := hdom 0 (by simp) (by simp)
        simp only [List.getElem_cons_zero] at hx
        have hxs := ih ps hlen (by
          intro i h1 h2
          have hi := hdom (i + 1) (by simpa using h1) (by simpa using h2)
          simpa using hi)
        simp only [listSum]; exact add_nonneg hx.1 hxs
  have hus_nonneg : (0 : R) ≤ u * listSum gs := OCR.mul_nonneg hu hsum_nonneg
  have hsum_le : u * listSum gs ≤ 1 := by
    have hle : u * listSum gs ≤ 2 * (u * listSum gs) := by
      apply le_of_sub_nonneg
      have e : 2 * (u * listSum gs) - u * listSum gs = u * listSum gs := by grind
      rw [e]; exact hus_nonneg
    exact OCR.le_trans hle h2sum
  have hw := weierstrass_prod_lower_bound u hu sched gs hlen hdom hsum_le
  have hw2 := mul_le_mul_of_nonneg_left hw (two_nonneg (R := R))
  have h1le : 1 ≤ 2 * (1 - u * listSum gs) := by
    apply le_of_sub_nonneg
    have e : 2 * (1 - u * listSum gs) - 1 = 1 - 2 * (u * listSum gs) := by grind
    rw [e]
    exact sub_nonneg_of_le h2sum
  exact OCR.le_trans h1le hw2

end LinearRotationFloor

-- =============================================================================
-- SECTION 2: POLYNOMIAL BOUNDS FOR Q_1(x) = 1 - x + x^2 (TAIL-ENERGY LEMMA CORE)
-- =============================================================================
section Q1Bounds

variable {R : Type} [OCR : OrderedCommRing R]

def Q1 (x : R) : R := 1 - x + x * x

/-- Theorem 2.1: Exact floor `4 * Q1(x) = 3 + (2x - 1)^2 >= 3` (i.e. `Q1(x) >= 3/4`). -/
theorem q1_ge_three_quarters (x : R) : (3 : R) ≤ 4 * Q1 x := by
  apply le_of_sub_nonneg
  have h : 4 * Q1 x - 3 = (2 * x - 1) * (2 * x - 1) := by
    unfold Q1; grind
  rw [h]
  exact sq_nonneg (2 * x - 1)

/-- Theorem 2.2: Linear minorant `Q1(x) >= 1 - x` for all `x`. -/
theorem q1_ge_one_minus_x (x : R) : 1 - x ≤ Q1 x := by
  apply le_of_sub_nonneg
  have h : Q1 x - (1 - x) = x * x := by unfold Q1; grind
  rw [h]
  exact sq_nonneg x

/-- Theorem 2.3: Supercritical amplification `Q1(x) >= 7` for all `x >= 3`,
    used in the single-frequency Tail-Energy Lemma (`omega^2 = 3 / h_{(r)}^2`). -/
theorem q1_ge_seven_of_ge_three {x : R} (hx : (3 : R) ≤ x) : (7 : R) ≤ Q1 x := by
  apply le_of_sub_nonneg
  have h : Q1 x - 7 = (x - 3) * (x + 2) := by unfold Q1; grind
  rw [h]
  have h1 : (0 : R) ≤ x - 3 := sub_nonneg_of_le hx
  have h2 : (0 : R) ≤ x + 2 := by
    have h3 : (0 : R) ≤ (5 : R) := by
      have f := add_nonneg (four_nonneg (R := R)) OCR.zero_le_one
      have e : (4 : R) + 1 = 5 := by grind
      rw [e] at f; exact f
    have hle : (5 : R) ≤ x + 2 := by
      have ha := add_le_add_right hx 2
      have e : (3 : R) + 2 = 5 := by grind
      rw [e] at ha; exact ha
    exact OCR.le_trans h3 hle
  exact OCR.mul_nonneg h1 h2

/-- Theorem 2.4: Quadratic growth `2 * Q1(x) >= x^2 + 2` for all `x >= 2`. -/
theorem q1_ge_half_sq_plus_one {x : R} (hx : (2 : R) ≤ x) : x * x + 2 ≤ 2 * Q1 x := by
  apply le_of_sub_nonneg
  have h : 2 * Q1 x - (x * x + 2) = x * (x - 2) := by unfold Q1; grind
  rw [h]
  exact OCR.mul_nonneg (OCR.le_trans (two_nonneg (R := R)) hx) (sub_nonneg_of_le hx)

/-- Theorem 2.5: Two-point product amplification `4 * Q1(x) * Q1(4x) >= 9` for all `2x >= 1`. -/
theorem two_point_q1_product_ge {x : R} (hx : (1 : R) ≤ 2 * x) :
    (9 : R) ≤ 4 * (Q1 x * Q1 (4 * x)) := by
  have hq1 : (3 : R) ≤ 4 * Q1 x := q1_ge_three_quarters x
  have hq4 : (3 : R) ≤ Q1 (4 * x) := by
    apply le_of_sub_nonneg
    have h : Q1 (4 * x) - 3 = (2 * x - 1) * (8 * x + 2) := by unfold Q1; grind
    rw [h]
    have h1 : (0 : R) ≤ 2 * x - 1 := sub_nonneg_of_le hx
    have h2 : (0 : R) ≤ 8 * x + 2 := by
      have hpos : (0 : R) ≤ 4 * (2 * x) + 2 :=
        add_nonneg (OCR.mul_nonneg (four_nonneg (R := R)) (OCR.le_trans OCR.zero_le_one hx))
          (two_nonneg (R := R))
      have e : 4 * (2 * x) + 2 = 8 * x + 2 := by grind
      rw [e] at hpos; exact hpos
    exact OCR.mul_nonneg h1 h2
  have h3_nonneg : (0 : R) ≤ (3 : R) := by
    have h := add_nonneg (two_nonneg (R := R)) OCR.zero_le_one
    have e : (2 : R) + 1 = 3 := by grind
    rw [e] at h; exact h
  have hmul := mul_le_mul_nonneg h3_nonneg h3_nonneg hq1 hq4
  have e1 : (3 : R) * 3 = 9 := by grind
  have e2 : 4 * Q1 x * Q1 (4 * x) = 4 * (Q1 x * Q1 (4 * x)) := by grind
  rw [e1, e2] at hmul
  exact hmul

end Q1Bounds

-- =============================================================================
-- SECTION 3: EXACT KORPELEVICH LYAPUNOV IDENTITY & h = 1 PHASE TRANSITION
-- =============================================================================
section KorpelevichIdentity

variable {R : Type} [OCR : OrderedCommRing R]

/-- Abstract 4D vector helper (covers 1D, 2D, and 4D catapult geometry simultaneously). -/
structure V4 (R : Type) where
  x0 : R
  x1 : R
  x2 : R
  x3 : R

def vdot (u v : V4 R) : R :=
  u.x0 * v.x0 + u.x1 * v.x1 + u.x2 * v.x2 + u.x3 * v.x3

def vnorm2 (u : V4 R) : R := vdot u u

def vadd (u v : V4 R) : V4 R := ⟨u.x0 + v.x0, u.x1 + v.x1, u.x2 + v.x2, u.x3 + v.x3⟩
def vsub (u v : V4 R) : V4 R := ⟨u.x0 - v.x0, u.x1 - v.x1, u.x2 - v.x2, u.x3 - v.x3⟩
def vsmul (c : R) (u : V4 R) : V4 R := ⟨c * u.x0, c * u.x1, c * u.x2, c * u.x3⟩

theorem vnorm2_nonneg (u : V4 R) : (0 : R) ≤ vnorm2 u := by
  unfold vnorm2 vdot
  exact add_nonneg (add_nonneg (add_nonneg (sq_nonneg u.x0) (sq_nonneg u.x1)) (sq_nonneg u.x2))
    (sq_nonneg u.x3)

/-- Theorem 3.1 (Exact Korpelevich Lyapunov Identity):
    For `z_m = z - h * g` and `z_+ = z - h * g_m`,
      `||z_+||^2 = ||z||^2 - 2 h <z_m, g_m> + h^2 (||g_m - g||^2 - ||z_m - z||^2) + h^2 (h^2 - 1) ||g||^2`.
    This exact identity governs BOTH contraction for `h <= 1` and catapult expansion for `h > 1`. -/
theorem korpelevich_exact_identity (z g gm : V4 R) (h : R) :
    let zm := vsub z (vsmul h g)
    let zp := vsub z (vsmul h gm)
    vnorm2 zp = vnorm2 z - 2 * h * vdot zm gm
      + h * h * (vnorm2 (vsub gm g) - vnorm2 (vsub zm z))
      + h * h * (h * h - 1) * vnorm2 g := by
  simp only [vnorm2, vdot, vsub, vsmul]
  grind

/-- Theorem 3.2 (Contraction for `h <= 1`):
    Whenever `h >= 0`, `h^2 <= 1`, `<z_m, g_m> >= 0` (monotonicity vs `z* = 0`),
    and `||g_m - g||^2 <= ||z_m - z||^2` (1-Lipschitzness), we have `||z_+||^2 <= ||z||^2`. -/
theorem korpelevich_contraction_le_one (z g gm : V4 R) (h : R)
    (hh : (0 : R) ≤ h) (hh1 : h * h ≤ 1)
    (hmono : (0 : R) ≤ vdot (vsub z (vsmul h g)) gm)
    (hlip : vnorm2 (vsub gm g) ≤ vnorm2 (vsub (vsub z (vsmul h g)) z)) :
    vnorm2 (vsub z (vsmul h gm)) ≤ vnorm2 z := by
  rw [korpelevich_exact_identity z g gm h]
  have t1 : (0 : R) ≤ 2 * h * vdot (vsub z (vsmul h g)) gm :=
    OCR.mul_nonneg (OCR.mul_nonneg (two_nonneg (R := R)) hh) hmono
  have t2 : (0 : R) ≤ h * h * (vnorm2 (vsub (vsub z (vsmul h g)) z) - vnorm2 (vsub gm g)) :=
    OCR.mul_nonneg (sq_nonneg h) (sub_nonneg_of_le hlip)
  have t3 : (0 : R) ≤ h * h * (1 - h * h) * vnorm2 g :=
    OCR.mul_nonneg (OCR.mul_nonneg (sq_nonneg h) (sub_nonneg_of_le hh1)) (vnorm2_nonneg g)
  apply le_of_sub_nonneg
  have heq : vnorm2 z - (vnorm2 z - 2 * h * vdot (vsub z (vsmul h g)) gm
      + h * h * (vnorm2 (vsub gm g) - vnorm2 (vsub (vsub z (vsmul h g)) z))
      + h * h * (h * h - 1) * vnorm2 g) =
      2 * h * vdot (vsub z (vsmul h g)) gm
      + h * h * (vnorm2 (vsub (vsub z (vsmul h g)) z) - vnorm2 (vsub gm g))
      + h * h * (1 - h * h) * vnorm2 g := by grind
  rw [heq]
  exact add_nonneg (add_nonneg t1 t2) t3

/-- Theorem 3.3 (Exact Catapult Expansion for `h > 1`):
    When `<z_m, g_m> = 0` and `||g_m - g||^2 = ||z_m - z||^2` (tight 1-Lipschitzness),
    `||z_+||^2 = ||z||^2 + h^2 (h^2 - 1) ||g||^2`. -/
theorem korpelevich_expansion_gt_one (z g gm : V4 R) (h : R)
    (hmono0 : vdot (vsub z (vsmul h g)) gm = 0)
    (hlip0 : vnorm2 (vsub gm g) = vnorm2 (vsub (vsub z (vsmul h g)) z)) :
    vnorm2 (vsub z (vsmul h gm)) = vnorm2 z + h * h * (h * h - 1) * vnorm2 g := by
  rw [korpelevich_exact_identity z g gm h, hmono0, hlip0]
  grind

end KorpelevichIdentity

-- =============================================================================
-- SECTION 4: EXACT PAIRWISE pi/2-ANGLE CATAPULT (THEOREM 2 ALGEBRAIC CORE)
-- =============================================================================
section Pi2Catapult

variable {R : Type} [OCR : OrderedCommRing R]

/-- Checkpoint state in 4D: plane 0 `(x, y)` rotates at `om`, midpoint fires impulse `c` in plane 1. -/
def cpZ (x y : R) : V4 R := ⟨x, y, 0, 0⟩
def cpG (om x y : R) : V4 R := ⟨-om * y, om * x, 0, 0⟩
def cpZm (a om x y : R) : V4 R := vsub (cpZ x y) (vsmul a (cpG om x y))
def cpGm (c : R) : V4 R := ⟨0, 0, c, 0⟩

/-- Theorem 4.1: Exact zero inner product `<z_m, g_m> = 0` against `(0, 0)`. -/
theorem pi2_catapult_mono_origin (a om x y c : R) :
    vdot (cpZm a om x y) (cpGm c) = 0 := by
  unfold cpZm cpZ cpG cpGm vdot vsub vsmul
  grind

/-- Theorem 4.2: Exact monotonicity `<z_k - z_m, g_k - g_m> = a * om^2 * (x^2 + y^2) >= 0`. -/
theorem pi2_catapult_mono_prev (a om x y c : R) (ha : (0 : R) ≤ a) :
    (0 : R) ≤ vdot (vsub (cpZ x y) (cpZm a om x y)) (vsub (cpG om x y) (cpGm c)) := by
  have heq : vdot (vsub (cpZ x y) (cpZm a om x y)) (vsub (cpG om x y) (cpGm c)) =
      a * (om * om) * (x * x + y * y) := by
    unfold cpZm cpZ cpG cpGm vdot vsub vsmul; grind
  rw [heq]
  exact OCR.mul_nonneg (OCR.mul_nonneg ha (sq_nonneg om)) (sum_sq_nonneg x y)

/-- Theorem 4.3: Exact 1-Lipschitzness vs `(z_k, g_k)` iff `c^2 <= (a^2 - 1) * om^2 * (x^2 + y^2)`. -/
theorem pi2_catapult_lip_prev (a om x y c : R)
    (hc : c * c ≤ (a * a - 1) * (om * om) * (x * x + y * y)) :
    vnorm2 (vsub (cpG om x y) (cpGm c)) ≤ vnorm2 (vsub (cpZ x y) (cpZm a om x y)) := by
  apply le_of_sub_nonneg
  have heq : vnorm2 (vsub (cpZ x y) (cpZm a om x y)) - vnorm2 (vsub (cpG om x y) (cpGm c)) =
      (a * a - 1) * (om * om) * (x * x + y * y) - c * c := by
    unfold cpZm cpZ cpG cpGm vnorm2 vdot vsub vsmul; grind
  rw [heq]
  exact sub_nonneg_of_le hc

/-- Theorem 4.4: Exact 1-Lipschitzness vs `(0, 0)` whenever `om^2 <= 1` and `c^2 <= (a^2 - 1)*om^2*r^2`. -/
theorem pi2_catapult_lip_origin (a om x y c : R)
    (hc : c * c ≤ (a * a - 1) * (om * om) * (x * x + y * y)) :
    vnorm2 (cpGm c) ≤ vnorm2 (cpZm a om x y) := by
  apply le_of_sub_nonneg
  have heq : vnorm2 (cpZm a om x y) - vnorm2 (cpGm c) =
      (x * x + y * y) + (om * om) * (x * x + y * y)
      + ((a * a - 1) * (om * om) * (x * x + y * y) - c * c) := by
    unfold cpZm cpZ cpG cpGm vnorm2 vdot vsub vsmul; grind
  rw [heq]
  exact add_nonneg (add_nonneg (sum_sq_nonneg x y)
    (OCR.mul_nonneg (sq_nonneg om) (sum_sq_nonneg x y))) (sub_nonneg_of_le hc)

/-- Theorem 4.5: Post-checkpoint Quadrant-II monotonicity against `(z_m, g_m)`:
    for any point `(xs, ys)` in plane 1 with `xs <= 0` and `c >= 0`,
    `<(xs, ys), (-om1*ys - c, om1*xs)> = -c * xs >= 0`. -/
theorem pi2_catapult_post_mono (om1 xs ys c : R) (hc : (0 : R) ≤ c) (hxs : xs ≤ 0) :
    (0 : R) ≤ xs * (-om1 * ys - c) + ys * (om1 * xs) := by
  have heq : xs * (-om1 * ys - c) + ys * (om1 * xs) = c * (-xs) := by grind
  rw [heq]
  exact OCR.mul_nonneg hc (neg_nonneg_of_nonpos hxs)

end Pi2Catapult

-- =============================================================================
-- SECTION 5: KIRSZBRAUN 1-COCOERCIVITY & BOTH 1-COCOERCIVE CATAPULTS (THEOREM 3)
-- =============================================================================
section KirszbraunCocoercive

variable {R : Type} [OCR : OrderedCommRing R]

/-- Theorem 5.1 (Exact Algebraic Kirszbraun Equivalence):
    `||(x - 2*gx) - (y - 2*gy)||^2 <= ||x - y||^2` holds iff `<gx - gy, x - y> >= ||gx - gy||^2`,
    establishing that pairwise 1-cocoercivity is equivalent to 1-Lipschitzness of `N = I - 2F`. -/
theorem kirszbraun_equivalence (x gx y gy : V4 R) :
    vnorm2 (vsub x y) - vnorm2 (vsub (vsub x (vsmul 2 gx)) (vsub y (vsmul 2 gy))) =
      4 * (vdot (vsub gx gy) (vsub x y) - vnorm2 (vsub gx gy)) := by
  simp only [vnorm2, vdot, vsub, vsmul]
  grind

/-- Theorem 5.2 (Boundary 1-Cocoercive 2D Rotation):
    For `F_{om, s}(x, y) = (om^2 x - om s y, om s x + om^2 y)` with `om^2 + s^2 = 1`,
    `<z, F(z)> = ||F(z)||^2 = om^2 * ||z||^2` identically. -/
theorem coco_boundary_rot_exact (om s x y : R) (hunit : om * om + s * s = 1) :
    let gx := om * om * x - om * s * y
    let gy := om * s * x + om * om * y
    (x * gx + y * gy = om * om * (x * x + y * y)) ∧
    (gx * gx + gy * gy = om * om * (x * x + y * y)) := by
  constructor
  · grind
  · have h : (om * om * x - om * s * y) * (om * om * x - om * s * y)
        + (om * s * x + om * om * y) * (om * s * x + om * om * y)
        = om * om * (om * om + s * s) * (x * x + y * y) := by grind
    rw [h, hunit]
    grind

/-- Theorem 5.3 (Strictly 1-Cocoercive Rotation Slack):
    For `F_{ep, om}(x, y) = (ep*x - om*y, om*x + ep*y)`, the 1-cocoercivity slack is
    `<z, F(z)> - ||F(z)||^2 = (ep - ep^2 - om^2) * (x^2 + y^2)`. -/
theorem coco_strict_rot_slack (ep om x y : R) :
    let gx := ep * x - om * y
    let gy := om * x + ep * y
    (x * gx + y * gy) - (gx * gx + gy * gy) = (ep - ep * ep - om * om) * (x * x + y * y) := by
  grind

/-- Theorem 5.4 (Full-`H^2` 1-Cocoercive Midpoint Catapult — Exact Both-Pair Slacks):
    At `z_k = (x, y, 0, 0)`, `g_k = ep*z_k + om*J(z_k)`, `z_m = z_k - a*g_k`, and
    `g_m = nu*z_k - ((a-1)/2)*om*J(z_k) + c*e_2` (scaled by 2 to avoid fractions in `OrderedCommRing`):
    multiplying by 4 gives exact closed-form slacks against BOTH `(0, 0)` AND `(z_k, g_k)`! -/
theorem coco_full_h2_constraints (a ep om nu x y c : R) :
    let r2 := x * x + y * y
    let zk : V4 R := ⟨x, y, 0, 0⟩
    let gk : V4 R := ⟨ep * x - om * y, ep * y + om * x, 0, 0⟩
    let zm := vsub zk (vsmul a gk)
    -- Use `2*gm` in ring form: `2*gm = (2*nu*x + (a-1)*om*y, 2*nu*y - (a-1)*om*x, 2*c, 0)`
    let gm2 : V4 R := ⟨2 * nu * x + (a - 1) * om * y, 2 * nu * y - (a - 1) * om * x, 2 * c, 0⟩
    -- 4 * (<zm, gm> - ||gm||^2) = 2 * <zm, gm2> - ||gm2||^2
    (2 * vdot zm gm2 - vnorm2 gm2 =
      (4 * (nu * (1 - a * ep) - nu * nu) + (a * a - 1) * (om * om)) * r2 - 4 * (c * c)) ∧
    -- 4 * (<zk - zm, gk - gm> - ||gk - gm||^2) = 2 * <zk - zm, 2*gk - gm2> - ||2*gk - gm2||^2
    (2 * vdot (vsub zk zm) (vsub (vsmul 2 gk) gm2) - vnorm2 (vsub (vsmul 2 gk) gm2) =
      (4 * (a * ep * (ep - nu) - (ep - nu) * (ep - nu)) + (a * a - 1) * (om * om)) * r2
        - 4 * (c * c)) := by
  constructor
  · simp only [vdot, vnorm2, vsub, vsmul]; grind
  · simp only [vdot, vnorm2, vsub, vsmul]; grind

/-- Theorem 5.5 (Corollary at `nu = 0`): For `nu = 0`, `a >= 1`, and `4*c^2 <= (a^2 - 1)*om^2*r^2`,
    BOTH the `(0, 0)` and `(z_k, g_k)` 1-cocoercivity constraints hold with nonnegative slack
    (with an extra `+4*(a - 1)*ep^2*r^2 >= 0` bonus against `(z_k, g_k)`). -/
theorem coco_full_h2_nu_zero_valid {a ep om x y c : R}
    (ha : (1 : R) ≤ a)
    (hc : 4 * (c * c) ≤ (a * a - 1) * (om * om) * (x * x + y * y)) :
    let zk : V4 R := ⟨x, y, 0, 0⟩
    let gk : V4 R := ⟨ep * x - om * y, ep * y + om * x, 0, 0⟩
    let zm := vsub zk (vsmul a gk)
    let gm2 : V4 R := ⟨(a - 1) * om * y, -((a - 1) * om * x), 2 * c, 0⟩
    (0 : R) ≤ 2 * vdot zm gm2 - vnorm2 gm2 ∧
    (0 : R) ≤ 2 * vdot (vsub zk zm) (vsub (vsmul 2 gk) gm2) - vnorm2 (vsub (vsmul 2 gk) gm2) := by
  have hmain := coco_full_h2_constraints a ep om 0 x y c
  have h0 : 2 * vdot (vsub ⟨x, y, 0, 0⟩ (vsmul a ⟨ep * x - om * y, ep * y + om * x, 0, 0⟩))
      ⟨(a - 1) * om * y, -((a - 1) * om * x), 2 * c, 0⟩
      - vnorm2 ⟨(a - 1) * om * y, -((a - 1) * om * x), 2 * c, 0⟩
      = (a * a - 1) * (om * om) * (x * x + y * y) - 4 * (c * c) := by
    simp only [vdot, vnorm2, vsub, vsmul]; grind
  have hk : 2 * vdot (vsub ⟨x, y, 0, 0⟩ (vsub ⟨x, y, 0, 0⟩ (vsmul a ⟨ep * x - om * y, ep * y + om * x, 0, 0⟩)))
      (vsub (vsmul 2 ⟨ep * x - om * y, ep * y + om * x, 0, 0⟩)
            ⟨(a - 1) * om * y, -((a - 1) * om * x), 2 * c, 0⟩)
      - vnorm2 (vsub (vsmul 2 ⟨ep * x - om * y, ep * y + om * x, 0, 0⟩)
            ⟨(a - 1) * om * y, -((a - 1) * om * x), 2 * c, 0⟩)
      = 4 * (a - 1) * (ep * ep) * (x * x + y * y)
        + ((a * a - 1) * (om * om) * (x * x + y * y) - 4 * (c * c)) := by
    simp only [vdot, vnorm2, vsub, vsmul]; grind
  constructor
  · rw [h0]; exact sub_nonneg_of_le hc
  · rw [hk]
    have hbon : (0 : R) ≤ 4 * (a - 1) * (ep * ep) * (x * x + y * y) :=
      OCR.mul_nonneg (OCR.mul_nonneg (OCR.mul_nonneg (four_nonneg (R := R)) (sub_nonneg_of_le ha))
        (sq_nonneg ep)) (sum_sq_nonneg x y)
    exact add_nonneg hbon (sub_nonneg_of_le hc)

/-- Theorem 5.6 (Zero-Deficit `mu = 1/b` Catapult Post-Checkpoint Inner Product):
    On a boundary 1-cocoercive rotation (`<z_k, g_k> = ||g_k||^2 = om^2 * r^2`),
    taking `g_m = mu * g_k + (lam * om) * z_k + c * e_2` gives
    `<z_{k+1}^{(prev)}, g_k> = (1 - b*mu - b*lam*om) * om^2 * r^2`,
    which is `<= 0` whenever `b*mu + b*lam*om >= 1` (eliminating plane-`j-1` deficit completely!). -/
theorem coco_zero_deficit_post_inner (b om s mu lam x y c : R)
    (hunit : om * om + s * s = 1) (hmu : (1 : R) ≤ b * mu + b * lam * om) :
    let zk : V4 R := ⟨x, y, 0, 0⟩
    let gk : V4 R := ⟨om * om * x - om * s * y, om * s * x + om * om * y, 0, 0⟩
    let gm : V4 R := vadd (vadd (vsmul mu gk) (vsmul (lam * om) zk)) ⟨0, 0, c, 0⟩
    let znext := vsub zk (vsmul b gm)
    vdot znext gk ≤ 0 := by
  dsimp only
  have heq : vdot (vsub ⟨x, y, 0, 0⟩ (vsmul b (vadd (vadd (vsmul mu ⟨om * om * x - om * s * y, om * s * x + om * om * y, 0, 0⟩)
      (vsmul (lam * om) ⟨x, y, 0, 0⟩)) ⟨0, 0, c, 0⟩)))
      ⟨om * om * x - om * s * y, om * s * x + om * om * y, 0, 0⟩ =
      ((1 - b * lam * om) - b * mu * (om * om + s * s)) * (om * om) * (x * x + y * y) := by
    simp only [vdot, vadd, vsub, vsmul]; grind
  rw [heq, hunit]
  have hneg : (0 : R) ≤ (b * mu + b * lam * om - 1) * (om * om) * (x * x + y * y) :=
    OCR.mul_nonneg (OCR.mul_nonneg (sub_nonneg_of_le hmu) (sq_nonneg om)) (sum_sq_nonneg x y)
  apply le_of_sub_nonneg
  have hflip : 0 - ((1 - b * lam * om) - b * mu * 1) * (om * om) * (x * x + y * y) =
      (b * mu + b * lam * om - 1) * (om * om) * (x * x + y * y) := by grind
  rw [hflip]
  exact hneg

end KirszbraunCocoercive

-- =============================================================================
-- SECTION 6: EXPLICIT C^{1,1} GLOBAL CONVEX-CONCAVE SADDLE & HUBER HINGES (THM 4)
-- =============================================================================
section ExplicitGlobalSaddle

variable {R : Type} [OCR : OrderedCommRing R]

/-- Theorem 6.1 (Global Monotonicity of 2D Saddle Jacobian `[[0, om], [-om, a]]`):
    For any `a >= 0`, `<u, M u> = a * u2^2 >= 0` identically on `R^2`. -/
theorem saddle_2d_monotone (om a u1 u2 : R) (ha : (0 : R) ≤ a) :
    (0 : R) ≤ u1 * (om * u2) + u2 * (-om * u1 + a * u2) := by
  have heq : u1 * (om * u2) + u2 * (-om * u1 + a * u2) = a * (u2 * u2) := by grind
  rw [heq]
  exact OCR.mul_nonneg ha (sq_nonneg u2)

/-- Theorem 6.2 (EXACT Sharp 1-Lipschitzness of 2D Hinge Saddle Jacobian at `a <= 1 - om^2`):
    Multiplying `||u||^2 - ||M u||^2` by `1 - om^2` yields the exact sum-of-squares identity
      `(1 - om^2) * (||u||^2 - ||M u||^2) = ((1 - om^2) u1 + a om u2)^2 + ((1 - om^2)^2 - a^2) u2^2`,
    which is `>= 0` for all `u in R^2` whenever `a^2 <= (1 - om^2)^2`! -/
theorem saddle_2d_sharp_1lip_sos (om a u1 u2 : R) :
    (1 - om * om) * ((u1 * u1 + u2 * u2)
      - ((om * u2) * (om * u2) + (-om * u1 + a * u2) * (-om * u1 + a * u2))) =
    ((1 - om * om) * u1 + a * om * u2) * ((1 - om * om) * u1 + a * om * u2)
    + ((1 - om * om) * (1 - om * om) - a * a) * (u2 * u2) := by
  grind

theorem saddle_2d_sharp_1lip_nonneg {om a : R} (u1 u2 : R)
    (ha : a * a ≤ (1 - om * om) * (1 - om * om)) :
    (0 : R) ≤ (1 - om * om) * ((u1 * u1 + u2 * u2)
      - ((om * u2) * (om * u2) + (-om * u1 + a * u2) * (-om * u1 + a * u2))) := by
  rw [saddle_2d_sharp_1lip_sos]
  exact add_nonneg (sq_nonneg ((1 - om * om) * u1 + a * om * u2))
    (OCR.mul_nonneg (sub_nonneg_of_le ha) (sq_nonneg u2))

/-- Theorem 6.3 (General Block-Saddle 1-Lipschitz Norm Inequality in `R^{2M+2}`):
    For any nonnegative norms `nu, nv >= 0` and `LH, om >= 0` with `LH + om <= 1`,
    `(LH*nu + om*nv)^2 + (om*nu + LH*nv)^2 <= (LH + om)^2 * (nu^2 + nv^2) <= nu^2 + nv^2`. -/
theorem saddle_block_1lip {LH om nu nv : R}
    (hLH : (0 : R) ≤ LH) (hom : (0 : R) ≤ om)
    (hsum : LH + om ≤ 1) :
    (LH * nu + om * nv) * (LH * nu + om * nv) + (om * nu + LH * nv) * (om * nu + LH * nv) ≤
      nu * nu + nv * nv := by
  have h1 : (LH * nu + om * nv) * (LH * nu + om * nv) + (om * nu + LH * nv) * (om * nu + LH * nv) ≤
      (LH + om) * (LH + om) * (nu * nu + nv * nv) := by
    apply le_of_sub_nonneg
    have heq : (LH + om) * (LH + om) * (nu * nu + nv * nv)
        - ((LH * nu + om * nv) * (LH * nu + om * nv) + (om * nu + LH * nv) * (om * nu + LH * nv))
        = 2 * LH * om * ((nu - nv) * (nu - nv)) := by grind
    rw [heq]
    exact OCR.mul_nonneg (OCR.mul_nonneg (OCR.mul_nonneg (two_nonneg (R := R)) hLH) hom)
      (sq_nonneg (nu - nv))
  have hsq : (LH + om) * (LH + om) ≤ 1 := by
    have hp := add_nonneg hLH hom
    have hm := mul_le_mul_nonneg hp hp hsum hsum
    have e : (1 : R) * 1 = 1 := by grind
    rw [e] at hm; exact hm
  have h2 : (LH + om) * (LH + om) * (nu * nu + nv * nv) ≤ nu * nu + nv * nv := by
    have hm := mul_le_mul_of_nonneg_right hsq (sum_sq_nonneg nu nv)
    have e : (1 : R) * (nu * nu + nv * nv) = nu * nu + nv * nv := by grind
    rw [e] at hm; exact hm
  exact OCR.le_trans h1 h2

/-- Clamped ReLU (derivative of the 1-smooth convex Huber hinge `psi_delta`). -/
def huberClip [DecidableRel (· ≤ · : R → R → Prop)] (delta u : R) : R :=
  if u ≤ 0 then 0 else if delta ≤ u then delta else u

/-- Theorem 6.4 (Monotonicity and 1-Lipschitzness of Clamped ReLU `huberClip`):
    For all `delta >= 0` and all `u, v in R`:
      `0 <= (phi(u) - phi(v)) * (u - v)`  AND  `(phi(u) - phi(v))^2 <= (u - v)^2`. -/
theorem huber_clip_ordered [DecidableRel (· ≤ · : R → R → Prop)]
    {delta u v : R} (hd : (0 : R) ≤ delta) (huv : u ≤ v) :
    huberClip delta u ≤ huberClip delta v ∧
    huberClip delta v - huberClip delta u ≤ v - u := by
  unfold huberClip
  by_cases hu0 : u ≤ 0
  · by_cases hv0 : v ≤ 0
    · simp only [hu0, hv0, ↓reduceIte]
      constructor
      · exact OCR.le_refl 0
      · have e : (0 : R) - 0 = 0 := by grind
        rw [e]; exact sub_nonneg_of_le huv
    · by_cases hdv : delta ≤ v
      · simp only [hu0, hv0, hdv, ↓reduceIte]
        constructor
        · exact hd
        · apply le_of_sub_nonneg
          have e : (v - u) - (delta - 0) = (v - delta) + (-u) := by grind
          rw [e]; exact add_nonneg (sub_nonneg_of_le hdv) (neg_nonneg_of_nonpos hu0)
      · simp only [hu0, hv0, hdv, ↓reduceIte]
        have hv_nonneg : (0 : R) ≤ v := by
          rcases OCR.le_total 0 v with h1 | h2
          · exact h1
          · exact absurd h2 hv0
        constructor
        · exact hv_nonneg
        · apply le_of_sub_nonneg
          have e : (v - u) - (v - 0) = -u := by grind
          rw [e]; exact neg_nonneg_of_nonpos hu0
  · have hv0 : ¬ v ≤ 0 := fun hv => hu0 (OCR.le_trans huv hv)
    by_cases hdu : delta ≤ u
    · have hdv : delta ≤ v := OCR.le_trans hdu huv
      simp only [hu0, hv0, hdu, hdv, ↓reduceIte]
      constructor
      · exact OCR.le_refl delta
      · have e : delta - delta = 0 := by grind
        rw [e]; exact sub_nonneg_of_le huv
    · by_cases hdv : delta ≤ v
      · simp only [hu0, hv0, hdu, hdv, ↓reduceIte]
        have hu_le_d : u ≤ delta := by
          rcases OCR.le_total delta u with h1 | h2
          · exact absurd h1 hdu
          · exact h2
        constructor
        · exact hu_le_d
        · apply le_of_sub_nonneg
          have e : (v - u) - (delta - u) = v - delta := by grind
          rw [e]; exact sub_nonneg_of_le hdv
      · simp only [hu0, hv0, hdu, hdv, ↓reduceIte]
        exact ⟨huv, OCR.le_refl (v - u)⟩

theorem huber_clip_cocoercive [DecidableRel (· ≤ · : R → R → Prop)]
    {delta : R} (hd : (0 : R) ≤ delta) (u v : R) :
    (huberClip delta u - huberClip delta v) * (huberClip delta u - huberClip delta v) ≤
      (huberClip delta u - huberClip delta v) * (u - v) := by
  rcases OCR.le_total u v with huv | hvu
  · have ⟨h1, h2⟩ := huber_clip_ordered hd huv
    have hd_nonneg : (0 : R) ≤ huberClip delta v - huberClip delta u := sub_nonneg_of_le h1
    have hmul := mul_le_mul_of_nonneg_left h2 hd_nonneg
    have e1 : (huberClip delta v - huberClip delta u) * (huberClip delta v - huberClip delta u) =
        (huberClip delta u - huberClip delta v) * (huberClip delta u - huberClip delta v) := by grind
    have e2 : (huberClip delta v - huberClip delta u) * (v - u) =
        (huberClip delta u - huberClip delta v) * (u - v) := by grind
    rw [e1, e2] at hmul; exact hmul
  · have ⟨h1, h2⟩ := huber_clip_ordered hd hvu
    have hd_nonneg : (0 : R) ≤ huberClip delta u - huberClip delta v := sub_nonneg_of_le h1
    exact mul_le_mul_of_nonneg_left h2 hd_nonneg

end ExplicitGlobalSaddle

-- =============================================================================
-- SECTION 7: 1D SMOOTH CONVEX ASYMMETRIC QUADRATIC BLOWUP (THEOREM 4b)
-- =============================================================================
section Asymmetric1D

variable {R : Type} [OCR : OrderedCommRing R]

/-- Gradient of 1D `1`-smooth convex asymmetric quadratic `f_mu(x) = (mu/2) x_+^2 + (1/2) x_-^2`. -/
def asymGrad [DecidableRel (· ≤ · : R → R → Prop)] (mu x : R) : R :=
  if (0 : R) ≤ x then mu * x else x

/-- Theorem 7.1: Global 1-cocoercivity of `asymGrad mu` on `R` for all `0 <= mu <= 1`. -/
theorem asym_1d_ordered [DecidableRel (· ≤ · : R → R → Prop)]
    {mu u v : R} (hmu0 : (0 : R) ≤ mu) (hmu1 : mu ≤ 1) (huv : u ≤ v) :
    asymGrad mu u ≤ asymGrad mu v ∧ asymGrad mu v - asymGrad mu u ≤ v - u := by
  unfold asymGrad
  by_cases hu : (0 : R) ≤ u
  · have hv : (0 : R) ≤ v := OCR.le_trans hu huv
    simp only [hu, hv, ↓reduceIte]
    constructor
    · exact mul_le_mul_of_nonneg_left huv hmu0
    · apply le_of_sub_nonneg
      have e : (v - u) - (mu * v - mu * u) = (1 - mu) * (v - u) := by grind
      rw [e]; exact OCR.mul_nonneg (sub_nonneg_of_le hmu1) (sub_nonneg_of_le huv)
  · by_cases hv : (0 : R) ≤ v
    · simp only [hu, hv, ↓reduceIte]
      have hu_le : u ≤ 0 := by
        rcases OCR.le_total 0 u with h1 | h2
        · exact absurd h1 hu
        · exact h2
      have hmuv : (0 : R) ≤ mu * v := OCR.mul_nonneg hmu0 hv
      constructor
      · exact OCR.le_trans hu_le hmuv
      · apply le_of_sub_nonneg
        have e : (v - u) - (mu * v - u) = (1 - mu) * v := by grind
        rw [e]; exact OCR.mul_nonneg (sub_nonneg_of_le hmu1) hv
    · simp only [hu, hv, ↓reduceIte]
      exact ⟨huv, OCR.le_refl (v - u)⟩

theorem asym_1d_cocoercive [DecidableRel (· ≤ · : R → R → Prop)]
    {mu : R} (hmu0 : (0 : R) ≤ mu) (hmu1 : mu ≤ 1) (u v : R) :
    (asymGrad mu u - asymGrad mu v) * (asymGrad mu u - asymGrad mu v) ≤
      (asymGrad mu u - asymGrad mu v) * (u - v) := by
  rcases OCR.le_total u v with huv | hvu
  · have ⟨h1, h2⟩ := asym_1d_ordered hmu0 hmu1 huv
    have hd := sub_nonneg_of_le h1
    have hm := mul_le_mul_of_nonneg_left h2 hd
    have e1 : (asymGrad mu v - asymGrad mu u) * (asymGrad mu v - asymGrad mu u) =
        (asymGrad mu u - asymGrad mu v) * (asymGrad mu u - asymGrad mu v) := by grind
    have e2 : (asymGrad mu v - asymGrad mu u) * (v - u) =
        (asymGrad mu u - asymGrad mu v) * (u - v) := by grind
    rw [e1, e2] at hm; exact hm
  · have ⟨h1, h2⟩ := asym_1d_ordered hmu0 hmu1 hvu
    exact mul_le_mul_of_nonneg_left h2 (sub_nonneg_of_le h1)

/-- Theorem 7.2 (Exact 1D Sign-Flip Amplification Law):
    When `x >= 0` and the midpoint `x_m = x - a * (mu * x)` is strictly negative (`¬ 0 <= x_m`),
    the EG update gives `x_+ = (1 - b + a * b * mu) * x`, proving exponential blowup
    when `a * b * mu >> 1` (e.g. Hurwitz-Reflected EAG with `a_max ~ T^2`)! -/
theorem asym_1d_sign_flip_step [DecidableRel (· ≤ · : R → R → Prop)]
    {mu a b x : R} (hx : (0 : R) ≤ x) (hflip : ¬ ((0 : R) ≤ x - a * (mu * x))) :
    let xm := x - a * asymGrad mu x
    x - b * asymGrad mu xm = (1 - b + a * b * mu) * x := by
  dsimp only
  unfold asymGrad
  rw [ite_eq_left_iff.mpr (fun h => absurd hx h)]
  rw [ite_eq_right_iff.mpr (fun h => absurd h hflip)]
  grind

end Asymmetric1D

-- =============================================================================
-- SECTION 8: NATIVE 1-COCOERCIVE SPECTRAL THEORY & ZERO-DEFICIT CROSS-BLOCK CORE
-- =============================================================================
section NativeCocoSpectral

variable {R : Type} [OCR : OrderedCommRing R]

/-- Squared modulus `|1 - h F_om + h^2 F_om^2|^2` on boundary 1-cocoercive rotation
    `F_om(z) = om^2 z + om*s*J z` (`om^2 + s^2 = 1`, `u = om^2`). -/
def cocoModSq (h u : R) : R :=
  1 - (2 * h + h * h) * u + h * h * ((h - 1) * (h - 1) + 3) * (u * u)

/-- Theorem 8.1 (Exact 1-Cocoercive Boundary Rotation Modulus Expansion):
    For `lambda = om^2 + i*om*s` with `om^2 + s^2 = 1`,
    `|1 - h*lambda + h^2*lambda^2|^2 = 1 - (2h + h^2) om^2 + h^2 ((h - 1)^2 + 3) om^4`. -/
theorem coco_rot_modulus_sq (h om s : R) (hunit : om * om + s * s = 1) :
    let re := 1 - h * (om * om) + h * h * (om * om * (om * om) - om * om * (s * s))
    let im := -h * om * s + 2 * h * h * (om * om * om) * s
    re * re + im * im = cocoModSq h (om * om) := by
  dsimp only
  unfold cocoModSq
  have hs2 : s * s = 1 - om * om := by
    have := congrArg (fun x => x - om * om) hunit
    grind
  have hexp :
      (1 - h * (om * om) + h * h * (om * om * (om * om) - om * om * (s * s))) *
      (1 - h * (om * om) + h * h * (om * om * (om * om) - om * om * (s * s))) +
      (-h * om * s + 2 * h * h * (om * om * om) * s) *
      (-h * om * s + 2 * h * h * (om * om * om) * s) =
      (1 - h * (om * om) + h * h * (om * om * (om * om) - om * om * (s * s))) *
      (1 - h * (om * om) + h * h * (om * om * (om * om) - om * om * (s * s))) +
      (s * s) * (-h * om + 2 * h * h * (om * om * om)) * (-h * om + 2 * h * h * (om * om * om)) := by
    grind
  rw [hexp, hs2]
  grind

/-- Theorem 8.2 (Pointwise Linear Lower Bound on Boundary 1-Cocoercive Rotations):
    For ALL `h in R` and ALL `u = om^2 >= 0`, `cocoModSq h u >= 1 - (2*h + h^2) * u`. -/
theorem coco_rot_ge_linear (h u : R) :
    1 - (2 * h + h * h) * u ≤ cocoModSq h u := by
  unfold cocoModSq
  apply le_of_sub_nonneg
  have heq : (1 - (2 * h + h * h) * u + h * h * ((h - 1) * (h - 1) + 3) * (u * u))
      - (1 - (2 * h + h * h) * u) =
      h * h * ((h - 1) * (h - 1) + 3) * (u * u) := by grind
  rw [heq]
  have h3 : (0 : R) ≤ (3 : R) := by
    have h := add_nonneg (two_nonneg (R := R)) OCR.zero_le_one
    have e : (2 : R) + 1 = 3 := by grind
    rw [e] at h; exact h
  have hq : (0 : R) ≤ (h - 1) * (h - 1) + 3 := add_nonneg (sq_nonneg (h - 1)) h3
  exact OCR.mul_nonneg (OCR.mul_nonneg (sq_nonneg h) hq) (sq_nonneg u)

/-- Product of `cocoModSq h u` across a schedule `hs : List R`. -/
def cocoModProd (u : R) : List R → R
  | [] => 1
  | h :: rest => cocoModSq h u * cocoModProd u rest

/-- Native 1-cocoercive spectral energy `S_coco = sum_t (2*h_t + h_t^2)`. -/
def cocoEnergySum : List R → R
  | [] => 0
  | h :: rest => (2 * h + h * h) + cocoEnergySum rest

theorem cocoEnergySum_nonneg : ∀ (hs : List R), (∀ h ∈ hs, (0 : R) ≤ h) → (0 : R) ≤ cocoEnergySum hs
  | [], _ => OCR.le_refl 0
  | h :: rest, hall => by
    unfold cocoEnergySum
    have hh : (0 : R) ≤ h := hall h (by simp)
    have ht : (0 : R) ≤ 2 * h + h * h :=
      add_nonneg (OCR.mul_nonneg (two_nonneg (R := R)) hh) (sq_nonneg h)
    have hrest : (0 : R) ≤ cocoEnergySum rest :=
      cocoEnergySum_nonneg rest (fun x hx => hall x (by simp [hx]))
    exact add_nonneg ht hrest

/-- Theorem 8.3 (Universal Native 1-Cocoercive Linear Floor — Weierstrass Product):
    For any nonnegative schedule `hs` and any `u >= 0` with `u * S_coco <= 1`,
    `cocoModProd u hs >= 1 - u * S_coco`. Evaluating at `u = 1 / (2 * max(1/2, S_coco))`
    gives `V_coco(h) >= 1 / (4 * max(1/2, S_coco))`, matching `h_t = T^{-1/4}` tightly! -/
theorem coco_weierstrass_floor (u : R) (hu : (0 : R) ≤ u) :
    ∀ (hs : List R),
      (∀ h ∈ hs, (0 : R) ≤ h) →
      u * cocoEnergySum hs ≤ 1 →
      1 - u * cocoEnergySum hs ≤ cocoModProd u hs
  | [], _, _ => by
    unfold cocoEnergySum cocoModProd
    have e : (1 : R) - u * 0 = 1 := by grind
    rw [e]; exact OCR.le_refl 1
  | h :: rest, hall, hle => by
    unfold cocoEnergySum cocoModProd
    have hh : (0 : R) ≤ h := hall h (by simp)
    have hg : (0 : R) ≤ 2 * h + h * h :=
      add_nonneg (OCR.mul_nonneg (two_nonneg (R := R)) hh) (sq_nonneg h)
    have hrest_nn : (0 : R) ≤ cocoEnergySum rest :=
      cocoEnergySum_nonneg rest (fun x hx => hall x (by simp [hx]))
    have hle_split : u * (2 * h + h * h) + u * cocoEnergySum rest ≤ 1 := by
      have e : u * (2 * h + h * h) + u * cocoEnergySum rest = u * ((2 * h + h * h) + cocoEnergySum rest) := by grind
      rw [e]; exact hle
    have hu_g : u * (2 * h + h * h) ≤ 1 :=
      OCR.le_trans (le_add_of_nonneg_right (OCR.mul_nonneg hu hrest_nn)) hle_split
    have hu_r : u * cocoEnergySum rest ≤ 1 :=
      OCR.le_trans (le_add_of_nonneg_left (OCR.mul_nonneg hu hg)) hle_split
    have h1 : 1 - u * (2 * h + h * h) ≤ cocoModSq h u := by
      have e : 1 - u * (2 * h + h * h) = 1 - (2 * h + h * h) * u := by grind
      rw [e]; exact coco_rot_ge_linear h u
    have h2 : 1 - u * cocoEnergySum rest ≤ cocoModProd u rest :=
      coco_weierstrass_floor u hu rest (fun x hx => hall x (by simp [hx])) hu_r
    have hm := mul_le_mul_nonneg (sub_nonneg_of_le hu_g) (sub_nonneg_of_le hu_r) h1 h2
    have hcross : 1 - u * ((2 * h + h * h) + cocoEnergySum rest) ≤
        (1 - u * (2 * h + h * h)) * (1 - u * cocoEnergySum rest) := by
      apply le_of_sub_nonneg
      have e : (1 - u * (2 * h + h * h)) * (1 - u * cocoEnergySum rest) -
          (1 - u * ((2 * h + h * h) + cocoEnergySum rest)) =
          (u * (2 * h + h * h)) * (u * cocoEnergySum rest) := by grind
      rw [e]
      exact OCR.mul_nonneg (OCR.mul_nonneg hu hg) (OCR.mul_nonneg hu hrest_nn)
    exact OCR.le_trans hcross hm

/-- Theorem 8.4 (Exact Point-1 Lower Bound for `h >= 4` on 1-Cocoercive Rotations):
    For all `h >= 4` and `u >= 0`, `16 * cocoModSq h u >= 3 * h^4 * u^2`
    via the exact SOS identity `(4 - 3*h^2*u)^2 + 8*h*(h - 4)*u + 4*h^2*(h - 4)^2*u^2 >= 0`. -/
theorem coco_rot_ge_three_sixteenths {h u : R} (hh : (4 : R) ≤ h) (hu : (0 : R) ≤ u) :
    3 * (h * h * u) * (h * h * u) ≤ 16 * cocoModSq h u := by
  unfold cocoModSq
  apply le_of_sub_nonneg
  have heq : 16 * (1 - (2 * h + h * h) * u + h * h * ((h - 1) * (h - 1) + 3) * (u * u))
      - 3 * (h * h * u) * (h * h * u) =
      (4 - 3 * h * h * u) * (4 - 3 * h * h * u)
      + 8 * h * (h - 4) * u
      + 4 * (h * h) * ((h - 4) * (h - 4)) * (u * u) := by grind
  rw [heq]
  have h8 : (0 : R) ≤ (8 : R) := by
    have h := add_nonneg (four_nonneg (R := R)) (four_nonneg (R := R))
    have e : (4 : R) + 4 = 8 := by grind
    rw [e] at h; exact h
  have hh0 : (0 : R) ≤ h := OCR.le_trans (four_nonneg (R := R)) hh
  have t1 : (0 : R) ≤ (4 - 3 * h * h * u) * (4 - 3 * h * h * u) := sq_nonneg _
  have t2 : (0 : R) ≤ 8 * h * (h - 4) * u :=
    OCR.mul_nonneg (OCR.mul_nonneg (OCR.mul_nonneg h8 hh0) (sub_nonneg_of_le hh)) hu
  have t3 : (0 : R) ≤ 4 * (h * h) * ((h - 4) * (h - 4)) * (u * u) :=
    OCR.mul_nonneg (OCR.mul_nonneg (OCR.mul_nonneg (four_nonneg (R := R)) (sq_nonneg h)) (sq_nonneg (h - 4))) (sq_nonneg u)
  exact add_nonneg (add_nonneg t1 t2) t3

/-- Theorem 8.5 (Exact Point-2 Lower Bound for `h >= 32` and `h^2 * u >= 6`):
    For all `h >= 32`, `u >= 0`, and `6 <= h^2 * u`, `28 <= cocoModSq h u`
    (equivalently `16 * 28 = 448 <= 16 * cocoModSq h u`). -/
theorem coco_rot_ge_28_at_6 {h u : R} (hh : (32 : R) ≤ h) (hu : (0 : R) ≤ u)
    (hx : (6 : R) ≤ h * h * u) :
    16 * (28 : R) ≤ 16 * cocoModSq h u := by
  unfold cocoModSq
  have h0_32 : (0 : R) ≤ (32 : R) := by
    have h8 := add_nonneg (four_nonneg (R := R)) (four_nonneg (R := R))
    have h16 := add_nonneg h8 h8
    have h32 := add_nonneg h16 h16
    have e : (4 : R) + 4 + (4 + 4) + (4 + 4 + (4 + 4)) = 32 := by grind
    rw [e] at h32; exact h32
  have hh0 : (0 : R) ≤ h := OCR.le_trans h0_32 hh
  have h_sub : (0 : R) ≤ h - 32 := sub_nonneg_of_le hh
  -- Step 1: 16 * cocoModSq h u >= 16 - 17 * (h^2 * u) + 15 * (h^2 * u)^2
  have hpoly : 16 - 17 * (h * h * u) + 15 * (h * h * u) * (h * h * u) ≤
      16 * (1 - (2 * h + h * h) * u + h * h * ((h - 1) * (h - 1) + 3) * (u * u)) := by
    apply le_of_sub_nonneg
    have heq : 16 * (1 - (2 * h + h * h) * u + h * h * ((h - 1) * (h - 1) + 3) * (u * u))
        - (16 - 17 * (h * h * u) + 15 * (h * h * u) * (h * h * u)) =
        h * (h - 32) * u + (h * h) * (h * (h - 32) + 64) * (u * u) := by grind
    rw [heq]
    have h64 : (0 : R) ≤ (64 : R) := by
      have h := add_nonneg h0_32 h0_32
      have e : (32 : R) + 32 = 64 := by grind
      rw [e] at h; exact h
    have t1 : (0 : R) ≤ h * (h - 32) * u := OCR.mul_nonneg (OCR.mul_nonneg hh0 h_sub) hu
    have t2 : (0 : R) ≤ (h * h) * (h * (h - 32) + 64) * (u * u) :=
      OCR.mul_nonneg (OCR.mul_nonneg (sq_nonneg h) (add_nonneg (OCR.mul_nonneg hh0 h_sub) h64)) (sq_nonneg u)
    exact add_nonneg t1 t2
  -- Step 2: for x = h^2 * u >= 6, 16 - 17*x + 15*x^2 - 448 = (x - 6)*(15*x + 73) + 6 >= 0
  have hnum : 16 * (28 : R) ≤ 16 - 17 * (h * h * u) + 15 * (h * h * u) * (h * h * u) := by
    apply le_of_sub_nonneg
    have heq : (16 - 17 * (h * h * u) + 15 * (h * h * u) * (h * h * u)) - 16 * (28 : R) =
        (h * h * u - 6) * (15 * (h * h * u) + 73) + 6 := by grind
    rw [heq]
    have h6_nn : (0 : R) ≤ (6 : R) := by
      have h := add_nonneg (four_nonneg (R := R)) (two_nonneg (R := R))
      have e : (4 : R) + 2 = 6 := by grind
      rw [e] at h; exact h
    have h15_nn : (0 : R) ≤ (15 : R) := by
      have h := add_nonneg h6_nn (add_nonneg h6_nn (add_nonneg (two_nonneg (R := R)) OCR.zero_le_one))
      have e : (6 : R) + (6 + (2 + 1)) = 15 := by grind
      rw [e] at h; exact h
    have h73_nn : (0 : R) ≤ (73 : R) := by
      have h := add_nonneg (add_nonneg h0_32 h0_32) (add_nonneg (add_nonneg (four_nonneg (R := R)) (four_nonneg (R := R))) OCR.zero_le_one)
      have e : (32 : R) + 32 + (4 + 4 + 1) = 73 := by grind
      rw [e] at h; exact h
    have hx_nn : (0 : R) ≤ h * h * u := OCR.le_trans h6_nn hx
    exact add_nonneg (OCR.mul_nonneg (sub_nonneg_of_le hx) (add_nonneg (OCR.mul_nonneg h15_nn hx_nn) h73_nn)) h6_nn
  exact OCR.le_trans hnum hpoly

/-- Theorem 8.6 (Universal 1/4 Quartic Bound — Exact Tight Root at `h = 2`):
    `4 * h^2 * ((h - 1)^2 + 3) - (2*h + h^2)^2 = 3 * h^2 * (h - 2)^2 >= 0` for all `h in R`. -/
theorem coco_rot_ge_quarter_sq (h : R) :
    (2 * h + h * h) * (2 * h + h * h) ≤ 4 * (h * h * ((h - 1) * (h - 1) + 3)) := by
  apply le_of_sub_nonneg
  have heq : 4 * (h * h * ((h - 1) * (h - 1) + 3)) - (2 * h + h * h) * (2 * h + h * h) =
      3 * (h * h) * ((h - 2) * (h - 2)) := by grind
  rw [heq]
  have h3 : (0 : R) ≤ (3 : R) := by
    have h := add_nonneg (two_nonneg (R := R)) OCR.zero_le_one
    have e : (2 : R) + 1 = 3 := by grind
    rw [e] at h; exact h
  exact OCR.mul_nonneg (OCR.mul_nonneg h3 (sq_nonneg h)) (sq_nonneg (h - 2))

/-- Theorem 8.7 (Exact 4/9 Quartic Bound for `h >= 7` Powering `|M_coco|^2 >= exp(-2(2h+h^2)om^2)`):
    For all `h >= 7`, `9 * h^2 * ((h - 1)^2 + 3) >= 4 * (2*h + h^2)^2`. -/
theorem coco_rot_ge_four_ninths_of_ge_seven {h : R} (hh : (7 : R) ≤ h) :
    4 * (2 * h + h * h) * (2 * h + h * h) ≤ 9 * (h * h * ((h - 1) * (h - 1) + 3)) := by
  apply le_of_sub_nonneg
  have heq : 9 * (h * h * ((h - 1) * (h - 1) + 3)) - 4 * (2 * h + h * h) * (2 * h + h * h) =
      (h * h) * ((h - 7) * (5 * h + 1) + 27) := by grind
  rw [heq]
  have h5 : (0 : R) ≤ (5 : R) := by
    have h := add_nonneg (four_nonneg (R := R)) OCR.zero_le_one
    have e : (4 : R) + 1 = 5 := by grind
    rw [e] at h; exact h
  have h7 : (0 : R) ≤ (7 : R) := by
    have h := add_nonneg h5 (two_nonneg (R := R))
    have e : (5 : R) + 2 = 7 := by grind
    rw [e] at h; exact h
  have h27 : (0 : R) ≤ (27 : R) := by
    have h := add_nonneg (add_nonneg h7 h7) (add_nonneg h7 (add_nonneg (four_nonneg (R := R)) (two_nonneg (R := R))))
    have e : (7 : R) + 7 + (7 + (4 + 2)) = 27 := by grind
    rw [e] at h; exact h
  have hh0 : (0 : R) ≤ h := OCR.le_trans h7 hh
  have hfac : (0 : R) ≤ (h - 7) * (5 * h + 1) + 27 :=
    add_nonneg (OCR.mul_nonneg (sub_nonneg_of_le hh) (add_nonneg (OCR.mul_nonneg h5 hh0) OCR.zero_le_one)) h27
  exact OCR.mul_nonneg (sq_nonneg h) hfac

/-- Theorem 8.8 (Zero-Deficit Exact Cross-Block Nonnegativity Identity):
    For any prior block point rotated by `Delta_phi in [0, pi/2]` (`cphi, sphi >= 0`),
    with `hlam = h*lambda*om in [0, 1]` and `c05 = h*mu - 1 >= 0`, the cross-block inner product
    `-<z_{k+1}^{(s)}, g_t^{(s)}> / (om * r_k * r_t)` equals
    `(c05 + hlam)*om*cphi + (1 - hlam)*s*sphi >= 0` identically! -/
theorem coco_zero_deficit_cross_block_exact
    {om s cphi sphi hlam c05 : R}
    (hom : (0 : R) ≤ om) (hs : (0 : R) ≤ s) (hc : (0 : R) ≤ cphi) (hsp : (0 : R) ≤ sphi)
    (hlam0 : (0 : R) ≤ hlam) (hlam1 : hlam ≤ 1) (hc05 : (0 : R) ≤ c05) :
    (0 : R) ≤ -((1 - hlam) * (om * cphi - s * sphi) - (1 + c05) * om * cphi) := by
  have heq : -((1 - hlam) * (om * cphi - s * sphi) - (1 + c05) * om * cphi) =
      (c05 + hlam) * om * cphi + (1 - hlam) * s * sphi := by grind
  rw [heq]
  have t1 : (0 : R) ≤ (c05 + hlam) * om * cphi :=
    OCR.mul_nonneg (OCR.mul_nonneg (add_nonneg hc05 hlam0) hom) hc
  have t2 : (0 : R) ≤ (1 - hlam) * s * sphi :=
    OCR.mul_nonneg (OCR.mul_nonneg (sub_nonneg_of_le hlam1) hs) hsp
  exact add_nonneg t1 t2

/-- Theorem 8.9 (Origin Equilibrium Condition `c1 >= 0` for Theorem 4(1)):
    Whenever `0 <= c1` and `0 <= tau`, the hinge argument `-c1 * tau <= 0` is strictly inactive,
    so `huberClip delta (-(c1 * tau)) = 0` identically (guaranteeing `F_Phi(0, 0) = 0`). -/
theorem huber_clip_zero_of_nonpos [DecidableRel (· ≤ · : R → R → Prop)]
    {delta c1 tau : R} (hc1 : (0 : R) ≤ c1) (htau : (0 : R) ≤ tau) :
    huberClip delta (-(c1 * tau)) = 0 := by
  unfold huberClip
  have hle : -(c1 * tau) ≤ 0 := by
    have hmul : (0 : R) ≤ c1 * tau := OCR.mul_nonneg hc1 htau
    have h1 := add_le_add_right hmul (-(c1 * tau))
    have e1 : (0 : R) + -(c1 * tau) = -(c1 * tau) := by grind
    have e2 : c1 * tau + -(c1 * tau) = 0 := by grind
    rw [e1, e2] at h1
    exact h1
  rw [ite_eq_left_iff.mpr (fun h => absurd hle h)]

end NativeCocoSpectral

-- =============================================================================
-- SECTION 9: CONCRETE RING INSTANCE (`Int`) VERIFYING ZERO CUSTOM AXIOMS
-- =============================================================================
instance : OrderedCommRing Int where
  le_refl := Int.le_refl
  le_trans := @Int.le_trans
  le_antisymm := @Int.le_antisymm
  add_le_add_left := fun c h => Int.add_le_add_left h c
  mul_nonneg := @Int.mul_nonneg
  zero_le_one := by decide
  le_total := Int.le_total

#print axioms eg_universal_linear_floor
#print axioms q1_ge_seven_of_ge_three
#print axioms two_point_q1_product_ge
#print axioms korpelevich_exact_identity
#print axioms korpelevich_contraction_le_one
#print axioms pi2_catapult_lip_prev
#print axioms kirszbraun_equivalence
#print axioms coco_full_h2_nu_zero_valid
#print axioms coco_zero_deficit_post_inner
#print axioms saddle_2d_sharp_1lip_nonneg
#print axioms saddle_block_1lip
#print axioms huber_clip_cocoercive
#print axioms asym_1d_cocoercive
#print axioms asym_1d_sign_flip_step
#print axioms coco_rot_modulus_sq
#print axioms coco_weierstrass_floor
#print axioms coco_rot_ge_three_sixteenths
#print axioms coco_rot_ge_28_at_6
#print axioms coco_rot_ge_quarter_sq
#print axioms coco_rot_ge_four_ninths_of_ge_seven
#print axioms coco_zero_deficit_cross_block_exact
#print axioms huber_clip_zero_of_nonpos

end NonlinearEGImpossibility
