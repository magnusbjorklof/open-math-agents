import OMAReductions.R_riemannZeta_distinct_prop_lt_R1_H1_R1_H2_R1

-- Reduction riemannZeta.distinct_prop_lt.R1.H1.R1.H2.R1.H3.R1 of step riemannZeta.distinct_prop_lt.R1.H1.R1.H2.R1.H3
-- Credit: @magnusbjorklof

namespace OMA.R_riemannZeta_distinct_prop_lt_R1_H1_R1_H2_R1_H3_R1

open ZetaZeros Filter Classical MeasureTheory Finset

/-- A pointwise estimate for the window on the whole strip. The square
is bilinear, so no sign assumption on the summands is needed. -/
def H1 : Prop := ∀ l ∈ Set.Ioo (0 : ℝ) 1, ∀ᶠ T : ℝ in atTop,
    let L := l * Real.log (T / (2 * Real.pi))
    let d := ⌊L * T / (2 * Real.pi)⌋₊
    let φ := fun t : ℝ => Real.sqrt (Real.cos (Real.sqrt 2 * l * (t / L))) *
      Real.smoothTransition (L / 2 - |t|)
    let u := fun (z : ℂ) (k : Fin d) =>
      (∫ t : ℝ, (φ t : ℂ) * Complex.exp ((z - 1 / 2 - Complex.I * (T + (k : ℝ) * (2 * Real.pi / L))) * t)) /
        (Real.sqrt (L * ∫ t : ℝ, φ t ^ 2) : ℂ)
    ∀ z : ℂ, 0 < z.re → z.re < 1 → T < z.im → z.im ≤ 2*T →
      (1 - ∑ k : Fin d, (u z k * u z k).re) *
        (1 + min (z.im - T) (2*T - z.im))^3 ≤ Real.sqrt T

/-- The two endpoint intervals of length T^(1/4) contain at most
a constant times T^(-3/4) of the dyadic mass, counting multiplicity. -/
def H2 : Prop := ∃ C : ℝ, 0 < C ∧ ∀ᶠ T : ℝ in atTop,
    ∀ Z : Finset ℂ, (Z : Set ℂ) = nontrivialZeros riemannZeta T (2 * T) →
      let R := Real.sqrt (Real.sqrt T)
      R^3 * (∑ z ∈ Z, if min (z.im - T) (2*T - z.im) ≤ R then
        (analyticOrderNatAt riemannZeta z : ℝ) else 0) ≤ C * N riemannZeta T (2*T)

lemma loss {R δ v : ℝ} (hR : 0 < R) (hd : 0 ≤ δ)
    (h : (1 - v) * (1 + δ)^3 ≤ R^2) :
    R * (1 - v) ≤ 1 + (if δ ≤ R then R^3 else 0) := by
  by_cases hv : 1 - v ≤ 0
  · exact (mul_nonpos_of_nonneg_of_nonpos hR.le hv).trans (by split_ifs <;> positivity)
  have hv' := lt_of_not_ge hv
  split_ifs with hδ
  · have hc : (1 : ℝ)^3 ≤ (1 + δ)^3 := by gcongr; linarith
    have hl := (mul_le_mul_of_nonneg_left hc hv'.le).trans h
    rw [one_pow, mul_one] at hl
    nlinarith [mul_le_mul_of_nonneg_left hl hR.le]
  · have hc : R^3 ≤ (1 + δ)^3 := by gcongr; linarith
    have hl := (mul_le_mul_of_nonneg_left hc hv'.le).trans h
    apply le_of_mul_le_mul_right _ (show 0 < R^2 by positivity)
    linarith

lemma total {Z : Finset ℂ} {d : ℕ} (u : ℂ → Fin d → ℂ) (m : ℂ → ℕ)
    (δ : ℂ → ℝ) {R C A ε : ℝ} (hr : 0 < R) (hc : 1 + C ≤ R * ε)
    (hm : A = ∑ z ∈ Z, (m z : ℝ))
    (hnear : R^3 * (∑ z ∈ Z, if δ z ≤ R then (m z : ℝ) else 0) ≤ C * A)
    (h : ∀ z ∈ Z, 0 ≤ δ z ∧
      (1 - ∑ k : Fin d, (u z k * u z k).re) * (1 + δ z)^3 ≤ R^2) :
    (1 - ε) * A ≤ ∑ k : Fin d, (∑ z ∈ Z, (m z : ℂ) * u z k * u z k).re := by
  let v (z : ℂ) := ∑ k : Fin d, (u z k * u z k).re
  have heq : (∑ k : Fin d, (∑ z ∈ Z, (m z : ℂ) * u z k * u z k).re) =
      ∑ z ∈ Z, (m z : ℝ) * v z := by
    simp only [Complex.re_sum, v, mul_sum, mul_assoc, 
      Complex.mul_re, Complex.natCast_re, Complex.natCast_im, zero_mul, sub_zero]
    rw [sum_comm]
  rw [heq]
  have hA : 0 ≤ A := by rw [hm]; positivity
  have aux : R * (A - ∑ z ∈ Z, (m z : ℝ) * v z) ≤ (1 + C) * A := by
    calc
      _ ≤ A + R^3 * (∑ z ∈ Z, if δ z ≤ R then (m z : ℝ) else 0) := by
        rw [hm, ← sum_sub_distrib, mul_sum, mul_sum, ← sum_add_distrib]
        apply sum_le_sum
        intro z hz
        have hu := mul_le_mul_of_nonneg_left (loss hr (h z hz).1 (h z hz).2)
          (Nat.cast_nonneg (m z) : (0 : ℝ) ≤ _)
        change (m z : ℝ) * (R * (1 - v z)) ≤ _ at hu
        split_ifs at hu ⊢ <;> linarith
      _ ≤ _ := by linarith
  apply le_of_mul_le_mul_left _ hr
  linarith [aux.trans (mul_le_mul_of_nonneg_right hc hA)]
theorem main : H1 → H2 → OMA.R_riemannZeta_distinct_prop_lt_R1_H1_R1_H2_R1.H3 := by
  rintro hwin ⟨C,hC,hcount⟩ ε he l hl
  have ht := Real.tendsto_sqrt_atTop.comp Real.tendsto_sqrt_atTop
  filter_upwards [hwin l hl,hcount,ht.eventually_ge_atTop ((1+C)/ε),
    eventually_gt_atTop (0 : ℝ)] with T hw hn hlarge hT
  intro Z hZ
  let R := Real.sqrt (Real.sqrt T)
  have hN : (N riemannZeta T (2*T) : ℝ) =
      ∑ z ∈ Z, (analyticOrderNatAt riemannZeta z : ℝ) := by
    unfold N Complex.zeroCountOn
    rw [← hZ, finsum_mem_coe_finset, Nat.cast_sum]
  dsimp only at hw ⊢
  apply total _ _ (fun z => min (z.im - T) (2*T - z.im)) (R := R)
    (by unfold R; positivity) ((div_le_iff₀ he).mp hlarge) hN (hn Z hZ)
  intro z hz
  have hz' : z ∈ nontrivialZeros riemannZeta T (2*T) := by rwa [← hZ]
  obtain ⟨_,ha,hb,hc,hd⟩ := hz'
  refine ⟨le_min (by linarith) (by linarith), ?_⟩
  rw [show R^2 = Real.sqrt T from Real.sq_sqrt (Real.sqrt_nonneg _)]
  exact hw z ha hb hc hd

end OMA.R_riemannZeta_distinct_prop_lt_R1_H1_R1_H2_R1_H3_R1
