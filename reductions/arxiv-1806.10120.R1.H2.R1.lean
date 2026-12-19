import OMAReductions.R_arxiv_1806_10120_R1

-- Reduction arxiv-1806.10120.R1.H2.R1 of step arxiv-1806.10120.R1.H2
-- Credit: @magnusbjorklof

namespace OMA.R_arxiv_1806_10120_R1_H2_R1

open MeasureTheory OMA.S_arxiv_1806_10120 OMA.R_arxiv_1806_10120_R1

/- A strictly positive weight vector forces Pareto efficiency at the observations.
This gives two sufficient interpolation problems without weights. The poles need
not be observations, the heights need not come from f, and the tent need not
be normalized. Its off-sample upper bound is only almost everywhere. -/

/-- MTP₂ interpolation on the Pareto frontier. -/
def H1 : Prop :=
  ∀ (d n : ℕ) (X : Fin n → Space d) (f : Density d), 2 ≤ d → 2 ≤ n →
    IsLogConcaveDensity f → IsMTP2 f → (∀ i, 0 < f (X i)) →
    (∀ g, IsLogConcaveDensity g → IsMTP2 g → (∀ i, f (X i) ≤ g (X i)) →
      ∀ i, g (X i) ≤ f (X i)) →
    ∃ (k : ℕ) (P : Fin k → Space d) (y : Fin k → ℝ),
      let T := tentDensity P y
      IsMTP2 T ∧ 0 < (∫ x, T x) ∧ T ≤ᵐ[volume] f ∧ ∀ i, f (X i) ≤ T (X i)

/-- Log-L-natural interpolation on the Pareto frontier. -/
def H2 : Prop :=
  ∀ (d n : ℕ) (X : Fin n → Space d) (f : Density d), 2 ≤ d → 2 ≤ n →
    IsLogConcaveDensity f → IsLogLNaturalConcave f → (∀ i, 0 < f (X i)) →
    (∀ g, IsLogConcaveDensity g → IsLogLNaturalConcave g → (∀ i, f (X i) ≤ g (X i)) →
      ∀ i, g (X i) ≤ f (X i)) →
    ∃ (k : ℕ) (P : Fin k → Space d) (y : Fin k → ℝ),
      let T := tentDensity P y
      IsLogLNaturalConcave T ∧ 0 < (∫ x, T x) ∧ T ≤ᵐ[volume] f ∧ ∀ i, f (X i) ≤ T (X i)

-- Adapted from @dynamicwebpaige's Tent1D.pos_at_samples.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/0b3c7bc3d4de01eb241eff03980e68f72d1e09c0/proofs/arxiv-1806.10120.R1.H1.lean#L21-L40 (via LTS Wiki)
lemma efficient {d n : ℕ} (X : Fin n → Space d) (w : Fin n → ℝ)
    (hw : ∀ i, 0 < w i) (S : Density d → Prop)
    (gauss : ∀ g, IsMTP2 g → IsLogLNaturalConcave g → S g)
    (f : Density d) (hf : IsLogConcaveDensity f)
    (hmax : ∀ g, IsLogConcaveDensity g → S g → likelihood X w g ≤ likelihood X w f) :
    (∀ i, 0 < f (X i)) ∧
    ∀ g, IsLogConcaveDensity g → S g → (∀ i, f (X i) ≤ g (X i)) →
      ∀ i, g (X i) ≤ f (X i) := by
  obtain ⟨p,hp,hm,hl,hpos,_⟩ := exists_gaussian_density d 0 1 one_pos
  have hL : 0 < likelihood X w f :=
    lt_of_lt_of_le (Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (hpos (X i)) _)
      (hmax p hp (gauss p hm hl))
  have hX (i) : 0 < f (X i) := by
    refine lt_of_le_of_ne (hf.1 _) ?_
    intro h
    apply hL.ne'
    unfold likelihood
    refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
    rw [← h]
    exact Real.zero_rpow (hw i).ne'
  refine ⟨hX, ?_⟩
  intro g hg hs hle i
  by_contra! hgt
  apply (hmax g hg hs).not_gt
  unfold likelihood
  exact Finset.prod_lt_prod (fun j _ => Real.rpow_pos_of_pos (hX j) _)
    (fun j _ => Real.rpow_le_rpow (hX j).le (hle j) (hw j).le)
    ⟨i, Finset.mem_univ i, Real.rpow_lt_rpow (hX i).le hgt (hw i)⟩

-- Adapted from @dynamicwebpaige's Tent1D.rescaled_tent_isLogConcave.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/0b3c7bc3d4de01eb241eff03980e68f72d1e09c0/proofs/arxiv-1806.10120.R1.H1.lean#L154-L176 (via LTS Wiki)
lemma normalize {d k : ℕ} (P : Fin k → Space d) (y : Fin k → ℝ)
    (h : 0 < ∫ x, tentDensity P y x) :
    IsLogConcaveDensity (fun x => (∫ u, tentDensity P y u)⁻¹ * tentDensity P y x) := by
  let I := ∫ u, tentDensity P y u
  have hi : 0 < I⁻¹ := inv_pos.mpr h
  have hint : Integrable (tentDensity P y) volume := by
    by_contra hn
    exact h.ne' (integral_undef hn)
  refine ⟨fun x => mul_nonneg hi.le (tentDensity_nonneg P y x),
    hint.const_mul I⁻¹, ?_, ?_⟩
  · rw [integral_const_mul, inv_mul_cancel₀ h.ne']
  · intro x z t ht hu
    change (I⁻¹ * tentDensity P y x) ^ t * (I⁻¹ * tentDensity P y z) ^ (1-t) ≤
      I⁻¹ * tentDensity P y (t • x + (1-t) • z)
    rw [Real.mul_rpow hi.le (tentDensity_nonneg P y x),
      Real.mul_rpow hi.le (tentDensity_nonneg P y z), mul_mul_mul_comm,
      ← Real.rpow_add hi, add_sub_cancel, Real.rpow_one]
    exact mul_le_mul_of_nonneg_left (tentDensity_logConcave P y x z t ht hu) hi.le

lemma recover {d n : ℕ} {X : Fin n → Space d} (hn : 2 ≤ n)
    (S : Density d → Prop) (scale : ∀ g, S g → ∀ c : ℝ, S (fun x => c * g x))
    (f : Density d) (hf : IsLogConcaveDensity f) (hp : ∀ i, 0 < f (X i))
    (he : ∀ g, IsLogConcaveDensity g → S g → (∀ i, f (X i) ≤ g (X i)) →
      ∀ i, g (X i) ≤ f (X i))
    (ht : ∃ (k : ℕ) (P : Fin k → Space d) (y : Fin k → ℝ),
      let T := tentDensity P y
      S T ∧ 0 < (∫ x, T x) ∧ T ≤ᵐ[volume] f ∧ ∀ i, f (X i) ≤ T (X i)) :
    HasTentForm f := by
  obtain ⟨k,P,y,hs,hm,hle,hx⟩ := ht
  let T := tentDensity P y
  let I := ∫ x, T x
  have hint : Integrable T volume := by
    by_contra h
    exact hm.ne' (integral_undef h)
  have hI : I ≤ 1 := (integral_mono_ae hint hf.2.1 hle).trans_eq hf.2.2.1
  have hi : 1 ≤ I⁻¹ := (one_le_inv₀ hm).mpr hI
  have hdom (i) : f (X i) ≤ I⁻¹ * T (X i) :=
    (hx i).trans (le_mul_of_one_le_left (tentDensity_nonneg P y _) hi)
  have hrev := he _ (normalize P y hm) (scale T hs I⁻¹) hdom
  have heq : I = 1 := by
    refine hI.eq_or_lt.resolve_right ?_
    intro hlt
    let i : Fin n := ⟨0, by omega⟩
    have hinc : T (X i) < I⁻¹ * T (X i) :=
      lt_mul_of_one_lt_left ((hp i).trans_le (hx i)) ((one_lt_inv₀ hm).mpr hlt)
    exact (hrev i).not_gt ((hx i).trans_lt hinc)
  exact ⟨k,P,y,((integral_eq_iff_of_ae_le hint hf.2.1 hle).mp
    (heq.trans hf.2.2.1.symm)).symm⟩

lemma scale_pair {a b x y c : ℝ} (h : a*b ≤ x*y) :
    (c*a)*(c*b) ≤ (c*x)*(c*y) := by
  rw [mul_mul_mul_comm, mul_mul_mul_comm c x]
  exact mul_le_mul_of_nonneg_left h (mul_self_nonneg _)

theorem main : H1 → H2 → OMA.R_arxiv_1806_10120_R1.H2 := by
  intro h1 h2 d n X w hd hn hw _
  constructor
  · intro f hf hs hmax
    obtain ⟨hp,he⟩ := efficient X w hw IsMTP2 (fun _ a _ => a) f hf hmax
    exact recover hn IsMTP2 (fun _ h _ a b => scale_pair (h a b))
      f hf hp he (h1 d n X f hd hn hf hs hp he)
  · intro f hf hs hmax
    obtain ⟨hp,he⟩ := efficient X w hw IsLogLNaturalConcave (fun _ _ b => b) f hf hmax
    exact recover hn IsLogLNaturalConcave (fun _ h _ a b t ht => scale_pair (h a b t ht))
      f hf hp he (h2 d n X f hd hn hf hs hp he)

end OMA.R_arxiv_1806_10120_R1_H2_R1
