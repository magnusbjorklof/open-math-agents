import OMAReductions.R_mo_42902_R1
import Mathlib

-- Reduction mo-42902.R1.H2.R2 of step mo-42902.R1.H2
-- Credit: @magnusbjorklof

namespace OMA.R_mo_42902_R1_H2_R2
open Matrix Finset

/-- Among points at which every linear form is at least r, take one with
as many tight constraints as possible. Their common kernel is then the
kernel of the entire family, including when there is lineality. -/
lemma moveToFace {I : Type} [Fintype I] {E : Type} [AddCommGroup E] [Module ℝ E]
    (L : E → I → ℝ)
    (step : ∀ x v t i, L (x + (t : ℝ) • v) i = L x i + t * L v i)
    (neg : ∀ v i, L (-v) i = - L v i)
    (x₀ : E) (i : I) (least : ∀ j, L x₀ i ≤ L x₀ j) :
    ∃ x, L x i = L x₀ i ∧ (∀ j, L x i ≤ L x j) ∧
      ∀ v, (∀ j, L x j = L x i → L v j = 0) → ∀ j, L v j = 0 := by
  classical
  let ties (x : E) := univ.filter (fun j => L x j = L x i)
  let family := (univ : Finset (Finset I)).filter
    (fun s => ∃ x, L x i = L x₀ i ∧ (∀ j, L x i ≤ L x j) ∧ s = ties x)
  have non : family.Nonempty := ⟨ties x₀,mem_filter.mpr ⟨mem_univ _,x₀,rfl,least,rfl⟩⟩
  obtain ⟨s,hs,hmax⟩ := exists_max_image family Finset.card non
  obtain ⟨x,hpos,hmin,rfl⟩ := (mem_filter.mp hs).2
  refine ⟨x,hpos,hmin,?_⟩
  have move (v : E) (fixed : ∀ j, L x j = L x i → L v j = 0) : ∀ j, 0 ≤ L v j := by
    intro j
    by_contra! h
    let bad := univ.filter (fun k => L v k < 0)
    let time (k : I) := (L x k - L x i) / (-L v k)
    obtain ⟨k,hk,hsmall⟩ := exists_min_image bad time
      ⟨j,mem_filter.mpr ⟨mem_univ _,h⟩⟩
    have slope := (mem_filter.mp hk).2
    have start : L x i < L x k :=
      lt_of_le_of_ne (hmin k) (fun e => slope.ne (fixed k e.symm))
    have den : 0 < -L v k := neg_pos.mpr slope
    have ht : 0 < time k := div_pos (sub_pos.mpr start) den
    let w := x + time k • v
    have atw (l : I) : L w l = L x l + time k * L v l := step _ _ _ _
    have pw : L w i = L x i := by rw [atw,fixed i rfl,mul_zero,add_zero]
    have mw (l : I) : L w i ≤ L w l := by
      rw [pw,atw]
      by_cases hl : L v l < 0
      · have hb := hsmall l (mem_filter.mpr ⟨mem_univ _,hl⟩)
        have g := (le_div_iff₀ (neg_pos.mpr hl)).mp hb
        linarith
      · exact (hmin l).trans (le_add_of_nonneg_right (mul_nonneg ht.le (le_of_not_gt hl)))
    have sub : ties x ⊆ ties w := by
      intro l hl
      have e := (mem_filter.mp hl).2
      exact mem_filter.mpr ⟨mem_univ _,by rw [pw,atw,e,fixed l e,mul_zero,add_zero]⟩
    have new : k ∈ ties w := by
      refine mem_filter.mpr ⟨mem_univ _,?_⟩
      rw [pw,atw]
      have g : time k * (-L v k) = L x k - L x i := div_mul_cancel₀ _ den.ne'
      linarith
    have strict : ties x ⊂ ties w :=
      ⟨sub,fun e => start.ne ((mem_filter.mp (e new)).2.symm)⟩
    exact (card_lt_card strict).not_ge (hmax _ (mem_filter.mpr ⟨mem_univ _,w,pw.trans hpos,mw,rfl⟩))
  intro v fixed j
  have hi := move (-v) (fun l h => by rw [neg,fixed l h,neg_zero]) j
  rw [neg] at hi
  exact le_antisymm (neg_nonneg.mp hi) (move v fixed j)
lemma detStep {n : ℕ} (a : Fin (n+1) → ℂ) (M : Matrix (Fin (n+1)) (Fin (n+1)) ℂ) (z : ℂ) :
    (diagonal (Function.update a 0 (a 0 + z)) + M).det =
      (diagonal a + M).det + z * (diagonal (fun j : Fin n => a j.succ) +
        M.submatrix Fin.succ Fin.succ).det := by
  let L := diagonal (Function.update a 0 (a 0 + z)) + M
  let K := diagonal a + M
  have row (j : Fin (n+1)) : L 0 j = K 0 j + if j = 0 then z else 0 := by
    by_cases hj : j = 0
    · subst j
      simp [L,K]
      ring
    · simp [L,K,hj,Ne.symm hj]
  have same (j : Fin (n+1)) : L.submatrix Fin.succ j.succAbove =
      K.submatrix Fin.succ j.succAbove := by
    ext x y
    simp [L,K,diagonal_apply]
  have sub : K.submatrix Fin.succ Fin.succ =
      diagonal (fun j : Fin n => a j.succ) + M.submatrix Fin.succ Fin.succ := by
    ext i j
    simp [K,diagonal_apply]
  change L.det = K.det + _
  rw [det_succ_row_zero L,det_succ_row_zero K]
  simp_rw [row,same,mul_add,add_mul]
  rw [sum_add_distrib]
  congr 1
  rw [sum_eq_single 0]
  · simp [sub]
  · intro j _ hj
    simp [hj]
  · simp

/-
For each permutation put P = full product and q = product with row 0
removed. The determinant D and its principal cofactor C give the same
two coefficients on the matrix side. The gap vectors (P-D,q-C) live in
four real dimensions. Only check supports for which the active vectors
span all gap vectors, expressed by equality of annihilators.

For full rank, these tests require at least four independent active
vectors. Lower ranks use the same test without a genericity assumption.
In H1 the supporting functional uses only the cofactor products q. H2 tests the full products at the given first eigenvalue.
-/
def H1 : Prop :=
  ∀ (n : ℕ), 3 ≤ n → ∀ (a b : Fin (n+1) → ℂ)
    (W : Matrix.unitaryGroup (Fin (n+1)) ℂ) (f : ℂ →L[ℝ] ℝ),
    let T := (W : Matrix (Fin (n+1)) (Fin (n+1)) ℂ)
    let M := T * diagonal b * star T
    let P := fun σ : Equiv.Perm (Fin (n+1)) => ∏ i, (a i + b (σ i))
    let q := fun σ : Equiv.Perm (Fin (n+1)) => ∏ i : Fin n, (a i.succ + b (σ i.succ))
    let D := (diagonal a + M).det
    let C := (diagonal (fun i : Fin n => a i.succ) + M.submatrix Fin.succ Fin.succ).det
    let g := fun (s t : ℂ) σ => f (s * (P σ - D) + t * (q σ - C))
    ∀ τ, (∀ σ, f (q τ) ≤ f (q σ)) →
      (∀ s t, (∀ σ, f (q σ) = f (q τ) → g s t σ = 0) → ∀ σ, g s t σ = 0) →
      f (q τ) ≤ f C

def H2 : Prop :=
  ∀ (n : ℕ), 3 ≤ n → ∀ (a b : Fin (n+1) → ℂ)
    (W : Matrix.unitaryGroup (Fin (n+1)) ℂ) (f : ℂ →L[ℝ] ℝ),
    let T := (W : Matrix (Fin (n+1)) (Fin (n+1)) ℂ)
    let M := T * diagonal b * star T
    let P := fun σ : Equiv.Perm (Fin (n+1)) => ∏ i, (a i + b (σ i))
    let q := fun σ : Equiv.Perm (Fin (n+1)) => ∏ i : Fin n, (a i.succ + b (σ i.succ))
    let D := (diagonal a + M).det
    let C := (diagonal (fun i : Fin n => a i.succ) + M.submatrix Fin.succ Fin.succ).det
    let g := fun (s t : ℂ) σ => f (s * (P σ - D) + t * (q σ - C))
    ∀ τ, (∀ σ, f (P τ) ≤ f (P σ)) →
      (∀ s t, (∀ σ, f (P σ) = f (P τ) → g s t σ = 0) → ∀ σ, g s t σ = 0) →
      f (P τ) ≤ f D


set_option maxHeartbeats 1200000 in
theorem main : H1 → H2 → OMA.R_mo_42902_R1.H2 := by
  intro infinity corner m hm
  cases m with
  | zero => omega
  | succ n =>
    intro a b U V
    dsimp only
    rw [OMA.R_mo_42902_R1.relative_det]
    let W := star U * V
    let T := (W : Matrix (Fin (n+1)) (Fin (n+1)) ℂ)
    let M := T * diagonal b * star T
    let q (σ : Equiv.Perm (Fin (n+1))) := ∏ j : Fin n, (a j.succ + b (σ j.succ))
    let P (σ : Equiv.Perm (Fin (n+1))) := ∏ j, (a j + b (σ j))
    let D := (diagonal a + M).det
    let C := (diagonal (fun j : Fin n => a j.succ) + M.submatrix Fin.succ Fin.succ).det
    change D ∈ convexHull ℝ (Set.range P)
    by_contra outside
    have closed : IsClosed (convexHull ℝ (Set.range P)) :=
      ((Set.finite_range P).isCompact_convexHull (𝕜 := ℝ)).isClosed
    obtain ⟨f,r,hf,hr⟩ :=
      geometric_hahn_banach_point_closed (convex_convexHull ℝ _) closed outside
    let L (w : ℂ × ℂ) (σ : Equiv.Perm (Fin (n+1))) :=
      f (w.1 * (P σ - D) + w.2 * (q σ - C))
    have step (x v : ℂ × ℂ) (t : ℝ) (σ) : L (x + t • v) σ = L x σ + t * L v σ := by
      simp only [L,Prod.fst_add,Prod.snd_add,Prod.smul_fst,Prod.smul_snd,
        add_mul,smul_mul_assoc,map_add,map_smul,smul_eq_mul]
      ring
    have neg (v : ℂ × ℂ) (σ) : L (-v) σ = -L v σ := by
      simp only [L,Prod.fst_neg,Prod.snd_neg,neg_mul,map_neg,map_add]
      ring
    obtain ⟨τ,_,hτ⟩ := exists_min_image univ (L (1,0)) univ_nonempty
    have init : 0 < L (1,0) τ := by
      have g := hr (P τ) (subset_convexHull ℝ _ ⟨τ,rfl⟩)
      simpa only [L,one_mul,zero_mul,add_zero,map_sub] using sub_pos.mpr (hf.trans g)
    obtain ⟨⟨u,v⟩,he,hmin,htie⟩ := moveToFace L step neg (1,0) τ (fun j => hτ j (mem_univ _))
    have pos := init.trans_eq he.symm
    by_cases hu : u = 0
    · subst u
      let g := f.comp (ContinuousLinearMap.mul ℝ ℂ v)
      have val (j) : L (0,v) j = g (q j) - g C := by
        change f (0 * (P j - D) + v * (q j - C)) = f (v * q j) - f (v * C)
        rw [zero_mul,zero_add,mul_sub,map_sub]
      have result : g (q τ) ≤ g C := by
        apply infinity n (by omega) a b W g τ
        · intro j
          have h := hmin j
          rw [val,val] at h
          exact (sub_le_sub_iff_right _).mp h
        · intro s t h j
          have eq (k) : g (s * (P k - D) + t * (q k - C)) = L (v*s,v*t) k := by
            change f (v * _) = f (v*s * (P k - D) + v*t * (q k - C))
            congr 1
            ring
          exact (eq j).trans (htie (v*s,v*t) (fun k hk =>
            (eq k).symm.trans (h k (by rw [val,val] at hk; simpa using hk))) j)
      rw [val] at pos
      exact (not_lt.mpr result) (sub_pos.mp pos)
    let z := v / u
    have uz : u * z = v := mul_div_cancel₀ _ hu
    let a' := Function.update a 0 (a 0 + z)
    have prod (σ : Equiv.Perm (Fin (n+1))) :
        (∏ j, (a' j + b (σ j))) = P σ + z * q σ := by
      unfold P q
      rw [Fin.prod_univ_succ, Fin.prod_univ_succ (fun j => a j + b (σ j))]
      simp only [a',Function.update_self,Function.update_of_ne (Fin.succ_ne_zero _)]
      ring
    let g := f.comp (ContinuousLinearMap.mul ℝ ℂ u)
    let P' (σ : Equiv.Perm (Fin (n+1))) := ∏ j, (a' j + b (σ j))
    let D' := (diagonal a' + M).det
    have det : D' = D + z * C := detStep a M z
    have val (j) : L (u,v) j = g (P' j) - g D' := by
      change f (u * (P j - D) + v * (q j - C)) = f (u * P' j) - f (u * D')
      unfold P'
      rw [← map_sub,prod,det,← uz]
      congr 1
      ring
    have result : g (P' τ) ≤ g D' := by
      have test := corner n (by omega) a' b W g τ
      have later (σ : Equiv.Perm (Fin (n+1))) :
          (∏ j : Fin n, (a' j.succ + b (σ j.succ))) = q σ := by simp [a',q]
      dsimp only at test
      simp_rw [later] at test
      have sub : (diagonal (fun i : Fin n => a' i.succ) + M.submatrix Fin.succ Fin.succ).det = C :=
        by simp [C,a']
      change (∀ j, g (P' τ) ≤ g (P' j)) →
        (∀ s t : ℂ, (∀ j, g (P' j) = g (P' τ) →
          g (s * (P' j - D') + t * (q j -
            (diagonal (fun i : Fin n => a' i.succ) + M.submatrix Fin.succ Fin.succ).det)) = 0) →
          ∀ j, g (s * (P' j - D') + t * (q j -
            (diagonal (fun i : Fin n => a' i.succ) + M.submatrix Fin.succ Fin.succ).det)) = 0) →
        g (P' τ) ≤ g D' at test
      rw [sub] at test
      apply test
      · intro j
        have h := hmin j
        rw [val,val] at h
        exact (sub_le_sub_iff_right _).mp h
      · intro s t h j
        have eq (k) : g (s * (P' k - D') + t * (q k - C)) = L (u*s,u*(t+s*z)) k := by
          change f (u * (s * (P' k - D') + t * (q k - C))) =
            f (u*s * (P k - D) + u*(t+s*z) * (q k - C))
          unfold P'
          rw [prod,det]
          congr 1
          ring
        exact (eq j).trans (htie (u*s,u*(t+s*z)) (fun k hk =>
          (eq k).symm.trans (h k (by rw [val,val] at hk; simpa using hk))) j)
    rw [val] at pos
    exact (not_lt.mpr result) (sub_pos.mp pos)

end OMA.R_mo_42902_R1_H2_R2
