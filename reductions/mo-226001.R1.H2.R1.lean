import OMAReductions.R_mo_226001_R1

-- Reduction mo-226001.R1.H2.R1 of step mo-226001.R1.H2
-- Credit: @magnusbjorklof

namespace OMA.R_mo_226001_R1_H2_R1

open OMA.S_mo_226001 Finset

/-- Finite determination of rational solutions on the fast part.
The two dilation equations are h(f n) = 2 h(n), expanded by parity. -/
def H1 : Prop := ∃ B : ℕ, ∀ h : ℕ → ℚ,
    (∀ n, h (2*n) = h n / 2) → (∀ n, h (2*n+1) = h (3*n+2) / 4) →
    (∀ n, h n ≠ 0 → ∃ i : ℕ, ∀ j : ℕ, 2^j ≤ (f^[j+i] n + 1)^2) →
    (∀ n < B, h n = 0) → ∀ n, h n = 0

/-- Finite determination on the complementary part. Every tail dips
below the same exponential threshold at some later time. -/
def H2 : Prop := ∃ B : ℕ, ∀ h : ℕ → ℚ,
    (∀ n, h (2*n) = h n / 2) → (∀ n, h (2*n+1) = h (3*n+2) / 4) →
    (∀ n, h n ≠ 0 → ∀ i : ℕ, ∃ j : ℕ, (f^[j+i] n + 1)^2 < 2^j) →
    (∀ n < B, h n = 0) → ∀ n, h n = 0

lemma shift (n k : ℕ) :
    (∃ i : ℕ, ∀ j : ℕ, 2^j ≤ (f^[j+i] (f^[k] n) + 1)^2) ↔
    (∃ i : ℕ, ∀ j : ℕ, 2^j ≤ (f^[j+i] n + 1)^2) := by
  constructor
  · rintro ⟨i,hi⟩
    refine ⟨i+k,fun j => ?_⟩
    rw [← Nat.add_assoc, Function.iterate_add_apply]
    exact hi j
  · rintro ⟨i,hi⟩
    refine ⟨i,fun j => ?_⟩
    rw [← Function.iterate_add_apply, show j+i+k=j+k+i by omega]
    exact (Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_add_right j k)).trans (hi _)

lemma combine {a b c : ℕ} (u : Equiv' a b) (v : Equiv' c b) : Equiv' a c := by
  obtain ⟨i,j,h⟩ := u
  obtain ⟨k,l,g⟩ := v
  refine ⟨l+i,j+k,?_⟩
  rw [Function.iterate_add_apply, h, Function.iterate_add_apply, g,
    ← Function.iterate_add_apply, ← Function.iterate_add_apply, Nat.add_comm]

/-- A nonrepeating orbit defines a rational solution supported on its
meeting class. At a meeting f^i n = f^j b, its value is 2^j / 2^i. -/
lemma separate (b : ℕ) (hin : Function.Injective (fun i : ℕ => f^[i] b)) :
    ∃ h : ℕ → ℚ, h b = 1 ∧ (∀ n, h n ≠ 0 → Equiv' n b) ∧
      (∀ n, h (2*n) = h n / 2) ∧ (∀ n, h (2*n+1) = h (3*n+2) / 4) := by
  classical
  have values (n : ℕ) : ∃ v : ℚ, (v ≠ 0 → Equiv' n b) ∧
      ∀ i j : ℕ, f^[i] n = f^[j] b → v * 2^i = 2^j := by
    by_cases hn : Equiv' n b
    · obtain ⟨s,t,hs⟩ := hn
      refine ⟨2^t / 2^s,fun _ => ⟨s,t,hs⟩,?_⟩
      intro i j he
      have u : i+t = s+j := by
        apply hin
        change f^[i+t] b = f^[s+j] b
        rw [Function.iterate_add_apply, ← hs, Function.iterate_add_apply, ← he,
          ← Function.iterate_add_apply, ← Function.iterate_add_apply, Nat.add_comm]
      rw [div_mul_eq_mul_div, div_eq_iff (by positivity), mul_comm, ← pow_add,
        u, pow_add, mul_comm]
    · exact ⟨0,fun h => (h rfl).elim,fun i j he => (hn ⟨i,j,he⟩).elim⟩
  choose h hs hval using values
  have step (n : ℕ) : h (f n) = 2 * h n := by
    by_cases hn : Equiv' (f n) b
    · obtain ⟨i,j,he⟩ := hn
      have ha := hval (f n) i j he
      have hb := hval n (i+1) j (by rw [Function.iterate_succ_apply, he])
      apply mul_right_cancel₀ (show (2 : ℚ)^i ≠ 0 by positivity)
      rw [ha, ← hb, pow_succ]
      ring
    · have h0 : h (f n) = 0 := Classical.byContradiction fun a => hn (hs _ a)
      have h1 : h n = 0 := by
        by_contra hne
        obtain ⟨i,j,he⟩ := hs _ hne
        apply hn
        refine ⟨i,j+1,?_⟩
        rw [← Function.iterate_succ_apply, Function.iterate_succ_apply', he,
          Function.iterate_succ_apply']
      rw [h0,h1,mul_zero]
  have even (n : ℕ) : h (2*n) = h n / 2 := by
    have e := step (2*n)
    rw [show f (2*n) = n by unfold f; split <;> omega] at e
    linarith
  refine ⟨h,by simpa using hval b 0 0 rfl,hs,even,fun n => ?_⟩
  have o := step (2*n+1)
  rw [show f (2*n+1) = 2*(3*n+2) by unfold f; split <;> omega, even] at o
  linarith

lemma small_meeting (fast : H1) (slow : H2) :
    ∃ B : ℕ, ∀ b : ℕ, Function.Injective (fun i : ℕ => f^[i] b) →
      ∃ n < B, Equiv' n b := by
  obtain ⟨A,hA⟩ := fast
  obtain ⟨C,hC⟩ := slow
  refine ⟨A+C,fun b hb => ?_⟩
  obtain ⟨h,hb1,supp,ev,od⟩ := separate b hb
  by_contra hn
  have vanish (n : ℕ) (hn' : n < A+C) : h n = 0 :=
    Classical.byContradiction fun ne => hn ⟨n,hn',supp n ne⟩
  have test (n : ℕ) (hne : h n ≠ 0) :
      (∃ i : ℕ, ∀ j : ℕ, 2^j ≤ (f^[j+i] n + 1)^2) ↔
      (∃ i : ℕ, ∀ j : ℕ, 2^j ≤ (f^[j+i] b + 1)^2) := by
    obtain ⟨s,t,eq⟩ := supp n hne
    rw [← shift n s, eq, shift b t]
  have hne : h b ≠ 0 := by simp [hb1]
  by_cases good : ∃ i : ℕ, ∀ j : ℕ, 2^j ≤ (f^[j+i] b + 1)^2
  · exact hne (hA h ev od (fun n ne => (test n ne).mpr good)
      (fun n hl => vanish n (by omega)) b)
  · apply hne
    apply hC h ev od _ (fun n hl => vanish n (by omega)) b
    intro n ne i
    by_contra! hbad
    exact good ((test n ne).mp ⟨i,hbad⟩)

lemma cover {B : ℕ} (hB : ∀ b : ℕ, Function.Injective (fun i : ℕ => f^[i] b) →
      ∃ n < B, Equiv' n b) (E : Finset ℕ) :
    ∃ t : ℕ, ∃ F ⊆ E, F.card ≤ B ∧ ∀ b ∈ E,
      (∃ j ∈ range (t + 1), ∃ i ∈ range j, f^[i] b = f^[j] b) ∨
      ∃ m ∈ F, ∃ i ∈ range (t + 1), ∃ j ∈ range (t + 1), f^[i] m = f^[j] b := by
  classical
  let S := (range B).filter fun n => ∃ a ∈ E, Equiv' a n
  have choose_rep : ∀ n ∈ S, ∃ a ∈ E, Equiv' a n := fun _ h => (mem_filter.mp h).2
  choose! rep hr he using choose_rep
  let F := S.image rep
  have key (b : ℕ) : ∃ t : ℕ, b ∈ E →
      (∃ j ≤ t, ∃ i < j, f^[i] b = f^[j] b) ∨
      ∃ m ∈ F, ∃ i ≤ t, ∃ j ≤ t, f^[i] m = f^[j] b := by
    by_cases hb : b ∈ E
    · by_cases hin : Function.Injective (fun i : ℕ => f^[i] b)
      · obtain ⟨n,hn,i,j,eq⟩ := hB b hin
        have hbn : Equiv' b n := ⟨j,i,eq.symm⟩
        have hs : n ∈ S := mem_filter.mpr ⟨mem_range.mpr hn,b,hb,hbn⟩
        obtain ⟨u,v,huv⟩ := combine (he n hs) hbn
        exact ⟨u+v,fun _ => Or.inr ⟨rep n,mem_image_of_mem rep hs,u,by omega,v,by omega,huv⟩⟩
      · unfold Function.Injective at hin
        push Not at hin
        obtain ⟨i,j,hij,ne⟩ := hin
        rcases lt_or_gt_of_ne ne with lt|gt
        · exact ⟨j,fun _ => Or.inl ⟨j,le_rfl,i,lt,hij⟩⟩
        · exact ⟨i,fun _ => Or.inl ⟨i,le_rfl,j,gt,hij.symm⟩⟩
    · exact ⟨0,fun h => (hb h).elim⟩
  choose T hT using key
  refine ⟨E.sup T,F,?_,?_,?_⟩
  · intro m hm
    obtain ⟨n,hn,rfl⟩ := mem_image.mp hm
    exact hr n hn
  · exact card_image_le.trans ((card_filter_le _ _).trans (card_range _).le)
  · intro b hb
    have le : T b ≤ E.sup T := le_sup hb
    rcases hT b hb with ⟨j,hj,i,hi,eq⟩|⟨m,hm,i,hi,j,hj,eq⟩
    · exact Or.inl ⟨j,mem_range.mpr (by omega),i,mem_range.mpr hi,eq⟩
    · exact Or.inr ⟨m,hm,i,mem_range.mpr (by omega),j,mem_range.mpr (by omega),eq⟩

theorem main : H1 → H2 → OMA.R_mo_226001_R1.H2 := by
  intro fast slow
  obtain ⟨B,hB⟩ := small_meeting fast slow
  exact ⟨B,fun N => ⟨N,le_rfl,cover hB _⟩⟩

end OMA.R_mo_226001_R1_H2_R1
