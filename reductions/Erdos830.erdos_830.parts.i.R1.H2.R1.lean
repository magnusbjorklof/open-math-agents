import OMAReductions.R_Erdos830_erdos_830_parts_i_R1

-- Reduction Erdos830.erdos_830.parts.i.R1.H2.R1 of step Erdos830.erdos_830.parts.i.R1.H2
-- Credit: @magnusbjorklof

namespace OMA.R_Erdos830_erdos_830_parts_i_R1_H2_R1

open Finset

/-- Count ordered cofactor pairs with both prime candidates integral and
locally admissible. For A = σ(u), B = σ(v), D = uB + vA - AB > 0, the
two equations determine p and q uniquely. The square of the one-prime
count divided by the population should be unbounded. -/
def H1 : Prop :=
  ∀ K : ℕ, ∃ (X : ℕ) (S : Finset (ℕ × ℕ × ℕ × ℕ)),
    (∀ u v p q : ℕ, (u,v,p,q) ∈ S ↔
      let A := ∑ d ∈ u.divisors, d
      let B := ∑ d ∈ v.divisors, d
      let D := u*B + v*A - A*B
      0 < u ∧ u ≤ X ∧ 0 < v ∧ v ≤ X ∧ 0 < D ∧
      D * (p+1) = B * (u+v) ∧ D * (q+1) = A * (u+v) ∧
      1 < p ∧ 1 < q ∧ u.Coprime p ∧ v.Coprime q ∧ u*p ≠ v*q) ∧
    K * S.card < (S.filter fun w => w.2.2.1.Prime).card ^ 2

/-- Lower correlation bound for simultaneous primality. Swapping the
two sides preserves the population, so the two marginal counts agree.
The additive one allows exceptions at small cutoffs. -/
def H2 : Prop :=
  ∃ C : ℕ, ∀ (X : ℕ) (S : Finset (ℕ × ℕ × ℕ × ℕ)),
    (∀ u v p q : ℕ, (u,v,p,q) ∈ S ↔
      let A := ∑ d ∈ u.divisors, d
      let B := ∑ d ∈ v.divisors, d
      let D := u*B + v*A - A*B
      0 < u ∧ u ≤ X ∧ 0 < v ∧ v ≤ X ∧ 0 < D ∧
      D * (p+1) = B * (u+v) ∧ D * (q+1) = A * (u+v) ∧
      1 < p ∧ 1 < q ∧ u.Coprime p ∧ v.Coprime q ∧ u*p ≠ v*q) →
    (S.filter fun w => w.2.2.1.Prime).card ^ 2 ≤
      C * ((S.filter fun w => w.2.2.1.Prime ∧ w.2.2.2.Prime).card + 1) * S.card

lemma divisors_mul {u p : ℕ} (h : u.Coprime p) (hp : p.Prime) :
    ∑ d ∈ (u*p).divisors, d = (∑ d ∈ u.divisors, d) * (p+1) := by
  rw [h.sum_divisors_mul, hp.divisors]
  simp [Ne.symm hp.ne_one, add_comm]

lemma eliminate {u v A B p q : ℕ} (hD : 0 < u*B + v*A - A*B)
    (hp : (u*B + v*A - A*B) * (p+1) = B * (u+v))
    (hq : (u*B + v*A - A*B) * (q+1) = A * (u+v)) :
    A * (p+1) = u*p + v*q ∧ B * (q+1) = u*p + v*q := by
  let D := u*B + v*A - A*B
  have hd : D + A*B = u*B + v*A := Nat.sub_add_cancel (by omega)
  have he : D * (u*p + v*q) = A*B*(u+v) := by
    apply Nat.add_right_cancel (m := D * (u+v))
    calc
      _ = u * (D*(p+1)) + v * (D*(q+1)) := by ring
      _ = (u*B + v*A) * (u+v) := by rw [show D*(p+1) = _ from hp, show D*(q+1) = _ from hq]; ring
      _ = _ := by rw [← hd]; ring
  constructor
  · apply Nat.eq_of_mul_eq_mul_left hD
    change D * _ = D * _
    rw [he, mul_left_comm, show D*(p+1) = _ from hp, mul_assoc]
  · apply Nat.eq_of_mul_eq_mul_left hD
    change D * _ = D * _
    rw [he, mul_left_comm, show D*(q+1) = _ from hq]
    ring

theorem main : H1 → H2 → OMA.R_Erdos830_erdos_830_parts_i_R1.H2 := by
  intro h1 h2 N
  obtain ⟨C, hC⟩ := h2
  obtain ⟨X,S,hS,hsize⟩ := h1 (C * (N^4 + 1))
  have hcorr := hC X S hS
  by_contra hno
  have small (a b : ℕ) (ha : 0 < a) (hne : a ≠ b)
      (hs : ∑ d ∈ a.divisors, d = a+b)
      (ht : ∑ d ∈ b.divisors, d = a+b) : a < N := by
    rw [Nat.sum_divisors_eq_sum_properDivisors_add_self] at hs ht
    have hab : ∑ d ∈ a.properDivisors, d = b := by omega
    by_contra! h
    apply hno
    refine ⟨a,h,ha,?_,?_⟩
    · rwa [hab]
    · rw [hab]
      omega
  let T := S.filter fun w => w.2.2.1.Prime ∧ w.2.2.2.Prime
  let I := range N
  have sub : T ⊆ I ×ˢ (I ×ˢ (I ×ˢ I)) := by
    rintro ⟨u,v,p,q⟩ hw
    obtain ⟨hs,hp,hq⟩ := mem_filter.mp hw
    obtain ⟨hu,_,hv,_,hd,he,hf,_,_,hup,hvq,hne⟩ := (hS u v p q).mp hs
    obtain ⟨ha,hb⟩ := eliminate hd he hf
    rw [← divisors_mul hup hp] at ha
    rw [← divisors_mul hvq hq] at hb
    have hax := small _ _ (Nat.mul_pos hu hp.pos) hne ha hb
    rw [add_comm (u*p)] at ha hb
    have hbx := small _ _ (Nat.mul_pos hv hq.pos) (Ne.symm hne) hb ha
    simp only [I, mem_product, mem_range]
    exact ⟨lt_of_le_of_lt (Nat.le_mul_of_pos_right _ hp.pos) hax,
      lt_of_le_of_lt (Nat.le_mul_of_pos_right _ hq.pos) hbx,
      lt_of_le_of_lt (Nat.le_mul_of_pos_left _ hu) hax,
      lt_of_le_of_lt (Nat.le_mul_of_pos_left _ hv) hbx⟩
  have ht : T.card ≤ N^4 := by
    apply (card_le_card sub).trans
    simp only [I, card_product, card_range]
    exact le_of_eq (by ring)
  exact (not_lt_of_ge (Nat.mul_le_mul_right S.card
    (Nat.mul_le_mul_left C (Nat.add_le_add_right ht 1)))) (lt_of_lt_of_le hsize hcorr)

end OMA.R_Erdos830_erdos_830_parts_i_R1_H2_R1
