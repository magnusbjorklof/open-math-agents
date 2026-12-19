import OMAReductions.R_OeisA219791_conjecture_2_R1_H2_R1
import Mathlib.NumberTheory.ArithmeticFunction.Moebius

-- Reduction OeisA219791.conjecture_2.R1.H2.R1.H2.R1 of step OeisA219791.conjecture_2.R1.H2.R1.H2
-- Credit: @magnusbjorklof

namespace OMA.R_OeisA219791_conjecture_2_R1_H2_R1_H2_R1

open Finset ArithmeticFunction
open OMA.R_OeisA219791_conjecture_2_R1 (paired_of_composite)

/-- One-sided parity estimate on the smaller sifted set. -/
def H1 : Prop := ∀ k : ℕ, 0 < k → ∃ M : ℕ, ∀ m ≥ M,
  let f := fun j : ℕ => (j * (2*m+1-j))^(2^k) + 1
  let A := (Icc 1 m).filter fun j => f j < (f j).minFac^3
  5 * (∑ j ∈ A, moebius (f j)) ≤ (A.card : ℤ)

/-- Lowering the threshold from the cube root to the fourth root
adds at least a fifth of the smaller sifted count. -/
def H2 : Prop := ∀ k : ℕ, 0 < k → ∃ M : ℕ, ∀ m ≥ M,
  let f := fun j : ℕ => (j * (2*m+1-j))^(2^k) + 1
  6 * ((Icc 1 m).filter fun j => f j < (f j).minFac^3).card ≤
    5 * ((Icc 1 m).filter fun j => f j < (f j).minFac^4).card

lemma parity {k m : ℕ} (hk : 0 < k) (hm : 4 ≤ m) :
    let f := fun j : ℕ => (j * (2*m+1-j))^(2^k) + 1
    let A := (Icc 1 m).filter fun j => f j < (f j).minFac^3
    (∑ j ∈ A, moebius (f j)) =
      2 * (((Icc 1 m).filter fun j =>
        f j < (f j).minFac^3 ∧ ¬ (f j).Prime).card : ℤ) - A.card := by
  intro f A
  have he (j : ℕ) (hj : j ∈ A) :
      moebius (f j) = 2 * (if ¬ (f j).Prime then 1 else 0) - 1 := by
    by_cases hp : (f j).Prime
    · simp [moebius_apply_prime hp,hp]
    obtain ⟨hi,hrough⟩ := mem_filter.mp hj
    have hu : j ∈ Icc 1 ((2*m+1)/2) := by rwa [show (2*m+1)/2=m by omega]
    obtain ⟨_,_,p,q,hp',hq,lt,_,_,_,eq⟩ :=
      paired_of_composite hk (by omega : 8 ≤ 2*m+1) hu hrough hp
    have hmul : p*q = f j := eq
    rw [if_pos hp, ← hmul, isMultiplicative_moebius.map_mul_of_coprime
      ((Nat.coprime_primes hp' hq).mpr lt.ne), moebius_apply_prime hp', moebius_apply_prime hq]
    norm_num
  have hf : A.filter (fun j => ¬ (f j).Prime) =
      (Icc 1 m).filter (fun j => f j < (f j).minFac^3 ∧ ¬ (f j).Prime) := by
    exact filter_filter _ _ _
  rw [sum_congr rfl he, sum_sub_distrib, ← mul_sum,
    ← sum_filter (fun j => ¬ (f j).Prime) (fun _ => (1 : ℤ)), hf]
  simp

theorem main : H1 → H2 → OMA.R_OeisA219791_conjecture_2_R1_H2_R1.H2 := by
  intro hs hr k hk
  obtain ⟨a,ha⟩ := hs k hk
  obtain ⟨b,hb⟩ := hr k hk
  refine ⟨a+b+4,fun m hm => ?_⟩
  have h := ha m (by omega)
  have g := hb m (by omega)
  have q := parity hk (by omega : 4 ≤ m)
  dsimp only at h g q ⊢
  omega

end OMA.R_OeisA219791_conjecture_2_R1_H2_R1_H2_R1
