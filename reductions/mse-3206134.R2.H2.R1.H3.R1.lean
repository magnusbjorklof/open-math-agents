import OMAReductions.R_mse_3206134_R2_H2_R1

-- Reduction mse-3206134.R2.H2.R1.H3.R1 of step mse-3206134.R2.H2.R1.H3
-- Credit: @magnusbjorklof

namespace OMA.R_mse_3206134_R2_H2_R1_H3_R1

open Finset OMA.S_mse_3206134

/- Read the k most significant digits as a reversed decimal block.
   For a palindrome this equals the residue modulo 10^k. In particular,
   a progression hitting multiples of p in every block of p terms forces
   the reversed leading block of size k to be divisible by p^k. -/

def H1 : Prop := ∀ n a d : ℕ, 40 < n → 0 < a → 0 < d →
    4*a ≤ ((n-1)*d-1)^2 → 2 ∣ d → ¬ 2 ∣ a → ¬ 5 ∣ d →
    let v := ∏ i ∈ range n, (a + i*d)
    (∀ k : ℕ, 5*k ≤ n → 5^k ∣ Nat.ofDigits 10 ((Nat.digits 10 v).reverse.take k)) →
    ¬ IsPalindrome v

def H2 : Prop := ∀ n a d : ℕ, 40 < n → 0 < a → 0 < d →
    4*a ≤ ((n-1)*d-1)^2 → 5 ∣ d → ¬ 5 ∣ a → ¬ 2 ∣ d →
    let v := ∏ i ∈ range n, (a + i*d)
    (∀ k : ℕ, 2*k ≤ n → 2^k ∣ Nat.ofDigits 10 ((Nat.digits 10 v).reverse.take k)) →
    ¬ IsPalindrome v

def H3 : Prop := ∀ n a d : ℕ, 40 < n → 0 < a → 0 < d →
    4*a ≤ ((n-1)*d-1)^2 → 10 ∣ d → ¬ 10 ∣ a →
    let v := ∏ i ∈ range n, (a + i*d)
    (∀ k : ℕ, 10^k ∣ d →
      Nat.ofDigits 10 ((Nat.digits 10 v).reverse.take k) = a^n % 10^k) →
    ¬ IsPalindrome v

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/12f5b7803cb7fb942222798548b6bb17a4381f46/reductions/mse-3206134.R1.lean#L22-L32 (via LTS Wiki)
private theorem not_palindrome_of_ten_dvd {m : ℕ} (hm : 0 < m) (hd : 10 ∣ m) :
    ¬ IsPalindrome m := by
  intro hpal
  have hdigits : Nat.digits 10 m = 0 :: Nat.digits 10 (m / 10) := by
    rw [Nat.digits_eq_cons_digits_div (by decide) hm.ne', Nat.mod_eq_zero_of_dvd hd]
  have heq : (Nat.digits 10 m).getLast? = some 0 := by
    rw [← hpal, hdigits]
    simp
  have hne : Nat.digits 10 m ≠ [] := Nat.digits_ne_nil_iff_ne_zero.mpr hm.ne'
  rw [List.getLast?_eq_some_getLast hne, Option.some.injEq] at heq
  exact Nat.getLast_digit_ne_zero 10 hm.ne' heq

theorem block_power {p d : ℕ} (hp : p.Prime) (hd : ¬ p ∣ d)
    (k n a : ℕ) (h : p*k ≤ n) : p^k ∣ ∏ i ∈ range n, (a + i*d) := by
  induction k generalizing n a with
  | zero => simp
  | succ k ih =>
    rw [Nat.mul_succ] at h
    obtain ⟨i, hi, he⟩ := Nat.exists_mul_mod_eq_of_coprime (p - a%p)
      (hp.coprime_iff_not_dvd.mpr hd).symm hp.ne_zero
    have hit : p ∣ a + i*d := by
      apply Nat.dvd_of_mod_eq_zero
      rw [Nat.add_mod, Nat.mul_comm i, he, Nat.add_mod_mod, Nat.add_sub_of_le
        (Nat.mod_lt a hp.pos).le, Nat.mod_self]
    have split : n = p + (n-p) := by omega
    rw [split, prod_range_add, pow_succ']
    refine mul_dvd_mul (hit.trans (dvd_prod_of_mem _ (mem_range.mpr hi))) ?_
    have tail := ih (n-p) (a+p*d) (by omega)
    simpa only [add_mul, ← add_assoc] using tail

private theorem leading {v : ℕ} (pal : IsPalindrome v) (k : ℕ) :
    Nat.ofDigits 10 ((Nat.digits 10 v).reverse.take k) = v % 10^k := by
  rw [show (Nat.digits 10 v).reverse = Nat.digits 10 v from pal,
    Nat.self_mod_pow_eq_ofDigits_take k v (by decide : 2 ≤ 10)]

theorem main : H1 → H2 → H3 → OMA.R_mse_3206134_R2_H2_R1.H3 := by
  intro h1 h2 h3 n d hn hd a ha hb pal
  let v := ∏ i ∈ range n, (a + i*d)
  have pos : 0 < v := Finset.prod_pos fun i _ => by omega
  have first : a ∣ v := by
    simpa only [zero_mul, add_zero] using
      (dvd_prod_of_mem (fun i => a + i*d) (mem_range.mpr (show 0 < n by omega)))
  have avoid : ¬ 10 ∣ v := fun h => not_palindrome_of_ten_dvd pos h pal
  have both (e : 2 ∣ v) (f : 5 ∣ v) : False :=
    avoid ((show Nat.Coprime 2 5 by decide).mul_dvd_of_dvd_of_dvd e f)
  by_cases de : 2 ∣ d
  · by_cases df : 5 ∣ d
    · refine h3 n a d hn ha hd hb (by omega) (fun h => avoid (h.trans first)) ?_ pal
      intro k hk
      rw [leading pal]
      suffices eq : ∀ l : ℕ, (∏ i ∈ range l, (a + i*d)) % 10^k = a^l % 10^k from eq n
      intro l
      induction l with
      | zero => simp
      | succ l ih =>
        rw [prod_range_succ, Nat.mul_mod, ih, Nat.add_mod,
          Nat.mod_eq_zero_of_dvd (hk.trans (dvd_mul_left d l)), add_zero, Nat.mod_mod,
          ← Nat.mul_mod, pow_succ]
    · have f : 5 ∣ v := by simpa using block_power (by decide : Nat.Prime 5) df 1 n a (by omega)
      refine h1 n a d hn ha hd hb de (fun e => both (e.trans first) f) df ?_ pal
      intro k hk
      rw [leading pal]
      exact (Nat.dvd_mod_iff (pow_dvd_pow_of_dvd (by decide : 5 ∣ 10) k)).mpr
        (block_power (by decide) df k n a hk)
  · have e : 2 ∣ v := by simpa using block_power Nat.prime_two de 1 n a (by omega)
    by_cases df : 5 ∣ d
    · refine h2 n a d hn ha hd hb df (fun f => both e (f.trans first)) de ?_ pal
      intro k hk
      rw [leading pal]
      exact (Nat.dvd_mod_iff (pow_dvd_pow_of_dvd (by decide : 2 ∣ 10) k)).mpr
        (block_power Nat.prime_two de k n a hk)
    · apply both e
      simpa using block_power (by decide : Nat.Prime 5) df 1 n a (by omega)

end OMA.R_mse_3206134_R2_H2_R1_H3_R1
