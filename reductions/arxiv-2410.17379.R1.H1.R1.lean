import OMAReductions.R_arxiv_2410_17379_R1
import Mathlib

-- Reduction arxiv-2410.17379.R1.H1.R1 of step arxiv-2410.17379.R1.H1
-- Credit: @magnusbjorklof

namespace OMA.R_arxiv_2410_17379_R1_H1_R1

open scoped NNReal
open Metric

/-- Linear and bilinear estimates imply a zero of a nearly identity
quadratic polynomial. No coefficient from a numerical solver is trusted. -/
theorem chartZero {Y : Type} [NormedAddCommGroup Y] [NormedSpace ℝ Y] [CompleteSpace Y]
    (c : Y) (D : Y →ₗ[ℝ] Y) (Q : Y →ₗ[ℝ] Y →ₗ[ℝ] Y)
    (hc : ‖c‖ ≤ 1 / 2^35) (hd : ∀ u, ‖u - D u‖ ≤ ‖u‖ / 4)
    (hq : ∀ u v, ‖Q u v‖ ≤ 19660800 * ‖u‖ * ‖v‖) :
    ∃ y : Y, c + D y + Q y y = 0 := by
  let T (u : Y) := u - (c + D u + Q u u)
  let s := closedBall (0 : Y) (1 / 2^34)
  have size {u : Y} (hu : u ∈ s) : ‖u‖ ≤ 1 / 2^34 := by
    simpa [s,mem_closedBall,dist_zero_right] using hu
  have lip (u v : Y) (hu : u ∈ s) (hv : v ∈ s) : ‖T u - T v‖ ≤ 1/2 * ‖u-v‖ := by
    have split : T u - T v = ((u-v) - D (u-v)) - Q (u-v) u - Q v (u-v) := by
      simp only [T,map_sub,LinearMap.sub_apply]
      abel
    rw [split]
    have h₁ := mul_le_mul_of_nonneg_left (size hu) (norm_nonneg (u-v))
    have h₂ := mul_le_mul_of_nonneg_left (size hv) (norm_nonneg (u-v))
    refine (norm_sub_le _ _).trans ((add_le_add (norm_sub_le _ _) (hq v (u-v))).trans ?_)
    have b := add_le_add (hd (u-v)) (hq (u-v) u)
    linarith [norm_nonneg (u-v)]
  have z : (0 : Y) ∈ s := mem_closedBall_self (by norm_num)
  have self : Set.MapsTo T s s := by
    intro u hu
    have hzero : T 0 = -c := by simp [T]
    have g := lip u 0 hu z
    rw [sub_zero] at g
    change T u ∈ closedBall (0 : Y) _
    rw [mem_closedBall,dist_zero_right]
    have := norm_add_le (T u - T 0) (T 0)
    rw [sub_add_cancel,hzero,norm_neg] at this
    rw [hzero] at g
    linarith [size hu]
  have con : ContractingWith (1/2 : ℝ≥0) (self.restrict T s s) := by
    refine ⟨by norm_num, LipschitzWith.of_dist_le_mul fun u v => ?_⟩
    change dist (T u.val) (T v.val) ≤ ((1/2 : ℝ≥0) : ℝ) * dist u.val v.val
    simpa only [dist_eq_norm,NNReal.coe_div,NNReal.coe_one,NNReal.coe_ofNat] using
      lip u.val v.val u.property v.property
  obtain ⟨y,_,hy,_⟩ := ContractingWith.exists_fixedPoint' isClosed_closedBall.isComplete
    self con z (edist_ne_top _ _)
  exact ⟨y,sub_eq_self.mp hy⟩

/-
Work in unnormalized coordinates. For d=n+1 the free real coordinates
are the real and imaginary parts of the independent entries of a and b.
The residual has M = n + d + floor(d/2) real rows
    n independent off-origin correlation components,
    d magnitude equations for b and floor(d/2) for a.

For a proposed point x and approximate right inverse R take the affine
slice x+Ry. Its residual has constant, linear and quadratic parts c,D,Q.
The last bound follows from at most 4d signed real products per row,
and row sums of R at most 128, since 4 * 300 * 128^2 = 19660800.
The inequalities below allow redundant conjugate rows to be omitted.
-/
def H1 : Prop :=
  ∀ n : ℕ, 166 ≤ n+1 → n+1 ≤ 300 →
    let Y := Fin (n + (n+1) + (n+1)/2) → ℝ
    ∃ (u v : ZMod (n+1) → ℂ) (A B : Y →ₗ[ℝ] (ZMod (n+1) → ℂ)) (c : Y)
      (D : Y →ₗ[ℝ] Y) (Q : Y →ₗ[ℝ] Y →ₗ[ℝ] Y),
      ‖c‖ ≤ 1 / 2^35 ∧
      (∀ u, ‖u - D u‖ ≤ ‖u‖ / 4) ∧
      (∀ u v, ‖Q u v‖ ≤ 19660800 * ‖u‖ * ‖v‖) ∧
      ∀ y : Y,
        let e := ‖c + D y + Q y y‖
        let a := u + A y
        let b := v + B y
        (∀ j, star (a (-j)) = a j) ∧ a 0 = 0 ∧
        (∀ j, j ≠ 0 → |‖a j‖ ^ 2 - 1| ≤ e) ∧
        (∀ j, |‖b j‖ ^ 2 - 1| ≤ e) ∧
        ∀ j, j ≠ 0 →
          ‖((Matrix.circulant a).mulVec a +
              (Matrix.circulant (fun k ↦ star (b (-k)))).mulVec b) j‖ ≤ 2 * e

/-- Fill in the zero correlation coefficient and scale the raw sequences. -/
def H2 : Prop :=
  ∀ (n : ℕ) (a b : ZMod (n+1) → ℂ),
    (∀ j, star (a (-j)) = a j) → a 0 = 0 →
    (∀ j, j ≠ 0 → ‖a j‖ = 1) → (∀ j, ‖b j‖ = 1) →
    (∀ j, j ≠ 0 →
      ((Matrix.circulant a).mulVec a +
        (Matrix.circulant (fun k ↦ star (b (-k)))).mulVec b) j = 0) →
    ∃ r : ℝ, 0 < r ∧
      (Matrix.circulant (fun j => (r : ℂ) * a j)).mulVec (fun j => (r : ℂ) * a j) +
      (Matrix.circulant (fun j => star ((r : ℂ) * b (-j)))).mulVec
        (fun j => (r : ℂ) * b j) = Pi.single 0 1


lemma unitNorm (z : ℂ) (h : |‖z‖^2 - 1| ≤ 0) : ‖z‖ = 1 := by
  have hh := abs_nonpos_iff.mp h
  nlinarith [norm_nonneg z]

theorem main : H1 → H2 → OMA.R_arxiv_2410_17379_R1.H1 := by
  intro h₁ h₂ n lo hi
  obtain ⟨u,v,A,B,c,D,Q,hc,hd,hq,h⟩ := h₁ n lo hi
  obtain ⟨y,hy⟩ := chartZero c D Q hc hd hq
  have hh := h y
  dsimp only at hh
  rw [hy,norm_zero,mul_zero] at hh
  obtain ⟨ha,h0,hA,hB,he⟩ := hh
  let a := u + A y
  let b := v + B y
  have na (j) (hj : j ≠ 0) : ‖a j‖ = 1 := unitNorm _ (hA j hj)
  have nb (j) : ‖b j‖ = 1 := unitNorm _ (hB j)
  obtain ⟨r,hr,hc'⟩ := h₂ n a b ha h0 na nb (fun j hj => norm_le_zero_iff.mp (he j hj))
  refine ⟨fun j => (r : ℂ) * a j, fun j => (r : ℂ) * b j, r, ?_, ?_, ?_, ?_, hc'⟩
  · intro j
    rw [star_mul, Complex.star_def, Complex.conj_ofReal, mul_comm]
    exact congrArg ((r : ℂ) * ·) (ha j)
  · change (r : ℂ) * (u + A y) 0 = 0
    rw [h0,mul_zero]
  · intro j hj
    rw [norm_mul,na j hj,mul_one,Complex.norm_real,Real.norm_eq_abs,abs_of_pos hr]
  · intro j
    rw [norm_mul,nb j,mul_one,Complex.norm_real,Real.norm_eq_abs,abs_of_pos hr]

end OMA.R_arxiv_2410_17379_R1_H1_R1
