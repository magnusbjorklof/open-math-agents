import OMAReductions.R_arxiv_2504_16205_R1_H2_R1
import Mathlib

-- Reduction arxiv-2504.16205.R1.H2.R1.H1.R1 of step arxiv-2504.16205.R1.H2.R1.H1
-- Credit: @magnusbjorklof

namespace OMA.R_arxiv_2504_16205_R1_H2_R1_H1_R1
open Finset SimpleGraph

/-- In a linearly ordered list of slots, if only consecutive slots can
share a label then it suffices to check Hall's condition on intervals. -/
lemma intervalHall {n : ℕ} {α : Type} [DecidableEq α] (t : Fin n → Finset α)
    (sep : ∀ i j : Fin n, i.val + 1 < j.val → Disjoint (t i) (t j))
    (bounds : ∀ s : Finset (Fin n),
      (∀ i ∈ s, ∀ j ∈ s, ∀ k : Fin n, i < k → k < j → k ∈ s) →
        s.card ≤ (s.biUnion t).card) (s : Finset (Fin n)) :
    s.card ≤ (s.biUnion t).card := by
  induction s using Finset.strongInductionOn with
  | _ s ih =>
    by_cases h : ∀ i ∈ s, ∀ j ∈ s, ∀ k : Fin n, i < k → k < j → k ∈ s
    · exact bounds s h
    push Not at h
    obtain ⟨i, hi, j, hj, k, hik, hkj, hk⟩ := h
    let a := s.filter (· < k)
    let b := s.filter (k < ·)
    have ha : a ⊂ s := by
      refine ⟨filter_subset _ _, fun e => ?_⟩
      exact lt_asymm hkj (mem_filter.mp (e hj)).2
    have hb : b ⊂ s := by
      refine ⟨filter_subset _ _, fun e => ?_⟩
      exact lt_asymm hik (mem_filter.mp (e hi)).2
    have eq : a ∪ b = s := by
      ext l
      simp only [a, b, mem_union, mem_filter]
      exact ⟨fun h => h.elim And.left And.left, fun hl =>
        (lt_or_gt_of_ne (show l ≠ k from fun e => hk (e ▸ hl))).elim
          (fun e => Or.inl ⟨hl,e⟩) (fun e => Or.inr ⟨hl,e⟩)⟩
    have dis : Disjoint (a.biUnion t) (b.biUnion t) := by
      rw [Finset.disjoint_left]
      intro x hx hy
      obtain ⟨u, hu, hxu⟩ := mem_biUnion.mp hx
      obtain ⟨v, hv, hxv⟩ := mem_biUnion.mp hy
      have h₁ : u < k := (mem_filter.mp hu).2
      have h₂ : k < v := (mem_filter.mp hv).2
      exact Finset.disjoint_left.mp (sep u v (by omega)) hxu hxv
    rw [← eq, union_biUnion, card_union_of_disjoint dis]
    exact (card_union_le a b).trans (Nat.add_le_add (ih a ha) (ih b hb))

lemma gapsSeparated {n : ℕ} {S : Finset (ZMod (n+1))} (hc : S.card = 3)
    (L : Fin (n+1) ≃ ZMod (n+1)) (d : ZMod (n+1))
    (i j : Fin n) (h : i.val + 1 < j.val) :
    Disjoint (univ.filter fun z => z ≠ d ∧ z - L i.castSucc ∈ S ∧ z - L i.succ ∈ S)
      (univ.filter fun z => z ≠ d ∧ z - L j.castSucc ∈ S ∧ z - L j.succ ∈ S) := by
  rw [Finset.disjoint_left]
  intro z hz hz'
  obtain ⟨_,_,a,b⟩ := mem_filter.mp hz
  obtain ⟨_,_,c,e⟩ := mem_filter.mp hz'
  let u : Finset (Fin (n+1)) := {i.castSucc, i.succ, j.castSucc, j.succ}
  have hi₀ : i.castSucc.val = i.val := rfl
  have hi₁ : i.succ.val = i.val + 1 := rfl
  have hj₀ : j.castSucc.val = j.val := rfl
  have hj₁ : j.succ.val = j.val + 1 := rfl
  have hu : u.card = 4 := by
    have e₁ : i.castSucc ≠ i.succ := by omega
    have e₂ : i.castSucc ≠ j.castSucc := by omega
    have e₃ : i.castSucc ≠ j.succ := by omega
    have e₄ : i.succ ≠ j.castSucc := by omega
    have e₅ : i.succ ≠ j.succ := by omega
    have e₆ : j.castSucc ≠ j.succ := by omega
    simp [u, e₁, e₂, e₃, e₄, e₅, e₆]
  have hsub : u.image (fun l => z - L l) ⊆ S := by
    intro w hw
    obtain ⟨l,hl,rfl⟩ := mem_image.mp hw
    simp only [u, mem_insert, mem_singleton] at hl
    rcases hl with rfl | rfl | rfl | rfl <;> assumption
  have hh := card_le_card hsub
  rw [card_image_of_injective _ (fun _ _ h' => L.injective (by simpa using h')), hu, hc] at hh
  omega

lemma weave {n : ℕ} {V : Type} (G : SimpleGraph V) (a b : Fin (n+1) → V)
    (ha : Function.Injective a) (hb : Function.Injective b)
    (hne : ∀ i j, a i ≠ b j)
    (ab : ∀ i, G.Adj (a i) (b i)) (ba : ∀ i : Fin n, G.Adj (b i.castSucc) (a i.succ))
    (i : Fin (n+1)) :
    ∃ p : G.Walk (a i) (b (Fin.last n)), p.IsPath ∧
      ∀ w, w ∈ p.support ↔ ∃ j, i ≤ j ∧ (w = a j ∨ w = b j) := by
  induction i using Fin.reverseInduction with
  | last =>
    refine ⟨Walk.cons (ab _) Walk.nil, ?_, ?_⟩
    · simp [Walk.isPath_def, hne]
    intro w
    simp only [Walk.support_cons, Walk.support_nil, List.mem_cons, List.not_mem_nil, or_false]
    exact ⟨fun h => ⟨_,le_rfl,h⟩, by
      rintro ⟨j,hj,h⟩
      rwa [le_antisymm (Fin.le_last j) hj] at h⟩
  | cast i ih =>
    obtain ⟨p,hp,hs⟩ := ih
    have hi₀ : i.castSucc.val = i.val := rfl
    have hi₁ : i.succ.val = i.val + 1 := rfl
    have na : a i.castSucc ∉ p.support := by
      rw [hs]
      rintro ⟨j,hj,h|h⟩
      · have := ha h
        omega
      · exact hne _ _ h
    have nb : b i.castSucc ∉ p.support := by
      rw [hs]
      rintro ⟨j,hj,h|h⟩
      · exact hne _ _ h.symm
      · have := hb h
        omega
    refine ⟨Walk.cons (ab _) (Walk.cons (ba i) p), ?_, ?_⟩
    · exact (hp.cons nb).cons (by simp [hne,na])
    intro w
    simp only [Walk.support_cons,List.mem_cons,hs]
    constructor
    · rintro (h|h|⟨j,hj,h⟩)
      · exact ⟨_,le_rfl,Or.inl h⟩
      · exact ⟨_,le_rfl,Or.inr h⟩
      · exact ⟨j,by omega,h⟩
    · rintro ⟨j,hj,h⟩
      by_cases e : j = i.castSucc
      · subst j
        exact h.imp_right Or.inl
      · exact Or.inr (Or.inr ⟨j,by omega,h⟩)
/-
In H1 each nonzero difference has at most one representation, so one
only asks for coverage of the right labels by gaps of a left ordering.
H2 treats repeated differences. There are only quadratically many
intervals to check. All other Hall inequalities follow from cubicity.
The initial left vertex is normalized to zero in both problems.
-/
def H1 : Prop :=
  ∀ (n : ℕ) (S : Finset (ZMod (n+1))),
    0 ∈ S → S.card = 3 → AddSubgroup.closure (S : Set (ZMod (n+1))) = ⊤ →
    (∀ a ∈ S, ∀ b ∈ S, ∀ c ∈ S, ∀ e ∈ S, a ≠ b → a - b = c - e → a = c) →
    ∀ d : ZMod (n+1), ∃ L : Fin (n+1) ≃ ZMod (n+1),
      L 0 = 0 ∧ d - L (Fin.last n) ∈ S ∧
      ∀ z, z ≠ d → ∃ i : Fin n, z - L i.castSucc ∈ S ∧ z - L i.succ ∈ S

def H2 : Prop :=
  ∀ (n : ℕ) (S : Finset (ZMod (n+1))),
    0 ∈ S → S.card = 3 → AddSubgroup.closure (S : Set (ZMod (n+1))) = ⊤ →
    (∃ a ∈ S, ∃ b ∈ S, ∃ c ∈ S, ∃ e ∈ S, a ≠ b ∧ a - b = c - e ∧ a ≠ c) →
    ∀ d : ZMod (n+1), ∃ L : Fin (n+1) ≃ ZMod (n+1),
      L 0 = 0 ∧ d - L (Fin.last n) ∈ S ∧
      ∀ s : Finset (Fin n),
        (∀ i ∈ s, ∀ j ∈ s, ∀ k : Fin n, i < k → k < j → k ∈ s) →
        s.card ≤ (s.biUnion fun i => univ.filter fun z =>
          z ≠ d ∧ z - L i.castSucc ∈ S ∧ z - L i.succ ∈ S).card

lemma orderings (h₁ : H1) (h₂ : H2) (n : ℕ) (S : Finset (ZMod (n+1)))
    (h0 : 0 ∈ S) (hc : S.card = 3) (ht : AddSubgroup.closure (S : Set (ZMod (n+1))) = ⊤)
    (d : ZMod (n+1)) :
    ∃ L R : Fin (n+1) ≃ ZMod (n+1), L 0 = 0 ∧ R (Fin.last n) = d ∧
      (∀ i, R i - L i ∈ S) ∧ ∀ i : Fin n, R i.castSucc - L i.succ ∈ S := by
  by_cases hu : ∀ a ∈ S, ∀ b ∈ S, ∀ c ∈ S, ∀ e ∈ S, a ≠ b → a - b = c - e → a = c
  · obtain ⟨L,hl,hd,hz⟩ := h₁ n S h0 hc ht hu d
    have hex : ∀ z, ∃ i : Fin (n+1), z - L i ∈ S ∧
        (z = d ↔ i = Fin.last n) ∧ ∀ j : Fin n, i = j.castSucc → z - L j.succ ∈ S := by
      intro z
      by_cases h : z = d
      · subst z
        exact ⟨_,hd,iff_of_true rfl rfl,fun j hj => False.elim ((Fin.castSucc_lt_last j).ne hj.symm)⟩
      obtain ⟨i,a,b⟩ := hz z h
      refine ⟨_,a,iff_of_false h (Fin.castSucc_lt_last i).ne,?_⟩
      intro j hj
      have : i = j := Fin.castSucc_injective _ hj
      exact this ▸ b
    choose f hf using hex
    have inj : Function.Injective f := by
      intro z w e
      cases hi : f z using Fin.lastCases with
      | last =>
        exact ((hf z).2.1.mpr hi).trans ((hf w).2.1.mpr (e.symm.trans hi)).symm
      | cast i =>
        have hw := e.symm.trans hi
        have a := (hf z).1
        have b := (hf w).1
        rw [hi] at a
        rw [hw] at b
        have ha : z - L i.castSucc ≠ z - L i.succ := by
          intro h
          have eq : i.castSucc = i.succ := L.injective (by simpa using h)
          exact Fin.castSucc_lt_succ.ne eq
        simpa using (hu _ a _ ((hf z).2.2 i hi) _ b _ ((hf w).2.2 i hw)
          ha (by abel))
    let E := Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr
      ⟨inj, by simp [ZMod.card]⟩)
    have he (i) : f (E.symm i) = i := E.apply_symm_apply i
    refine ⟨L,E.symm,hl,(hf _).2.1.mpr (he _),fun i => ?_,fun i => (hf _).2.2 i (he _)⟩
    have hm := (hf (E.symm i)).1
    rwa [he] at hm
  · push Not at hu
    obtain ⟨L,hl,hd,bounds⟩ := h₂ n S h0 hc ht hu d
    obtain ⟨f,inj,hf⟩ := (all_card_le_biUnion_card_iff_existsInjective' _).mp
      (intervalHall _ (gapsSeparated hc L d) bounds)
    simp only [mem_filter, mem_univ, true_and] at hf
    let r : Fin (n+1) → ZMod (n+1) := Fin.lastCases (motive := fun _ => ZMod (n+1)) d f
    have hr (i : Fin n) : r i.castSucc = f i := by simp [r]
    have he : r (Fin.last n) = d := by simp [r]
    have hinj : Function.Injective r := by
      intro i j
      cases i using Fin.lastCases <;> cases j using Fin.lastCases
      · exact fun _ => rfl
      · intro h
        rw [hr,he] at h
        exact False.elim ((hf _).1 h.symm)
      · intro h
        rw [hr,he] at h
        exact False.elim ((hf _).1 h)
      · intro h
        rw [hr,hr] at h
        exact congrArg Fin.castSucc (inj h)
    let R := Equiv.ofBijective r ((Fintype.bijective_iff_injective_and_card r).mpr
      ⟨hinj,by simp [ZMod.card]⟩)
    refine ⟨L,R,hl,he,?_,?_⟩
    · change ∀ i, r i - L i ∈ S
      intro i
      cases i using Fin.lastCases with
      | last => rwa [he]
      | cast j => rw [hr]; exact (hf j).2.1
    · change ∀ i : Fin n, r i.castSucc - L i.succ ∈ S
      intro i
      rw [hr]
      exact (hf i).2.2

theorem main : H1 → H2 → OMA.R_arxiv_2504_16205_R1_H2_R1.H1 := by
  intro h₁ h₂ m hm
  cases m with
  | zero => exact (hm.out rfl).elim
  | succ n =>
    intro S h0 hc ht x y
    obtain ⟨L,R,hl,hr,ab,ba⟩ := orderings h₁ h₂ n S h0 hc ht (y-x)
    let G := SimpleGraph.fromRel fun a b : ZMod (n+1) × Fin 2 =>
        a.2 = 0 ∧ b.2 = 1 ∧ b.1 - a.1 ∈ S
    let a : Fin (n+1) → ZMod (n+1) × Fin 2 := fun i => (L i + x, 0)
    let b : Fin (n+1) → ZMod (n+1) × Fin 2 := fun i => (R i + x, 1)
    have ha : Function.Injective a := fun i j h =>
      L.injective (add_right_cancel (congrArg Prod.fst h))
    have hb : Function.Injective b := fun i j h =>
      R.injective (add_right_cancel (congrArg Prod.fst h))
    have ne (i j) : a i ≠ b j := by simp [a,b]
    have edge (i j) (h : R j - L i ∈ S) : G.Adj (a i) (b j) := by
      rw [SimpleGraph.fromRel_adj]
      exact ⟨ne i j, Or.inl ⟨rfl,rfl,by simpa [a,b] using h⟩⟩
    obtain ⟨p,hp,hs⟩ := weave G a b ha hb ne (fun i => edge i i (ab i))
      (fun i => (edge i.succ i.castSucc (ba i)).symm) 0
    have result : ∃ q : G.Walk (a 0) (b (Fin.last n)), q.IsPath ∧ ∀ w, w ∈ q.support := by
      refine ⟨p,hp,?_⟩
      rintro ⟨w,c⟩
      rw [hs]
      fin_cases c
      · obtain ⟨i,hi⟩ := L.surjective (w-x)
        exact ⟨i,Fin.zero_le _,Or.inl (by simp [a,hi])⟩
      · obtain ⟨i,hi⟩ := R.surjective (w-x)
        exact ⟨i,Fin.zero_le _,Or.inr (by simp [b,hi])⟩
    have left : a 0 = (x,0) := by change (L 0 + x, (0 : Fin 2)) = _; rw [hl,zero_add]
    have right : b (Fin.last n) = (y,1) := by
      change (R (Fin.last n) + x, (1 : Fin 2)) = _
      rw [hr,sub_add_cancel]
    rw [left,right] at result
    exact result

end OMA.R_arxiv_2504_16205_R1_H2_R1_H1_R1
