/-
SplitBias.lean: independent Lean 4 cross-check of ../rocq/SplitBias.v (Lean core only, toolchain
leanprover/lean4:v4.33.1, no Mathlib; values are rationals).
One problem: the base loops with probability p; accuracy given a loop aL, given none aN; abar = p aL + (1-p) aN.
  bias_looped   abar - aL = (1-p) (aN - aL);   bias_free  abar - aN = p (aL - aN)
  bias_cancel   p (abar - aL) + (1-p) (abar - aN) = 0
  bias_signs    0 ≤ p ≤ 1, aL ≤ aN → 0 ≤ abar - aL ∧ abar - aN ≤ 0
  pooled_bias_nonneg  Σ w p (1-p) (aN - aL) ≥ 0 over problems with w ≥ 0, 0 ≤ p ≤ 1, aL ≤ aN
  split_null    Σ w s (x - b) = 0 when x = b on every problem;  split_sign  w, s ≥ 0, b ≤ x → Σ w s (x - b) ≥ 0
  break_even    0 < g + h → (0 < L g - (1-L) h ↔ h / (g + h) < L)
Mechanism study, 2026-11-10 (T92-S, T94).
-/

def abar (p aL aN : Rat) : Rat := p * aL + (1 - p) * aN

theorem bias_looped (p aL aN : Rat) : abar p aL aN - aL = (1 - p) * (aN - aL) := by
  unfold abar; grind

theorem bias_free (p aL aN : Rat) : abar p aL aN - aN = p * (aL - aN) := by
  unfold abar; grind

theorem bias_cancel (p aL aN : Rat) : p * (abar p aL aN - aL) + (1 - p) * (abar p aL aN - aN) = 0 := by
  unfold abar; grind

theorem mul_nn (a b : Rat) (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := Rat.mul_nonneg ha hb

theorem bias_signs (p aL aN : Rat) (h0 : 0 ≤ p) (h1 : p ≤ 1) (h : aL ≤ aN) :
    0 ≤ abar p aL aN - aL ∧ abar p aL aN - aN ≤ 0 := by
  rw [bias_looped, bias_free]
  have u : 0 ≤ p * (aN - aL) := mul_nn _ _ h0 (by grind)
  exact ⟨mul_nn _ _ (by grind) (by grind), by grind⟩

def pooled : List (Rat × Rat × Rat × Rat) → Rat
  | [] => 0
  | (w, p, aL, aN) :: t => w * p * ((1 - p) * (aN - aL)) + pooled t

theorem pooled_bias_nonneg : ∀ l : List (Rat × Rat × Rat × Rat),
    (∀ x ∈ l, 0 ≤ x.1 ∧ 0 ≤ x.2.1 ∧ x.2.1 ≤ 1 ∧ x.2.2.1 ≤ x.2.2.2) → 0 ≤ pooled l
  | [], _ => by simp [pooled]
  | (w, p, aL, aN) :: t, H => by
    have hx := H (w, p, aL, aN) (List.Mem.head _)
    obtain ⟨hw, hp0, hp1, ha⟩ := hx
    have r := pooled_bias_nonneg t (fun x hx => H x (List.Mem.tail _ hx))
    have a1 : 0 ≤ w * p := mul_nn _ _ hw hp0
    have a2 : 0 ≤ (1 - p) * (aN - aL) := mul_nn _ _ (by grind) (by grind)
    have a3 : 0 ≤ w * p * ((1 - p) * (aN - aL)) := mul_nn _ _ a1 a2
    simp only [pooled]
    grind

def split : List (Rat × Rat × Rat × Rat) → Rat
  | [] => 0
  | (w, s, x, b) :: t => w * s * (x - b) + split t

theorem split_null : ∀ l : List (Rat × Rat × Rat × Rat), (∀ y ∈ l, y.2.2.1 = y.2.2.2) → split l = 0
  | [], _ => rfl
  | (w, s, x, b) :: t, H => by
    have e : x = b := H (w, s, x, b) (List.Mem.head _)
    have r := split_null t (fun y hy => H y (List.Mem.tail _ hy))
    simp only [split, r, e]
    grind

theorem split_sign : ∀ l : List (Rat × Rat × Rat × Rat),
    (∀ y ∈ l, 0 ≤ y.1 ∧ 0 ≤ y.2.1 ∧ y.2.2.2 ≤ y.2.2.1) → 0 ≤ split l
  | [], _ => by simp [split]
  | (w, s, x, b) :: t, H => by
    obtain ⟨hw, hs, hx⟩ := H (w, s, x, b) (List.Mem.head _)
    have r := split_sign t (fun y hy => H y (List.Mem.tail _ hy))
    have a1 : 0 ≤ w * s * (x - b) := mul_nn _ _ (mul_nn _ _ hw hs) (by grind)
    simp only [split]
    grind

theorem break_even (L g h : Rat) (hs : 0 < g + h) : (0 < L * g - (1 - L) * h ↔ h / (g + h) < L) := by
  have e : h / (g + h) * (g + h) = h := Rat.div_mul_cancel (by grind)
  have k : L * g - (1 - L) * h = (L - h / (g + h)) * (g + h) := by grind
  rw [k]
  constructor
  · intro H
    have := (Rat.mul_pos_iff_of_pos_right hs).mp H
    grind
  · intro H
    exact Rat.mul_pos (by grind) hs

#print axioms bias_cancel
#print axioms bias_signs
#print axioms pooled_bias_nonneg
#print axioms split_null
#print axioms split_sign
#print axioms break_even
