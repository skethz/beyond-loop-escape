/-
DeltaFamiliarity.lean: independent Lean 4 cross-check of the algebra in ../rocq/DeltaFamiliarity.v (Lean core only,
toolchain leanprover/lean4:v4.33.1, no Mathlib; rationals).
The read-out of a gated delta-rule memory after the n-th presentation of a repeated key: m 0 = 0, m (n+1) = rho m n + b.
  present_step  α (s - β s · 1) + β v · 1 = α (1 - β) s + β v          (unit-key algebra of one delta-rule step)
  closed        (1 - rho) m n = b (1 - rho^n)
  incr          m (n+2) - m (n+1) = rho (m (n+1) - m n)              (increments shrink by rho per repeat)
  m_nonneg      0 ≤ rho → 0 ≤ b → 0 ≤ m n
  mono          0 ≤ rho → 0 ≤ b → m n ≤ m (n+1)
  bounded_mul   0 ≤ rho → 0 ≤ b → (1 - rho) m n ≤ b        (saturation)
  bounded_div   0 ≤ rho < 1 → 0 ≤ b → m n ≤ b / (1 - rho)  (the divided form stated in Rocq; added 2026-11-10)
Mechanism study, 2026-11-09 (T54 theory note; round4 §6ax).
-/

def mm (rho b : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => rho * mm rho b n + b

def pw (rho : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => rho * pw rho n

theorem present_step (α β s v : Rat) : α * (s - β * s * 1) + β * v * 1 = α * (1 - β) * s + β * v := by grind

theorem closed (rho b : Rat) (n : Nat) : (1 - rho) * mm rho b n = b * (1 - pw rho n) := by
  induction n with
  | zero => simp only [mm, pw]; grind
  | succ n ih =>
    have e : (1 - rho) * mm rho b (n + 1) = rho * ((1 - rho) * mm rho b n) + (1 - rho) * b := by
      simp only [mm]; grind
    rw [e, ih]; simp only [pw]; grind

theorem incr (rho b : Rat) (n : Nat) : mm rho b (n + 2) - mm rho b (n + 1) = rho * (mm rho b (n + 1) - mm rho b n) := by
  simp only [mm]; grind

theorem m_nonneg (rho b : Rat) (hr : 0 ≤ rho) (hb : 0 ≤ b) (n : Nat) : 0 ≤ mm rho b n := by
  induction n with
  | zero => simp only [mm]; grind
  | succ n ih =>
    have k : 0 ≤ rho * mm rho b n := Rat.mul_nonneg hr ih
    simp only [mm]; grind

theorem mono (rho b : Rat) (hr : 0 ≤ rho) (hb : 0 ≤ b) (n : Nat) : mm rho b n ≤ mm rho b (n + 1) := by
  induction n with
  | zero => simp only [mm]; grind
  | succ n ih =>
    have e := incr rho b n
    have k : 0 ≤ rho * (mm rho b (n + 1) - mm rho b n) := Rat.mul_nonneg hr (by grind)
    grind

theorem pw_nonneg (rho : Rat) (hr : 0 ≤ rho) (n : Nat) : 0 ≤ pw rho n := by
  induction n with
  | zero => simp only [pw]; grind
  | succ n ih => simp only [pw]; exact Rat.mul_nonneg hr ih

theorem bounded_mul (rho b : Rat) (hr : 0 ≤ rho) (hb : 0 ≤ b) (n : Nat) : (1 - rho) * mm rho b n ≤ b := by
  rw [closed]
  have k : 0 ≤ b * pw rho n := Rat.mul_nonneg hb (pw_nonneg rho hr n)
  grind

theorem bounded_div (rho b : Rat) (hr : 0 ≤ rho) (hr1 : rho < 1) (hb : 0 ≤ b) (n : Nat) :
    mm rho b n ≤ b / (1 - rho) := by
  have k := bounded_mul rho b hr hb n
  have hp : 0 < 1 - rho := by grind
  have hne : 1 - rho ≠ 0 := by grind
  apply Classical.byContradiction
  intro hc
  have hlt : b / (1 - rho) < mm rho b n := by grind
  have m := Rat.mul_lt_mul_of_pos_left hlt hp
  have e : (1 - rho) * (b / (1 - rho)) = b := by grind
  grind

#print axioms bounded_mul
#print axioms bounded_div
