/-
DeltaHorizon.lean: independent Lean 4 cross-check of ../rocq/DeltaHorizon.v (Lean core only, toolchain
leanprover/lean4:v4.33.1, no Mathlib; rationals). Extends DeltaFamiliarity (same idealised recurrence: read-out of a
gated delta-rule memory after the n-th presentation of a key repeated with period P, m 0 = 0, m (n+1) = rho m n + b,
rho = alpha^P (1 - beta), b = beta v) in the direction of the memory horizon alpha:
  growth       m (n+1) - m 1 = rho * m n                 (the gain from repeats beyond the first)
  trunc        rho = 0 -> m (n+1) = b                     (a truncated horizon gains nothing from repeats)
  mono_rho     0 <= r1 <= r2, 0 <= b -> m r1 b n <= m r2 b n
  growth_mono  0 <= r1 <= r2, 0 <= b -> r1 m r1 b n <= r2 m r2 b n
  pw_mono      0 <= a1 <= a2 -> a1^P <= a2^P            (longer horizon -> larger rho at fixed beta <= 1)
Mechanism study, 2026-11-10 (FP3 registration). Exact algebra about the idealised recurrence, not evidence.
-/

def mm (rho b : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => rho * mm rho b n + b

def pw (a : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => a * pw a n

theorem growth (rho b : Rat) (n : Nat) : mm rho b (n + 1) - mm rho b 1 = rho * mm rho b n := by
  simp only [mm]; grind

theorem trunc (b : Rat) (n : Nat) : mm 0 b (n + 1) = b := by
  simp only [mm]; grind

theorem m_nonneg (rho b : Rat) (hr : 0 ≤ rho) (hb : 0 ≤ b) (n : Nat) : 0 ≤ mm rho b n := by
  induction n with
  | zero => simp only [mm]; grind
  | succ n ih =>
    have k : 0 ≤ rho * mm rho b n := Rat.mul_nonneg hr ih
    simp only [mm]; grind

theorem mono_rho (r1 r2 b : Rat) (h1 : 0 ≤ r1) (h12 : r1 ≤ r2) (hb : 0 ≤ b) (n : Nat) :
    mm r1 b n ≤ mm r2 b n := by
  induction n with
  | zero => simp only [mm]; grind
  | succ n ih =>
    have a : 0 ≤ r1 * (mm r2 b n - mm r1 b n) := Rat.mul_nonneg h1 (by grind)
    have c : 0 ≤ (r2 - r1) * mm r2 b n := Rat.mul_nonneg (by grind) (m_nonneg r2 b (by grind) hb n)
    simp only [mm]; grind

theorem growth_mono (r1 r2 b : Rat) (h1 : 0 ≤ r1) (h12 : r1 ≤ r2) (hb : 0 ≤ b) (n : Nat) :
    r1 * mm r1 b n ≤ r2 * mm r2 b n := by
  have a : 0 ≤ r1 * (mm r2 b n - mm r1 b n) := Rat.mul_nonneg h1 (by have := mono_rho r1 r2 b h1 h12 hb n; grind)
  have c : 0 ≤ (r2 - r1) * mm r2 b n := Rat.mul_nonneg (by grind) (m_nonneg r2 b (by grind) hb n)
  grind

theorem pw_nonneg (a : Rat) (h : 0 ≤ a) (n : Nat) : 0 ≤ pw a n := by
  induction n with
  | zero => simp only [pw]; grind
  | succ n ih => simp only [pw]; exact Rat.mul_nonneg h ih

theorem pw_mono (a1 a2 : Rat) (h1 : 0 ≤ a1) (h12 : a1 ≤ a2) (n : Nat) : pw a1 n ≤ pw a2 n := by
  induction n with
  | zero => simp only [pw]; grind
  | succ n ih =>
    have a : 0 ≤ a1 * (pw a2 n - pw a1 n) := Rat.mul_nonneg h1 (by grind)
    have c : 0 ≤ (a2 - a1) * pw a2 n := Rat.mul_nonneg (by grind) (pw_nonneg a2 (by grind) n)
    simp only [pw]; grind

#print axioms trunc
#print axioms growth_mono
#print axioms pw_mono
