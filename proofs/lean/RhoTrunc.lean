/-
RhoTrunc.lean: independent Lean 4 cross-check of ../rocq/RhoTrunc.v (Lean core only, toolchain
leanprover/lean4:v4.33.1, no Mathlib). Truncation and the repeat gain rho = alpha^P (1 - beta) of the idealised
recurrence. Over any linearly ordered field R (ℝ is one); rho_small also assumes exp : R → R with exp(a+b) = exp a exp b
and exp 0 = 1, which the real exp satisfies.
  pw_comm       (a^c)^P = (a^P)^c
  rho_trunc_le  0 <= a <= 1, 0 <= b <= 1, 1 <= c -> (a^c)^P (1 - b) <= a^P (1 - b)
  rho_small     0 <= a <= exp(-1), 0 <= b <= 1 -> a^P (1 - b) <= exp(-P)      (exp(-P) written exp(rep (-1) P))
  edit_not_power  0 < a, 0 < b < 1, 2 <= c -> (a (1 - b))^c < a^c (1 - b)
                  (the edit a -> a^c maps a presented key's retention a(1-b) to a^c(1-b), not to (a(1-b))^c)
  edit_not_power_half  a = b = 1/2, c = 2 over Rat: (a(1-b))^c = 1/16 and a^c(1-b) = 1/8
(rho_trunc_le does not use 0 <= b and rho_small does not use b <= 1; both are kept to match the Rocq statements.)
Mechanism study, 2026-11-10 (paper appendix A). Exact mathematics, not evidence.
-/

set_option linter.unusedSectionVars false

section
variable {R : Type} [Lean.Grind.Field R] [LE R] [LT R] [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R]
  [Std.LawfulOrderLT R]

def pw (a : R) : Nat → R
  | 0 => 1
  | n + 1 => a * pw a n

def rep (x : R) : Nat → R
  | 0 => 0
  | n + 1 => x + rep x n

theorem pw_add (a : R) (m n : Nat) : pw a (m + n) = pw a m * pw a n := by
  induction m with
  | zero => simp only [Nat.zero_add, pw]; grind
  | succ m ih => rw [Nat.succ_add]; simp only [pw, ih]; grind

theorem pw_mul (a : R) (c P : Nat) : pw (pw a c) P = pw a (c * P) := by
  induction P with
  | zero => simp only [pw, Nat.mul_zero]
  | succ P ih =>
    have e1 : pw (pw a c) (P + 1) = pw a c * pw (pw a c) P := rfl
    have e2 : c * (P + 1) = c * P + c := by rw [Nat.mul_add, Nat.mul_one]
    rw [e1, ih, e2, pw_add]; grind

theorem pw_comm (a : R) (c P : Nat) : pw (pw a c) P = pw (pw a P) c := by
  rw [pw_mul, pw_mul, Nat.mul_comm]

theorem pw_nonneg (a : R) (h : 0 ≤ a) (n : Nat) : 0 ≤ pw a n := by
  induction n with
  | zero => simp only [pw]; grind
  | succ n ih => simp only [pw]; exact Lean.Grind.OrderedRing.mul_nonneg h ih

theorem pw_mono (a1 a2 : R) (h1 : 0 ≤ a1) (h12 : a1 ≤ a2) (n : Nat) : pw a1 n ≤ pw a2 n := by
  induction n with
  | zero => simp only [pw]; grind
  | succ n ih =>
    have a : 0 ≤ a1 * (pw a2 n - pw a1 n) := Lean.Grind.OrderedRing.mul_nonneg h1 (by grind)
    have c : 0 ≤ (a2 - a1) * pw a2 n := Lean.Grind.OrderedRing.mul_nonneg (by grind) (pw_nonneg a2 (by grind) n)
    simp only [pw]; grind

theorem pw_one (n : Nat) : pw (1 : R) n = 1 := by
  induction n with
  | zero => simp only [pw]
  | succ n ih => simp only [pw, ih]; grind

theorem pw_le_one (a : R) (h0 : 0 ≤ a) (h1 : a ≤ 1) (n : Nat) : pw a n ≤ 1 := by
  have k := pw_mono a 1 h0 h1 n
  rw [pw_one] at k; exact k

theorem pw_le_self (x : R) (h0 : 0 ≤ x) (h1 : x ≤ 1) (c : Nat) (hc : 1 ≤ c) : pw x c ≤ x := by
  obtain ⟨d, rfl⟩ : ∃ d, c = d + 1 := ⟨c - 1, by omega⟩
  have k := Lean.Grind.OrderedRing.mul_le_mul_of_nonneg_left (pw_le_one x h0 h1 d) h0
  simp only [pw]; grind

theorem rho_trunc_le (a b : R) (c P : Nat) (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (_hb0 : 0 ≤ b) (hb1 : b ≤ 1) (hc : 1 ≤ c) :
    pw (pw a c) P * (1 - b) ≤ pw a P * (1 - b) := by
  rw [pw_comm]
  have h0 := pw_nonneg a ha0 P
  have h1 := pw_le_one a ha0 ha1 P
  have h2 := pw_le_self (pw a P) h0 h1 c hc
  exact Lean.Grind.OrderedRing.mul_le_mul_of_nonneg_right h2 (by grind)

theorem exp_rep (exp : R → R) (exp_add : ∀ a b, exp (a + b) = exp a * exp b) (exp_zero : exp 0 = 1)
    (x : R) (n : Nat) : pw (exp x) n = exp (rep x n) := by
  induction n with
  | zero => simp only [pw, rep]; exact exp_zero.symm
  | succ n ih => simp only [pw, rep]; rw [exp_add, ih]

theorem rho_small (exp : R → R) (exp_add : ∀ a b, exp (a + b) = exp a * exp b) (exp_zero : exp 0 = 1)
    (a b : R) (P : Nat) (ha0 : 0 ≤ a) (ha1 : a ≤ exp (-1)) (hb0 : 0 ≤ b) (_hb1 : b ≤ 1) :
    pw a P * (1 - b) ≤ exp (rep (-1) P) := by
  rw [← exp_rep exp exp_add exp_zero]
  have h1 := pw_mono a (exp (-1)) ha0 ha1 P
  have h0 := pw_nonneg a ha0 P
  have k : 0 ≤ pw a P * b := Lean.Grind.OrderedRing.mul_nonneg h0 hb0
  grind

theorem pw_pos (a : R) (h : 0 < a) (n : Nat) : 0 < pw a n := by
  induction n with
  | zero => simp only [pw]; grind
  | succ n ih => simp only [pw]; exact Lean.Grind.OrderedRing.mul_pos h ih

theorem pw_mul_distr (a b : R) (n : Nat) : pw (a * b) n = pw a n * pw b n := by
  induction n with
  | zero => simp only [pw]; grind
  | succ n ih => simp only [pw, ih]; grind

theorem pw_lt_self (x : R) (h0 : 0 < x) (h1 : x < 1) : ∀ c : Nat, 2 ≤ c → pw x c < x
  | 0, hc => absurd hc (by decide)
  | 1, hc => absurd hc (by decide)
  | 2, _ => by
      simp only [pw]
      have k : 0 < x * (1 - x) := Lean.Grind.OrderedRing.mul_pos h0 (by grind)
      grind
  | c + 3, _ => by
      have ih := pw_lt_self x h0 h1 (c + 2) (by omega)
      show x * pw x (c + 2) < x
      have k1 : 0 < x * (x - pw x (c + 2)) := Lean.Grind.OrderedRing.mul_pos h0 (by grind)
      have k2 : 0 < x * (1 - x) := Lean.Grind.OrderedRing.mul_pos h0 (by grind)
      grind

theorem edit_not_power (a b : R) (c : Nat) (ha : 0 < a) (hb0 : 0 < b) (hb1 : b < 1) (hc : 2 ≤ c) :
    pw (a * (1 - b)) c < pw a c * (1 - b) := by
  rw [pw_mul_distr]
  have h1 := pw_lt_self (1 - b) (by grind) (by grind) c hc
  have h0 := pw_pos a ha c
  have k : 0 < pw a c * ((1 - b) - pw (1 - b) c) := Lean.Grind.OrderedRing.mul_pos h0 (by grind)
  grind

end

theorem edit_not_power_half :
    pw ((1 : Rat) / 2 * (1 - 1 / 2)) 2 = 1 / 16 ∧ pw ((1 : Rat) / 2) 2 * (1 - 1 / 2) = 1 / 8 := by
  constructor <;> (simp only [pw]; grind)

#print axioms rho_trunc_le
#print axioms rho_small
#print axioms edit_not_power
#print axioms edit_not_power_half
