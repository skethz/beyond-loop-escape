/-
HorizonExp.lean: independent Lean 4 cross-check of ../rocq/HorizonExp.v and of the exp steps of ../rocq/HorizonEdit.v
(Lean core only, toolchain leanprover/lean4:v4.33.1, no Mathlib). Lean core has no real exponential, so the statements
are proved over any linearly ordered field R with functions exp, ln : R → R that satisfy the hypotheses named in each
theorem (exp(a+b) = exp a exp b, exp 0 = 1, exp > 0, exp monotone, exp(ln c) = c for c > 0). The real numbers with the
real exp and ln satisfy them, so every theorem holds for ℝ. (Over Rat these hypotheses would be unsatisfiable.)
Per-token log-decay g = -exp(A_log) s, horizon tau = 1 / (exp(A_log) s), s > 0.
  edit_scales_g      exp(A_log + ln c) = c exp(A_log), so g(A_log + ln c, s) = c g(A_log, s)
  edit_powers_decay  exp(n·x) = exp(x)^n (natural n; the edit with c = 4096 raises each per-token decay to the c-th power)
  edit_divides_tau   tau(A_log + ln c, s) = tau(A_log, s) / c
  tau_efold          exp(tau g) = exp(-1)
  retention_le_inv_e tau <= 1 -> exp g <= exp(-1)
  edited_tau_lt_one  tau <= 2554, 4096 <= c -> tau(A_log + ln c, s) < 1
Mechanism study, 2026-11-10 (paper appendix A). Exact mathematics, not evidence.
-/

set_option linter.unusedSectionVars false

section
variable {R : Type} [Lean.Grind.Field R] [LE R] [LT R] [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R]
  [Std.LawfulOrderLT R]

def g (exp : R → R) (alog s : R) : R := -(exp alog * s)
def tau (exp : R → R) (alog s : R) : R := (exp alog * s)⁻¹

/-- n·x as an n-fold sum (avoids casts). -/
def rep (x : R) : Nat → R
  | 0 => 0
  | n + 1 => x + rep x n

def pw (a : R) : Nat → R
  | 0 => 1
  | n + 1 => a * pw a n

theorem edit_scales_g (exp ln : R → R) (exp_add : ∀ a b, exp (a + b) = exp a * exp b)
    (exp_ln : ∀ c, 0 < c → exp (ln c) = c) (alog s c : R) (hc : 0 < c) :
    g exp (alog + ln c) s = c * g exp alog s := by
  simp only [g]; rw [exp_add, exp_ln c hc]; grind

theorem edit_powers_decay (exp : R → R) (exp_add : ∀ a b, exp (a + b) = exp a * exp b) (exp_zero : exp 0 = 1)
    (x : R) (n : Nat) : exp (rep x n) = pw (exp x) n := by
  induction n with
  | zero => simp only [rep, pw]; exact exp_zero
  | succ n ih => simp only [rep, pw]; rw [exp_add, ih]

theorem Es_pos (exp : R → R) (exp_pos : ∀ a, 0 < exp a) (alog s : R) (hs : 0 < s) : 0 < exp alog * s :=
  Lean.Grind.OrderedRing.mul_pos (exp_pos alog) hs

theorem edit_divides_tau (exp ln : R → R) (exp_add : ∀ a b, exp (a + b) = exp a * exp b)
    (exp_ln : ∀ c, 0 < c → exp (ln c) = c) (exp_pos : ∀ a, 0 < exp a) (alog s c : R) (hs : 0 < s) (hc : 0 < c) :
    tau exp (alog + ln c) s = tau exp alog s / c := by
  have h1 := Es_pos exp exp_pos alog s hs
  simp only [tau]; rw [exp_add, exp_ln c hc]
  have h2 : exp alog * s ≠ 0 := by grind
  have h3 : c ≠ 0 := by grind
  grind

theorem tau_efold (exp : R → R) (exp_pos : ∀ a, 0 < exp a) (alog s : R) (hs : 0 < s) :
    exp (tau exp alog s * g exp alog s) = exp (-1) := by
  have h1 := Es_pos exp exp_pos alog s hs
  have h2 : exp alog * s ≠ 0 := by grind
  have e : tau exp alog s * g exp alog s = -1 := by simp only [tau, g]; grind
  rw [e]

theorem one_le_of_inv_le_one (x : R) (hx : 0 < x) (h : x⁻¹ ≤ 1) : 1 ≤ x := by
  have h0 : x ≠ 0 := by grind
  have k := Lean.Grind.OrderedRing.mul_le_mul_of_nonneg_left h (Std.le_of_lt hx)
  grind

theorem retention_le_inv_e (exp : R → R) (exp_pos : ∀ a, 0 < exp a) (exp_mono : ∀ a b, a ≤ b → exp a ≤ exp b)
    (alog s : R) (hs : 0 < s) (ht : tau exp alog s ≤ 1) : exp (g exp alog s) ≤ exp (-1) := by
  have h1 := Es_pos exp exp_pos alog s hs
  have h2 := one_le_of_inv_le_one (exp alog * s) h1 ht
  apply exp_mono; simp only [g]; grind

theorem edited_tau_lt_one (exp ln : R → R) (exp_add : ∀ a b, exp (a + b) = exp a * exp b)
    (exp_ln : ∀ c, 0 < c → exp (ln c) = c) (exp_pos : ∀ a, 0 < exp a) (alog s c : R) (hs : 0 < s)
    (ht : tau exp alog s ≤ 2554) (hc : 4096 ≤ c) : tau exp (alog + ln c) s < 1 := by
  have hc0 : 0 < c := by grind
  rw [edit_divides_tau exp ln exp_add exp_ln exp_pos alog s c hs hc0]
  have hT : tau exp alog s < c := by grind
  have h3 : c ≠ 0 := by grind
  -- suppose not: 1 ≤ T / c; multiply by c ≥ 0 to get c ≤ T
  apply Std.not_le.mp
  intro hle
  have k := Lean.Grind.OrderedRing.mul_le_mul_of_nonneg_right hle (Std.le_of_lt hc0)
  have e : tau exp alog s / c * c = tau exp alog s := by grind
  grind

end

#print axioms edit_divides_tau
#print axioms retention_le_inv_e
#print axioms edited_tau_lt_one
#print axioms edit_powers_decay
