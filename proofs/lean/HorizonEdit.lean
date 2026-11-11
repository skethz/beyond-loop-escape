/-
HorizonEdit.lean: independent Lean 4 cross-check of ../rocq/HorizonEdit.v (Lean core only, toolchain
leanprover/lean4:v4.33.1, no Mathlib; rationals). Lean core has no exp, so the edit enters in its multiplicative form:
E = exp(A_log) > 0 and the edited head has E' = c E (Rocq proves exp(A_log + ln c) = c exp(A_log)).
Per-token log-decay g = -E s with s >= 0 (GDN: softplus(a_t + dt_bias); Mamba2: dt_t).
  scales_g      g(c E, s) = c g(E, s)
  scales_span   the summed log-decay over any list of tokens is multiplied by c
  shrinks_span  1 <= c, 0 <= E, every s >= 0 -> c * span <= span   (edited log-retention is lower)
  divides_tau   0 < c, 0 < E, 0 < s -> 1 / (c E s) = (1 / (E s)) / c
Mechanism study, 2026-11-10 (paper appendix). Exact algebra, not evidence.
-/

def g (E s : Rat) : Rat := -(E * s)

def span (E : Rat) : List Rat → Rat
  | [] => 0
  | s :: t => g E s + span E t

theorem scales_g (c E s : Rat) : g (c * E) s = c * g E s := by
  simp only [g]; grind

theorem scales_span (c E : Rat) (ss : List Rat) : span (c * E) ss = c * span E ss := by
  induction ss with
  | nil => simp only [span]; grind
  | cons s t ih => simp only [span, ih, scales_g]; grind

theorem span_nonpos (E : Rat) (hE : 0 ≤ E) (ss : List Rat) (hs : ∀ s ∈ ss, 0 ≤ s) : span E ss ≤ 0 := by
  induction ss with
  | nil => simp only [span]; grind
  | cons s t ih =>
    have h0 : 0 ≤ s := hs s (by simp)
    have h1 : ∀ x ∈ t, 0 ≤ x := fun x hx => hs x (by simp [hx])
    have h2 : 0 ≤ E * s := Rat.mul_nonneg hE h0
    have h3 := ih h1
    simp only [span, g]; grind

theorem shrinks_span (c E : Rat) (hc : 1 ≤ c) (hE : 0 ≤ E) (ss : List Rat) (hs : ∀ s ∈ ss, 0 ≤ s) :
    span (c * E) ss ≤ span E ss := by
  rw [scales_span]
  have h := span_nonpos E hE ss hs
  have k : 0 ≤ (c - 1) * (-(span E ss)) := Rat.mul_nonneg (by grind) (by grind)
  grind

theorem divides_tau (c E s : Rat) (hc : 0 < c) (hE : 0 < E) (hs : 0 < s) :
    1 / (c * E * s) = (1 / (E * s)) / c := by
  have h1 : c ≠ 0 := by grind
  have h2 : E * s ≠ 0 := by
    have := Rat.mul_pos hE hs; grind
  have h3 : c * E * s ≠ 0 := by
    have := Rat.mul_pos (Rat.mul_pos hc hE) hs; grind
  grind

#print axioms shrinks_span
#print axioms divides_tau
