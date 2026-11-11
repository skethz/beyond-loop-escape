/-
LoopMediation.lean: Lean 4 core cross-check of ../rocq/LoopMediation.v (rationals, no Mathlib).
  mediation  acc' - acc = (L' - L)(aL - aN) + L' (aL' - aL) + (1 - L') (aN' - aN),  acc = L aL + (1 - L) aN
  pure_loop  aL' = aL, aN' = aN → acc' - acc = (L' - L)(aL - aN)
Mechanism study, 2026-11-10 (T92-S post hoc).
-/

def acc (L aL aN : Rat) : Rat := L * aL + (1 - L) * aN

theorem mediation (L aL aN L' aL' aN' : Rat) :
    acc L' aL' aN' - acc L aL aN = (L' - L) * (aL - aN) + L' * (aL' - aL) + (1 - L') * (aN' - aN) := by
  unfold acc; grind

theorem pure_loop (L aL aN L' : Rat) : acc L' aL aN - acc L aL aN = (L' - L) * (aL - aN) := by
  unfold acc; grind

#print axioms mediation
#print axioms pure_loop
