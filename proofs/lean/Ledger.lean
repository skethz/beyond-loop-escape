/-
Ledger.lean: independent Lean 4 cross-check of ../rocq/Ledger.v (Lean core only, toolchain leanprover/lean4:v4.33.1,
no Mathlib; rationals). A stratified mean is the share-weighted sum of the stratum means: with strata (n, t) of n
problems and summed per-problem difference t, and N the total number of problems,
  stratified_mean   (Σ t) / N = Σ (n / N) (t / n),   N ≠ 0, every n ≠ 0.
(Lean's Rat sets x / 0 = 0, so the hypothesis N ≠ 0 is not needed here; it is kept to match the Rocq statement.)
Mechanism study, 2026-11-10 (paper appendix A; the two-sided ledger of section 4.6). Exact algebra.
-/

def tsum : List (Rat × Rat) → Rat
  | [] => 0
  | (_, t) :: r => t + tsum r

def wsum (N : Rat) : List (Rat × Rat) → Rat
  | [] => 0
  | (n, t) :: r => (n / N) * (t / n) + wsum N r

theorem stratified_mean (N : Rat) (_hN : N ≠ 0) (l : List (Rat × Rat)) (h : ∀ p ∈ l, p.1 ≠ 0) :
    tsum l / N = wsum N l := by
  induction l with
  | nil => simp only [tsum, wsum]; grind
  | cons p r ih =>
    obtain ⟨n, t⟩ := p
    have hn : n ≠ 0 := h (n, t) (by simp)
    have hr : ∀ q ∈ r, q.1 ≠ 0 := fun q hq => h q (by simp [hq])
    simp only [tsum, wsum]; rw [← ih hr]; grind

#print axioms stratified_mean
