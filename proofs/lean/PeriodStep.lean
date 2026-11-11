/-
PeriodStep.lean: independent Lean 4 cross-check of ../rocq/PeriodStep.v (Lean core only, toolchain
leanprover/lean4:v4.33.1, no Mathlib; rationals). From the gated delta rule to the repeated-key recurrence of
DeltaFamiliarity / DeltaHorizon. Applying S_t = a S_{t-1} (I - b k_t k_t^T) + b v_t k_t^T to a fixed unit key k gives,
per coordinate of the read-out r = S_{t-1} k (u = S_{t-1} k_t, w = v_t, d = k_t . k):
  r' = step a b d r u w = a (r - b d u) + b d w
gdn_readout proves this from Eq. (1) read as the map x ↦ a S(x - b (k_t·x) k_t) + b (k_t·x) v_t with S linear (vectors
are functions Nat → Rat, dot is any function). Per-token decay a and write strength b are then held constant.
  gdn_readout       (S_t k)_i = step a b (k_t·k) (S k)_i (S k_t)_i (v_t)_i
  gdn_orth          k_t·k = 0 -> (S_t k)_i = a (S k)_i
  gdn_present       k_t = k, k·k = 1 -> (S_t k)_i = a (1 - b) (S k)_i + b (v_t)_i
  orth_step         d = 0 -> step = a r
  present_step      d = 1, u = r -> step = a (1 - b) r + b w
  orth_pow          k orthogonal tokens multiply the read-out by a^k
  period_recurrence P >= 1: one presentation after P - 1 orthogonal tokens maps m to a^P (1 - b) m + b v
  readout_is_mm     read-out after the n-th presentation = mm (a^P (1 - b)) (b v) n
Mechanism study, 2026-11-10 (paper appendix A). Exact algebra about the idealised recurrence, not evidence.
-/

def step (a b d r u w : Rat) : Rat := a * (r - b * d * u) + b * d * w

theorem orth_step (a b r u w : Rat) : step a b 0 r u w = a * r := by simp only [step]; grind

theorem present_step (a b r v : Rat) : step a b 1 r r v = a * (1 - b) * r + b * v := by simp only [step]; grind

/-- Eq. (1) as a map on vectors: S_t x = a S_{t-1} (x - b (k_t·x) k_t) + b (k_t·x) v_t. -/
def gdn (dot : (Nat → Rat) → (Nat → Rat) → Rat) (S : (Nat → Rat) → Nat → Rat) (a b : Rat) (kt vt x : Nat → Rat)
    (i : Nat) : Rat := a * S (fun j => x j - b * dot kt x * kt j) i + b * dot kt x * vt i

def Linear (S : (Nat → Rat) → Nat → Rat) : Prop :=
  ∀ (x y : Nat → Rat) (c : Rat) (i : Nat), S (fun j => x j - c * y j) i = S x i - c * S y i

theorem gdn_readout (dot : (Nat → Rat) → (Nat → Rat) → Rat) (S : (Nat → Rat) → Nat → Rat) (a b : Rat)
    (kt vt k : Nat → Rat) (i : Nat) (hlin : Linear S) :
    gdn dot S a b kt vt k i = step a b (dot kt k) (S k i) (S kt i) (vt i) := by
  simp only [gdn, step]; rw [hlin k kt (b * dot kt k) i]

theorem gdn_orth (dot : (Nat → Rat) → (Nat → Rat) → Rat) (S : (Nat → Rat) → Nat → Rat) (a b : Rat)
    (kt vt k : Nat → Rat) (i : Nat) (hlin : Linear S) (h0 : dot kt k = 0) :
    gdn dot S a b kt vt k i = a * S k i := by
  rw [gdn_readout dot S a b kt vt k i hlin, h0, orth_step]

theorem gdn_present (dot : (Nat → Rat) → (Nat → Rat) → Rat) (S : (Nat → Rat) → Nat → Rat) (a b : Rat)
    (vt k : Nat → Rat) (i : Nat) (hlin : Linear S) (h1 : dot k k = 1) :
    gdn dot S a b k vt k i = a * (1 - b) * S k i + b * vt i := by
  rw [gdn_readout dot S a b k vt k i hlin, h1, present_step]

def pw (a : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => a * pw a n

def orth (a : Rat) : Nat → Rat → Rat
  | 0, r => r
  | k + 1, r => a * orth a k r

theorem orth_pow (a : Rat) (k : Nat) (r : Rat) : orth a k r = pw a k * r := by
  induction k with
  | zero => simp only [orth, pw]; grind
  | succ j ih => simp only [orth, pw, ih]; grind

def period (a b v : Rat) (P : Nat) (m : Rat) : Rat := step a b 1 (orth a (P - 1) m) (orth a (P - 1) m) v

theorem period_recurrence (a b v : Rat) (P : Nat) (m : Rat) (hP : 1 ≤ P) :
    period a b v P m = pw a P * (1 - b) * m + b * v := by
  simp only [period]; rw [present_step, orth_pow]
  obtain ⟨Q, rfl⟩ : ∃ Q, P = Q + 1 := ⟨P - 1, by omega⟩
  simp only [Nat.add_sub_cancel, pw]; grind

def mm (rho bb : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => rho * mm rho bb n + bb

def readout (a b v : Rat) (P : Nat) : Nat → Rat
  | 0 => 0
  | n + 1 => period a b v P (readout a b v P n)

theorem readout_is_mm (a b v : Rat) (P n : Nat) (hP : 1 ≤ P) :
    readout a b v P n = mm (pw a P * (1 - b)) (b * v) n := by
  induction n with
  | zero => simp only [readout, mm]
  | succ k ih => simp only [readout, mm]; rw [period_recurrence a b v P _ hP, ih]

#print axioms gdn_readout
#print axioms gdn_present
#print axioms readout_is_mm
