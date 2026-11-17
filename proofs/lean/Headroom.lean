/-
Headroom.lean: independent Lean 4 cross-check of ../rocq/Headroom.v.
Lean 4 core only (toolchain leanprover/lean4:v4.33.1, no Mathlib). Values are rationals.
Paired four-cell accounting: base state × edit state ∈ {N (terminates before the cap), L (hits the cap)}; p = cell shares (sum 1),
b / e = base / edit accuracy within a cell.
  gain_identity   accE − accB = Σ p (e − b)
  loop_rate_law   only the state changes, rescued and broken samples have finished accuracy a:
                  accE − accB = − a (DE − DB)
  headroom_DB     eNN ≤ bNN + εN, eNL ≤ εL, eLL ≤ εL, eLN ≤ aR (all ≥ 0 where needed):
                  accE − accB ≤ εN + εL + DB · aR,  DB = pLN + pLL
Mechanism study, 2026-11-09 (limits line, G1).
-/

def acc (pNN pNL pLN pLL xNN xNL xLN xLL : Rat) : Rat :=
  pNN * xNN + pNL * xNL + pLN * xLN + pLL * xLL

theorem gain_identity (pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL : Rat) :
    acc pNN pNL pLN pLL eNN eNL eLN eLL - acc pNN pNL pLN pLL bNN bNL bLN bLL =
    pNN * (eNN - bNN) + pNL * (eNL - bNL) + pLN * (eLN - bLN) + pLL * (eLL - bLL) := by
  unfold acc; grind

theorem loop_rate_law (pNN pNL pLN pLL bNN bLL a : Rat) :
    acc pNN pNL pLN pLL bNN 0 a bLL - acc pNN pNL pLN pLL bNN a 0 bLL =
    -a * ((pNL + pLL) - (pLN + pLL)) := by
  unfold acc; grind

theorem mul_le_mul_left' {p x y : Rat} (hp : 0 ≤ p) (h : x ≤ y) : p * x ≤ p * y := by
  have : 0 ≤ p * (y - x) := Rat.mul_nonneg hp (by grind)
  grind

theorem headroom_DB (pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL εN εL aR : Rat)
    (h1 : 0 ≤ pNN) (h2 : 0 ≤ pNL) (h3 : 0 ≤ pLN) (h4 : 0 ≤ pLL) (hs : pNN + pNL + pLN + pLL = 1)
    (hb2 : 0 ≤ bNL) (hb3 : 0 ≤ bLN) (hb4 : 0 ≤ bLL) (he1 : 0 ≤ εN) (he2 : 0 ≤ εL) (ha : 0 ≤ aR)
    (hn : eNN ≤ bNN + εN) (hl1 : eNL ≤ εL) (hl2 : eLL ≤ εL) (hr : eLN ≤ aR) :
    acc pNN pNL pLN pLL eNN eNL eLN eLL - acc pNN pNL pLN pLL bNN bNL bLN bLL
      ≤ εN + εL + (pLN + pLL) * aR := by
  rw [gain_identity]
  have a1 : pNN * (eNN - bNN) ≤ pNN * εN := mul_le_mul_left' h1 (by grind)
  have a2 : pNL * (eNL - bNL) ≤ pNL * εL := mul_le_mul_left' h2 (by grind)
  have a3 : pLN * (eLN - bLN) ≤ pLN * aR := mul_le_mul_left' h3 (by grind)
  have a4 : pLL * (eLL - bLL) ≤ pLL * εL := mul_le_mul_left' h4 (by grind)
  have c1 : 0 ≤ (1 - pNN) * εN := Rat.mul_nonneg (by grind) he1
  have c2 : 0 ≤ (1 - pNL - pLL) * εL := Rat.mul_nonneg (by grind) he2
  have c3 : 0 ≤ pLL * aR := Rat.mul_nonneg h4 ha
  grind

#print axioms gain_identity
#print axioms headroom_DB
