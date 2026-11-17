/-
EpsNorm (the project log "Diagnostic: the sp heads' GDN output is of the order of the gated RMSNorm's eps"; S1o/S2w support).
The gated RMSNorm of a Qwen3.5 GDN head maps its core output o (rms r) to w * o / sqrt(r^2 + eps) * silu(z). The size
it passes on is phi(r) = r / sqrt(r^2 + eps) times the gain and gate. Lean 4 core over Rat, with s = sqrt(r^2 + e) and
q = sqrt(e) as variables (s > 0, s^2 = r^2 + e; q > 0, q^2 = e); Rocq EpsNorm.v proves the same over the reals with
sqrt and division. Each statement is the cross-multiplied form of the one on the right (all denominators positive).
  phi_lt_one   r < s                                  phi(r) < 1
  phi_le_lin   r * q <= r * s                         phi(r) <= r / sqrt eps   (nearly linear below sqrt eps)
  phi_lower    r * s <= r * (r + q)                   phi(r) >= r / (r + sqrt eps)
  phi_mono     0 <= r1 <= r2 -> r1 * s2 <= r2 * s1    phi is monotone: a smaller core output is passed on smaller
  phi_scale    0 <= c <= 1 -> c r * sc <= c r * s     phi(c r) >= c phi(r): shrinking o by c shrinks the output by
                                                     at most c (with phi(c r) <= phi(r) from phi_mono); c is the
                                                     scale lambda of Theorem 8(iv), not the horizon divisor
So when r is of the order of sqrt eps, a head whose state shrinks (e.g. a shorter memory) passes on a smaller output;
when r >> sqrt eps the norm is scale-free.
-/

theorem sq_le_imp_le (a b : Rat) (_ha : 0 ≤ a) (hb : 0 ≤ b) (h : a * a ≤ b * b) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · exfalso
    have h1 : 0 < a - b := by grind
    have h2 : 0 < a + b := by grind
    have h3 := Rat.mul_pos h1 h2
    grind

theorem phi_lt_one (r s e : Rat) (hr : 0 ≤ r) (hs : 0 < s) (he : 0 < e) (hss : s * s = r * r + e) : r < s := by
  by_cases h : r < s
  · exact h
  · exfalso
    have h1 : 0 ≤ r - s := by grind
    have h2 : 0 < r + s := by grind
    have h3 := Rat.mul_nonneg h1 (Rat.le_of_lt h2)
    grind

theorem phi_le_lin (r s q e : Rat) (hr : 0 ≤ r) (hs : 0 < s) (hq : 0 < q) (hss : s * s = r * r + e)
    (hqq : q * q = e) : r * q ≤ r * s := by
  have hrr : 0 ≤ r * r := Rat.mul_nonneg hr hr
  have hqs : q ≤ s := sq_le_imp_le q s (Rat.le_of_lt hq) (Rat.le_of_lt hs) (by grind)
  have := Rat.mul_nonneg hr (show 0 ≤ s - q by grind)
  grind

theorem phi_lower (r s q e : Rat) (hr : 0 ≤ r) (hs : 0 < s) (hq : 0 < q) (hss : s * s = r * r + e)
    (hqq : q * q = e) : r * s ≤ r * (r + q) := by
  have hrq : 0 ≤ r * q := Rat.mul_nonneg hr (Rat.le_of_lt hq)
  have hsl : s ≤ r + q := sq_le_imp_le s (r + q) (Rat.le_of_lt hs) (by grind) (by grind)
  have := Rat.mul_nonneg hr (show 0 ≤ r + q - s by grind)
  grind

theorem phi_mono (r1 r2 s1 s2 e : Rat) (h1 : 0 ≤ r1) (h12 : r1 ≤ r2) (hs1 : 0 < s1) (hs2 : 0 < s2) (he : 0 < e)
    (hss1 : s1 * s1 = r1 * r1 + e) (hss2 : s2 * s2 = r2 * r2 + e) : r1 * s2 ≤ r2 * s1 := by
  have h2 : 0 ≤ r2 := by grind
  have hsq : r1 * r1 ≤ r2 * r2 := by
    have ha := Rat.mul_nonneg h1 (show 0 ≤ r2 - r1 by grind)
    have hb := Rat.mul_nonneg h2 (show 0 ≤ r2 - r1 by grind)
    grind
  have hl : 0 ≤ r1 * s2 := Rat.mul_nonneg h1 (Rat.le_of_lt hs2)
  have hr : 0 ≤ r2 * s1 := Rat.mul_nonneg h2 (Rat.le_of_lt hs1)
  apply sq_le_imp_le _ _ hl hr
  -- (r1 s2)^2 = r1^2 (r2^2 + e) <= r2^2 (r1^2 + e) = (r2 s1)^2  since r1^2 e <= r2^2 e
  have hx : (r1 * s2) * (r1 * s2) = (r1 * r1) * (s2 * s2) := by grind
  have hy : (r2 * s1) * (r2 * s1) = (r2 * r2) * (s1 * s1) := by grind
  have hd := Rat.mul_nonneg (show 0 ≤ r2 * r2 - r1 * r1 by grind) (Rat.le_of_lt he)
  rw [hx, hy, hss1, hss2]
  grind

theorem phi_scale (c r s sc e : Rat) (hc0 : 0 ≤ c) (hc1 : c ≤ 1) (hr : 0 ≤ r) (hs : 0 < s) (hsc : 0 < sc)
    (hss : s * s = r * r + e) (hssc : sc * sc = (c * r) * (c * r) + e) : (c * r) * sc ≤ (c * r) * s := by
  have hcr : 0 ≤ c * r := Rat.mul_nonneg hc0 hr
  have hrr : 0 ≤ r * r := Rat.mul_nonneg hr hr
  have hcc : c * c ≤ 1 := by
    have := Rat.mul_nonneg hc0 (show 0 ≤ 1 - c by grind)
    grind
  have hk : (c * r) * (c * r) ≤ r * r := by
    have hx : (c * r) * (c * r) = (c * c) * (r * r) := by grind
    have := Rat.mul_nonneg (show 0 ≤ 1 - c * c by grind) hrr
    grind
  have hle : sc ≤ s := sq_le_imp_le sc s (Rat.le_of_lt hsc) (Rat.le_of_lt hs) (by grind)
  have := Rat.mul_nonneg hcr (show 0 ≤ s - sc by grind)
  grind

#print axioms sq_le_imp_le
#print axioms phi_lt_one
#print axioms phi_le_lin
#print axioms phi_lower
#print axioms phi_mono
#print axioms phi_scale
