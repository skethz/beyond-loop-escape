(* EpsNorm (the project log "Diagnostic: the sp heads' GDN output is of the order of the gated RMSNorm's eps"; S1o/S2w
   support). The gated RMSNorm of a Qwen3.5 GDN head maps its core output o (rms r) to w * o / sqrt (r^2 + eps) * silu z,
   so the size it passes on is phi r = r / sqrt (r^2 + eps) times the gain and gate. Rocq over the reals; Lean
   EpsNorm.lean proves the cross-multiplied forms over Rat with s = sqrt (r^2 + e), q = sqrt e as variables.
     phi_lt_one   0 <= r -> phi r < 1
     phi_le_lin   0 <= r -> phi r <= r / sqrt e                 (nearly linear below sqrt e)
     phi_lower    0 <= r -> r / (r + sqrt e) <= phi r
     phi_mono     0 <= r1 <= r2 -> phi r1 <= phi r2              (a smaller core output is passed on smaller)
     phi_scale    0 <= c <= 1 -> 0 <= r -> c * phi r <= phi (c * r) <= phi r
                  (c is the scale lambda of Theorem 8(iv), not the horizon divisor)
   So when r is of the order of sqrt e, a head whose state shrinks passes on a smaller output; when r >> sqrt e the
   norm is scale-free. *)
From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Section EN.
Variable e : R.
Hypothesis he : 0 < e.

Definition phi (r : R) : R := r / sqrt (r * r + e).

Lemma den_pos : forall r, 0 < sqrt (r * r + e).
Proof. intros r. apply sqrt_lt_R0. pose proof (Rle_0_sqr r). unfold Rsqr in *. lra. Qed.

Lemma sqrt_e_pos : 0 < sqrt e.
Proof. apply sqrt_lt_R0. exact he. Qed.

Lemma lt_sqrt : forall r, 0 <= r -> r < sqrt (r * r + e).
Proof.
  intros r hr. rewrite <- (sqrt_square r) at 1 by exact hr.
  apply sqrt_lt_1_alt. pose proof (Rle_0_sqr r). unfold Rsqr in *. lra.
Qed.

Theorem phi_lt_one : forall r, 0 <= r -> phi r < 1.
Proof.
  intros r hr. unfold phi. pose proof (den_pos r). pose proof (lt_sqrt r hr).
  apply (Rmult_lt_reg_r (sqrt (r * r + e))); auto. field_simplify; lra.
Qed.

Theorem phi_le_lin : forall r, 0 <= r -> phi r <= r / sqrt e.
Proof.
  intros r hr. unfold phi. pose proof (den_pos r). pose proof sqrt_e_pos.
  assert (hle : sqrt e <= sqrt (r * r + e)).
  { apply sqrt_le_1_alt. pose proof (Rle_0_sqr r). unfold Rsqr in *. lra. }
  unfold Rdiv. apply Rmult_le_compat_l; auto. apply Rinv_le_contravar; auto.
Qed.

Theorem phi_lower : forall r, 0 <= r -> r / (r + sqrt e) <= phi r.
Proof.
  intros r hr. unfold phi. pose proof (den_pos r). pose proof sqrt_e_pos.
  assert (hle : sqrt (r * r + e) <= r + sqrt e).
  { rewrite <- (sqrt_square (r + sqrt e)) by lra. apply sqrt_le_1_alt.
    pose proof (sqrt_sqrt e (Rlt_le _ _ he)) as hs.
    assert (0 <= r * sqrt e) by (apply Rmult_le_pos; lra). nra. }
  unfold Rdiv. apply Rmult_le_compat_l; auto. apply Rinv_le_contravar; auto.
Qed.

Theorem phi_mono : forall r1 r2, 0 <= r1 -> r1 <= r2 -> phi r1 <= phi r2.
Proof.
  intros r1 r2 h1 h12. unfold phi. pose proof (den_pos r1) as d1. pose proof (den_pos r2) as d2.
  assert (h2 : 0 <= r2) by lra.
  pose proof (sqrt_sqrt (r1 * r1 + e)) as s1. pose proof (sqrt_sqrt (r2 * r2 + e)) as s2.
  assert (p1 : 0 <= r1 * r1 + e) by nra. assert (p2 : 0 <= r2 * r2 + e) by nra.
  specialize (s1 p1). specialize (s2 p2).
  set (a := sqrt (r1 * r1 + e)) in *. set (b := sqrt (r2 * r2 + e)) in *.
  (* r1 / a <= r2 / b  <=>  r1 b <= r2 a ; both sides >= 0 and (r1 b)^2 = r1^2 (r2^2 + e) <= r2^2 (r1^2 + e) = (r2 a)^2 *)
  assert (key : r1 * b <= r2 * a).
  { assert (q1 : 0 <= r1 * b) by (apply Rmult_le_pos; lra).
    assert (q2 : 0 <= r2 * a) by (apply Rmult_le_pos; lra).
    assert (sq : (r1 * b) * (r1 * b) <= (r2 * a) * (r2 * a)).
    { replace ((r1 * b) * (r1 * b)) with (r1 * r1 * (b * b)) by ring.
      replace ((r2 * a) * (r2 * a)) with (r2 * r2 * (a * a)) by ring.
      rewrite s1, s2. assert (r1 * r1 <= r2 * r2) by nra. nra. }
    nra. }
  replace (r1 / a) with ((r1 * b) * / (a * b)) by (field; lra).
  replace (r2 / b) with ((r2 * a) * / (a * b)) by (field; lra).
  apply Rmult_le_compat_r; [apply Rlt_le, Rinv_0_lt_compat; nra | exact key].
Qed.

Theorem phi_scale : forall c r, 0 <= c -> c <= 1 -> 0 <= r -> c * phi r <= phi (c * r) /\ phi (c * r) <= phi r.
Proof.
  intros c r hc0 hc1 hr. split.
  - unfold phi. pose proof (den_pos r) as d. pose proof (den_pos (c * r)) as dc.
    assert (hle : sqrt (c * r * (c * r) + e) <= sqrt (r * r + e)).
    { apply sqrt_le_1_alt. assert (c * c <= 1) by nra. assert (0 <= r * r) by nra. nra. }
    assert (0 <= c * r) by (apply Rmult_le_pos; lra).
    replace (c * (r / sqrt (r * r + e))) with ((c * r) / sqrt (r * r + e)) by (field; lra).
    unfold Rdiv. apply Rmult_le_compat_l; auto. apply Rinv_le_contravar; auto.
  - apply phi_mono. apply Rmult_le_pos; lra. nra.
Qed.

End EN.

Print Assumptions phi_lt_one.
Print Assumptions phi_le_lin.
Print Assumptions phi_lower.
Print Assumptions phi_mono.
Print Assumptions phi_scale.
