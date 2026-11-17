(* HorizonExp.v -- what the horizon tau means, and what the 4096-fold edit does to the sp heads' horizon.
   Mechanism study, 2026-11-10 (paper appendix A).  The Rocq Prover, Stdlib only.
   Same setting as HorizonEdit.v: per-token log-decay g = -exp(A_log) s, horizon tau = 1 / (exp(A_log) s), s > 0.
     tau_efold          0 < s -> exp(tau * g) = exp(-1)            (after tau tokens at constant s, a write keeps 1/e)
     retention_le_inv_e 0 < s, tau <= 1 -> exp g <= exp(-1)        (a horizon of at most one token keeps <= 1/e per token)
     edited_tau_lt_one  0 < s, tau <= 2554, 4096 <= c -> tau(A_log + ln c, s) < 1
   The constant 2554 bounds the largest measured zero-input horizon of the four edited heads (0.8B: 2553.6 tokens); 4096 is the edit's factor.
   Cross-check: ../lean/HorizonExp.lean. *)

From Stdlib Require Import Reals Lra Psatz.
Open Scope R_scope.

Definition g (alog s : R) : R := - exp alog * s.
Definition tau (alog s : R) : R := / (exp alog * s).

Lemma Es_pos : forall alog s, 0 < s -> 0 < exp alog * s.
Proof. intros alog s Hs. apply Rmult_lt_0_compat; [apply exp_pos | exact Hs]. Qed.

Theorem tau_efold : forall alog s, 0 < s -> exp (tau alog s * g alog s) = exp (-1).
Proof.
  intros alog s Hs. pose proof (Es_pos alog s Hs) as H. unfold tau, g. f_equal.
  assert (HE : exp alog <> 0) by (apply Rgt_not_eq, exp_pos).
  assert (HS : s <> 0) by (apply Rgt_not_eq; exact Hs).
  field. split; assumption.
Qed.

Lemma exp_mono_le : forall x y, x <= y -> exp x <= exp y.
Proof.
  intros x y H. destruct (Rle_lt_or_eq_dec _ _ H) as [Hlt|Heq].
  - left. apply exp_increasing. exact Hlt.
  - right. rewrite Heq. reflexivity.
Qed.

Theorem retention_le_inv_e : forall alog s, 0 < s -> tau alog s <= 1 -> exp (g alog s) <= exp (-1).
Proof.
  intros alog s Hs Ht. pose proof (Es_pos alog s Hs) as H. unfold tau in Ht. unfold g.
  apply exp_mono_le.
  assert (Hx : 1 <= exp alog * s).
  { set (x := exp alog * s) in *.
    assert (Hinv : x * / x = 1) by (apply Rinv_r, Rgt_not_eq; exact H).
    assert (0 < / x) by (apply Rinv_0_lt_compat; exact H).
    nra. }
  lra.
Qed.

Theorem edited_tau_lt_one : forall alog s c, 0 < s -> tau alog s <= 2554 -> 4096 <= c ->
  tau (alog + ln c) s < 1.
Proof.
  intros alog s c Hs Ht Hc. pose proof (Es_pos alog s Hs) as H.
  assert (Hc0 : 0 < c) by lra.
  assert (Heq : tau (alog + ln c) s = tau alog s / c).
  { unfold tau. rewrite exp_plus, exp_ln by exact Hc0.
    assert (HE : exp alog <> 0) by (apply Rgt_not_eq, exp_pos).
    assert (HS : s <> 0) by (apply Rgt_not_eq; exact Hs).
    assert (HC : c <> 0) by (apply Rgt_not_eq; exact Hc0).
    field. repeat split; assumption. }
  rewrite Heq. apply (Rmult_lt_reg_r c); [exact Hc0|].
  unfold Rdiv. rewrite Rmult_assoc, Rinv_l by (apply Rgt_not_eq; exact Hc0). lra.
Qed.

Print Assumptions retention_le_inv_e.
Print Assumptions edited_tau_lt_one.
