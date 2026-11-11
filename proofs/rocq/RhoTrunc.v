(* RhoTrunc.v -- truncation and the repeat gain rho = alpha^P (1 - beta) of the idealised recurrence.
   Mechanism study, 2026-11-10 (paper appendix A).  The Rocq Prover, Stdlib only.
     pow_comm      (a^c)^P = (a^P)^c                         (alpha -> alpha^c raises rho's decay factor to the c)
     rho_trunc_le  0 <= a <= 1, 0 <= b <= 1, 1 <= c -> (a^c)^P (1 - b) <= a^P (1 - b)
     rho_small     0 <= a <= exp(-1), 0 <= b <= 1 -> a^P (1 - b) <= exp(-P)
     edit_not_power       0 < a, 0 < b < 1, 2 <= c -> (a (1 - b))^c < a^c (1 - b)
       (the edit a -> a^c maps a presented key's retention a(1-b) to a^c(1-b), not to (a(1-b))^c)
     edit_not_power_half  a = b = 1/2, c = 2: (a(1-b))^c = 1/16 and a^c(1-b) = 1/8
   With HorizonExp.retention_le_inv_e (a horizon <= 1 token keeps <= 1/e per token), a truncated head has
   rho <= exp(-P) at zero input.  Cross-check: ../lean/RhoTrunc.lean. *)

From Stdlib Require Import Reals Lra Psatz.
Open Scope R_scope.

Lemma pow_comm : forall a c P, (a ^ c) ^ P = (a ^ P) ^ c.
Proof. intros. rewrite <- !pow_mult. rewrite Nat.mul_comm. reflexivity. Qed.

Lemma pow_le_self : forall x c, 0 <= x <= 1 -> (1 <= c)%nat -> x ^ c <= x.
Proof.
  intros x c Hx Hc. induction c as [|j IH]; [lia|].
  destruct j as [|j']; simpl.
  - lra.
  - assert (H1 : x ^ S j' <= x) by (apply IH; lia).
    assert (H0 : 0 <= x ^ S j') by (apply pow_le; lra).
    simpl in H1, H0. nra.
Qed.

Theorem rho_trunc_le : forall a b c P, 0 <= a <= 1 -> 0 <= b <= 1 -> (1 <= c)%nat ->
  (a ^ c) ^ P * (1 - b) <= a ^ P * (1 - b).
Proof.
  intros a b c P Ha Hb Hc. rewrite pow_comm.
  assert (H0 : 0 <= a ^ P) by (apply pow_le; lra).
  assert (H1 : a ^ P <= 1) by (rewrite <- (pow1 P); apply pow_incr; lra).
  assert (H2 : (a ^ P) ^ c <= a ^ P) by (apply pow_le_self; [lra | exact Hc]).
  apply Rmult_le_compat_r; lra.
Qed.

Lemma exp_neg_pow : forall P, exp (-1) ^ P = exp (- INR P).
Proof.
  intros P. induction P as [|Q IH].
  - simpl. replace (- 0) with 0 by ring. rewrite exp_0. reflexivity.
  - rewrite <- tech_pow_Rmult, IH, <- exp_plus. f_equal. rewrite S_INR. ring.
Qed.

Theorem rho_small : forall a b P, 0 <= a <= exp (-1) -> 0 <= b <= 1 -> a ^ P * (1 - b) <= exp (- INR P).
Proof.
  intros a b P Ha Hb. rewrite <- exp_neg_pow.
  assert (H1 : a ^ P <= exp (-1) ^ P) by (apply pow_incr; lra).
  assert (H0 : 0 <= a ^ P) by (apply pow_le; lra).
  nra.
Qed.

Lemma pow_lt_self : forall x c, 0 < x < 1 -> (2 <= c)%nat -> x ^ c < x.
Proof.
  intros x c Hx Hc. induction c as [|j IH]; [lia|].
  destruct (Nat.eq_dec j 1) as [Hj1|Hj].
  - subst j. simpl. nra.
  - assert (H1 : x ^ j < x) by (apply IH; lia).
    assert (H0 : 0 < x ^ j) by (apply pow_lt; lra).
    simpl. nra.
Qed.

Theorem edit_not_power : forall a b c, 0 < a -> 0 < b < 1 -> (2 <= c)%nat ->
  (a * (1 - b)) ^ c < a ^ c * (1 - b).
Proof.
  intros a b c Ha Hb Hc. rewrite Rpow_mult_distr.
  assert (H1 : (1 - b) ^ c < 1 - b) by (apply pow_lt_self; [lra | exact Hc]).
  assert (H0 : 0 < a ^ c) by (apply pow_lt; lra).
  apply Rmult_lt_compat_l; assumption.
Qed.

Lemma edit_not_power_half : (/2 * (1 - /2)) ^ 2 = /16 /\ (/2) ^ 2 * (1 - /2) = /8.
Proof. split; simpl; field. Qed.

Print Assumptions rho_trunc_le.
Print Assumptions rho_small.
Print Assumptions edit_not_power.
Print Assumptions edit_not_power_half.
