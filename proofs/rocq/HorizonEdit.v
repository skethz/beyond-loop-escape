(* HorizonEdit.v -- the A_log edit as an exact transformation of one recurrent head's decay.
   Mechanism study, 2026-11-10 (paper appendix).  The Rocq Prover, Stdlib only.
   Setting.  Qwen3.5 Gated DeltaNet: alpha_t = exp(g_t), g_t = -exp(A_log) * s_t with s_t = softplus(a_t + dt_bias) > 0.
   Mamba2 (Nemotron-H): decay exp(dt_t * A), A = -exp(A_log), i.e. the same form with s_t = dt_t > 0.
   The write term (beta_t v_t k_t^T, or dt_t B_t x_t) does not involve A_log.
     edit_scales_g       0 < c -> g(A_log + ln c, s) = c * g(A_log, s)
     edit_powers_decay   0 < c -> exp g(A_log + ln c, s) = (exp g(A_log, s))^c          (real power)
     edit_scales_span    0 < c -> the log-retention of a span of tokens is multiplied by c
     edit_powers_span    0 < c -> the retention of a span is raised to the power c
     edit_shrinks_span   1 <= c, every s >= 0 -> the edited retention of any span is <= the original
     edit_divides_tau    0 < c, 0 < s -> tau(A_log + ln c, s) = tau(A_log, s) / c, tau = 1 / (exp(A_log) s)
   Reading.  The edit is exact in real arithmetic for every input sequence; it changes no write and no read.  It says
   nothing about what the shorter horizon does to behaviour; that is measured, not proved.
   Cross-check: ../lean/HorizonEdit.lean (rationals; takes exp(a + ln c) = c exp(a) as the edit's definition). *)

From Stdlib Require Import Reals Lra Psatz List.
Import ListNotations.
Open Scope R_scope.

Definition g (alog s : R) : R := - exp alog * s.

Theorem edit_scales_g : forall c alog s, 0 < c -> g (alog + ln c) s = c * g alog s.
Proof. intros c alog s Hc. unfold g. rewrite exp_plus, exp_ln by exact Hc. ring. Qed.

Theorem edit_powers_decay : forall c alog s, 0 < c -> exp (g (alog + ln c) s) = Rpower (exp (g alog s)) c.
Proof. intros c alog s Hc. rewrite edit_scales_g by exact Hc. unfold Rpower. rewrite ln_exp. try (f_equal; ring). Qed.

Fixpoint sumg (alog : R) (ss : list R) : R :=
  match ss with [] => 0 | s :: t => g alog s + sumg alog t end.

Theorem edit_scales_span : forall c alog ss, 0 < c -> sumg (alog + ln c) ss = c * sumg alog ss.
Proof.
  intros c alog ss Hc. induction ss as [|s t IH]; simpl.
  - ring.
  - rewrite IH, edit_scales_g by exact Hc. ring.
Qed.

Theorem edit_powers_span : forall c alog ss, 0 < c -> exp (sumg (alog + ln c) ss) = Rpower (exp (sumg alog ss)) c.
Proof. intros c alog ss Hc. rewrite edit_scales_span by exact Hc. unfold Rpower. rewrite ln_exp. try (f_equal; ring). Qed.

Lemma sumg_nonpos : forall alog ss, Forall (fun s => 0 <= s) ss -> sumg alog ss <= 0.
Proof.
  intros alog ss H. induction H as [|s t Hs Ht IH]; simpl.
  - lra.
  - unfold g. assert (0 < exp alog) by apply exp_pos. nra.
Qed.

Theorem edit_shrinks_span : forall c alog ss, 1 <= c -> Forall (fun s => 0 <= s) ss ->
  exp (sumg (alog + ln c) ss) <= exp (sumg alog ss).
Proof.
  intros c alog ss Hc H. rewrite edit_scales_span by lra.
  assert (sumg alog ss <= 0) by (apply sumg_nonpos; exact H).
  assert (Hle : c * sumg alog ss <= sumg alog ss) by nra.
  destruct (Rle_lt_or_eq_dec _ _ Hle) as [Hlt|Heq].
  - left. apply exp_increasing. exact Hlt.
  - right. rewrite Heq. reflexivity.
Qed.

Definition tau (alog s : R) : R := / (exp alog * s).

Theorem edit_divides_tau : forall c alog s, 0 < c -> 0 < s -> tau (alog + ln c) s = tau alog s / c.
Proof.
  intros c alog s Hc Hs. unfold tau. rewrite exp_plus, exp_ln by exact Hc.
  assert (0 < exp alog) by apply exp_pos.
  field. repeat split; lra.
Qed.

Print Assumptions edit_shrinks_span.
Print Assumptions edit_divides_tau.
Print Assumptions edit_powers_span.
