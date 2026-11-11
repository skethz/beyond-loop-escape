(* DeltaHorizon.v -- the memory-horizon direction of DeltaFamiliarity's idealised gated delta-rule recurrence.
   Mechanism study, 2026-11-10 (FP3 registration).  The Rocq Prover, Stdlib only.
   Setting as DeltaFamiliarity.v: a unit key repeated with period P, orthogonal to the other keys of the period; the
   read-out after the n-th presentation is m_0 = 0, m_{n+1} = rho m_n + b with rho = alpha^P (1 - beta), b = beta v.
     growth       m_{n+1} - m_1 = rho m_n                     (the gain from repeats beyond the first)
     trunc        rho = 0 -> m_{n+1} = b                       (a truncated horizon gains nothing from repeats)
     mono_rho     0 <= r1 <= r2, 0 <= b -> m r1 b n <= m r2 b n
     growth_mono  0 <= r1 <= r2, 0 <= b -> r1 m r1 b n <= r2 m r2 b n
     pow_mono     0 <= a1 <= a2 -> a1^P <= a2^P                (longer horizon -> larger rho at fixed beta <= 1)
   Reading.  In this idealisation the self-reinforcement of a repeat (m grows with n) exists only through rho, and
   shortening the horizon (alpha -> alpha^k, A_log += ln k) lowers rho and with it every repeat's gain; at rho = 0 the
   gain vanishes.  DeltaFamiliarity's caveat stands: T54 found the linear read-out does not fit quantitatively (the
   shortest period had the smallest depth).  Exact algebra about the idealised recurrence, not evidence.
   Cross-check: ../lean/DeltaHorizon.lean. *)

From Stdlib Require Import Reals Lra Psatz.
Open Scope R_scope.

Fixpoint m (rho b : R) (n : nat) : R := match n with O => 0 | S k => rho * m rho b k + b end.

Theorem growth : forall rho b n, m rho b (S n) - m rho b 1 = rho * m rho b n.
Proof. intros. simpl. ring. Qed.

Theorem trunc : forall b n, m 0 b (S n) = b.
Proof. intros. simpl. ring. Qed.

Lemma m_nonneg : forall rho b n, 0 <= rho -> 0 <= b -> 0 <= m rho b n.
Proof.
  intros rho b n Hr Hb; induction n as [| n IH]; simpl; [lra |].
  assert (0 <= rho * m rho b n) by (apply Rmult_le_pos; assumption). lra.
Qed.

Theorem mono_rho : forall r1 r2 b n, 0 <= r1 -> r1 <= r2 -> 0 <= b -> m r1 b n <= m r2 b n.
Proof.
  intros r1 r2 b n H1 H12 Hb; induction n as [| n IH]; simpl; [lra |].
  assert (A : 0 <= r1 * (m r2 b n - m r1 b n)) by (apply Rmult_le_pos; lra).
  assert (C : 0 <= (r2 - r1) * m r2 b n) by (apply Rmult_le_pos; [lra | apply m_nonneg; lra]).
  nra.
Qed.

Theorem growth_mono : forall r1 r2 b n, 0 <= r1 -> r1 <= r2 -> 0 <= b -> r1 * m r1 b n <= r2 * m r2 b n.
Proof.
  intros r1 r2 b n H1 H12 Hb.
  assert (M := mono_rho r1 r2 b n H1 H12 Hb).
  assert (A : 0 <= r1 * (m r2 b n - m r1 b n)) by (apply Rmult_le_pos; lra).
  assert (C : 0 <= (r2 - r1) * m r2 b n) by (apply Rmult_le_pos; [lra | apply m_nonneg; lra]).
  nra.
Qed.

Theorem pow_mono : forall a1 a2 n, 0 <= a1 -> a1 <= a2 -> a1 ^ n <= a2 ^ n.
Proof. intros a1 a2 n H1 H12. apply pow_incr. lra. Qed.

Print Assumptions growth_mono.
