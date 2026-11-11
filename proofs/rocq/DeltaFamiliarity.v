(* DeltaFamiliarity.v -- how a gated delta-rule memory (the GDN layers' fast weights) builds a count-graded,
   saturating familiarity signal for a repeated sequence.
   Mechanism study, 2026-11-09 (T54 theory note; round4 §6ax).  The Rocq Prover, Stdlib only.

   Setting.  Gated delta rule: S_t = alpha S_{t-1} (I - beta k k^T) + beta v k^T.  For a unit key (k^T k = 1),
     S_t k = alpha (1 - beta) S_{t-1} k + beta v                                   (one presentation)
   and a step whose key is orthogonal to k only decays the read-out: S_t k = alpha S_{t-1} k.  Over one period of a
   sequence repeated with period P (k presented once per period, the other P - 1 keys orthogonal to k), the read-out
   after the r-th presentation obeys, per coordinate, m_r = rho m_{r-1} + b with rho = alpha^P (1 - beta), b = beta v.
     present_step     alpha (s - beta s * 1) + beta v * 1 = alpha (1 - beta) s + beta v     (the unit-key algebra)
     closed           (1 - rho) m_n = b (1 - rho^n)
     incr             m_{n+2} - m_{n+1} = rho (m_{n+1} - m_n)          (increments shrink geometrically by rho)
     mono             0 <= rho, 0 <= b -> m_n <= m_{n+1}
     bounded          0 <= rho < 1, 0 <= b -> m_n <= b / (1 - rho)          (saturation at the fixed point)
   Reading.  A detector that reads this familiarity is off at the first presentation of a sequence (m_0 = 0), on from
   the second, deeper with each repeat, and saturating with per-repeat ratio rho; a shuffled repeat changes the keys
   (contexts), so no single association is reinforced.  Comparison with T54 (neuron 11's mean a per repetition):
   monotone deepening and saturation hold (rand32 +0.08, -0.74, -1.72, -2.04, -2.18), but the increments are not
   geometric from the second presentation (0.82, 0.98, 0.32, 0.14), and the shortest period has the smallest depth
   (rand8 -1.61 vs rand128 -2.28) although rho = alpha^P (1 - beta) predicts a larger fixed point b / (1 - rho) for small
   P.  So a linear read-out of one delta-rule association does not fit quantitatively; a nonlinear read-out or a second
   pathway is needed.  The theorems are exact algebra about the idealised recurrence, not evidence for the mechanism.
   Cross-check: ../lean/DeltaFamiliarity.lean (the rational algebra). *)

From Stdlib Require Import Reals Lra Psatz.
Open Scope R_scope.

Lemma present_step : forall alpha beta s v, alpha * (s - beta * s * 1) + beta * v * 1 = alpha * (1 - beta) * s + beta * v.
Proof. intros. ring. Qed.

Fixpoint m (rho b : R) (n : nat) : R := match n with O => 0 | S k => rho * m rho b k + b end.

Theorem closed : forall rho b n, (1 - rho) * m rho b n = b * (1 - rho ^ n).
Proof.
  intros rho b n; induction n as [| n IH]; simpl; [ring |].
  replace ((1 - rho) * (rho * m rho b n + b)) with (rho * ((1 - rho) * m rho b n) + (1 - rho) * b) by ring.
  rewrite IH. ring.
Qed.

Theorem incr : forall rho b n, m rho b (S (S n)) - m rho b (S n) = rho * (m rho b (S n) - m rho b n).
Proof. intros. simpl. ring. Qed.

Lemma m_nonneg : forall rho b n, 0 <= rho -> 0 <= b -> 0 <= m rho b n.
Proof.
  intros rho b n Hr Hb; induction n as [| n IH]; simpl; [lra |].
  assert (0 <= rho * m rho b n) by (apply Rmult_le_pos; assumption). lra.
Qed.

Theorem mono : forall rho b n, 0 <= rho -> 0 <= b -> m rho b n <= m rho b (S n).
Proof.
  intros rho b n Hr Hb; induction n as [| n IH].
  - simpl. lra.
  - assert (E := incr rho b n).
    assert (0 <= rho * (m rho b (S n) - m rho b n)) by (apply Rmult_le_pos; lra). lra.
Qed.

Theorem bounded : forall rho b n, 0 <= rho < 1 -> 0 <= b -> m rho b n <= b / (1 - rho).
Proof.
  intros rho b n [H0 H1] Hb.
  assert (C := closed rho b n).
  assert (P : 0 <= rho ^ n) by (apply pow_le; exact H0).
  apply (Rmult_le_reg_l (1 - rho)); [lra |].
  rewrite C. unfold Rdiv. rewrite <- Rmult_assoc, (Rmult_comm (1 - rho) b), Rmult_assoc, Rinv_r by lra.
  nra.
Qed.

Print Assumptions bounded.
