(* PeriodStep.v -- from the gated delta rule to the repeated-key recurrence used in DeltaFamiliarity / DeltaHorizon.
   Mechanism study, 2026-11-10 (paper appendix A).  The Rocq Prover, Stdlib only.
   Applying S_t = a S_{t-1} (I - b k_t k_t^T) + b v_t k_t^T to a fixed unit key k gives, for each coordinate of the
   read-out r = S_{t-1} k (u = S_{t-1} k_t, w = v_t, d = k_t . k):
     r' = step a b d r u w = a (r - b d u) + b d w.
   gdn_readout proves this from Eq. (1) read as the map x |-> a S(x - b (k_t . x) k_t) + b (k_t . x) v_t with S linear
   (vectors are functions nat -> R, dot is any function).  Per-token decay a and write strength b are then held constant
   (the idealisation).
     gdn_readout       (S_t k)_i = step a b (k_t . k) (S k)_i (S k_t)_i (v_t)_i
     gdn_orth          k_t . k = 0 -> (S_t k)_i = a (S k)_i
     gdn_present       k_t = k, k . k = 1 -> (S_t k)_i = a (1 - b) (S k)_i + b (v_t)_i
     orth_step         d = 0 -> step = a r                         (a token whose key is orthogonal to k only decays)
     present_step      k_t = k (d = 1, u = r) -> step = a (1 - b) r + b w
     orth_pow          k orthogonal tokens multiply the read-out by a^k
     period_recurrence P >= 1: one presentation after P - 1 orthogonal tokens maps m to a^P (1 - b) m + b v
     readout_is_mm     the read-out after the n-th presentation is m_n with m_0 = 0, m_{n+1} = rho m_n + b v,
                       rho = a^P (1 - b)
   Cross-check: ../lean/PeriodStep.lean. *)

From Stdlib Require Import Reals Lra Psatz.
Open Scope R_scope.

Definition step (a b d r u w : R) : R := a * (r - b * d * u) + b * d * w.

Lemma orth_step : forall a b r u w, step a b 0 r u w = a * r.
Proof. intros. unfold step. ring. Qed.

Lemma present_step : forall a b r v, step a b 1 r r v = a * (1 - b) * r + b * v.
Proof. intros. unfold step. ring. Qed.

(* Eq. (1) as a map on vectors: S_t x = a S_{t-1} (x - b (k_t . x) k_t) + b (k_t . x) v_t. *)
Definition gdn (dot : (nat -> R) -> (nat -> R) -> R) (S : (nat -> R) -> nat -> R) (a b : R) (kt vt x : nat -> R)
  (i : nat) : R := a * S (fun j => x j - b * dot kt x * kt j) i + b * dot kt x * vt i.

Definition linear (S : (nat -> R) -> nat -> R) : Prop :=
  forall (x y : nat -> R) (c : R) (i : nat), S (fun j => x j - c * y j) i = S x i - c * S y i.

Theorem gdn_readout : forall dot S a b kt vt k i, linear S ->
  gdn dot S a b kt vt k i = step a b (dot kt k) (S k i) (S kt i) (vt i).
Proof.
  intros dot S a b kt vt k i Hlin. unfold gdn, step.
  rewrite (Hlin k kt (b * dot kt k) i). ring.
Qed.

Corollary gdn_orth : forall dot S a b kt vt k i, linear S -> dot kt k = 0 -> gdn dot S a b kt vt k i = a * S k i.
Proof. intros dot S a b kt vt k i Hlin H0. rewrite gdn_readout by exact Hlin. rewrite H0. apply orth_step. Qed.

Corollary gdn_present : forall dot S a b vt k i, linear S -> dot k k = 1 ->
  gdn dot S a b k vt k i = a * (1 - b) * S k i + b * vt i.
Proof. intros dot S a b vt k i Hlin H1. rewrite gdn_readout by exact Hlin. rewrite H1. apply present_step. Qed.

Fixpoint orth (a : R) (k : nat) (r : R) : R := match k with O => r | S j => a * orth a j r end.

Lemma orth_pow : forall a k r, orth a k r = a ^ k * r.
Proof. intros a k r. induction k as [|j IH]; simpl. - ring. - rewrite IH. ring. Qed.

Definition period (a b v : R) (P : nat) (m : R) : R :=
  step a b 1 (orth a (P - 1) m) (orth a (P - 1) m) v.

Theorem period_recurrence : forall a b v P m, (1 <= P)%nat -> period a b v P m = a ^ P * (1 - b) * m + b * v.
Proof.
  intros a b v P m HP. unfold period. rewrite present_step, orth_pow.
  destruct P as [|Q]; [lia|]. replace (S Q - 1)%nat with Q by lia. simpl. ring.
Qed.

Fixpoint mm (rho bb : R) (n : nat) : R := match n with O => 0 | S k => rho * mm rho bb k + bb end.
Fixpoint readout (a b v : R) (P n : nat) : R :=
  match n with O => 0 | S k => period a b v P (readout a b v P k) end.

Theorem readout_is_mm : forall a b v P n, (1 <= P)%nat ->
  readout a b v P n = mm (a ^ P * (1 - b)) (b * v) n.
Proof.
  intros a b v P n HP. induction n as [|k IH]; simpl.
  - reflexivity.
  - rewrite period_recurrence by exact HP. rewrite IH. ring.
Qed.

Print Assumptions gdn_readout.
Print Assumptions gdn_present.
Print Assumptions readout_is_mm.
