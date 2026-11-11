(* SplitBias.v (T92-S / T94 support, the project log): splitting edit-minus-base accuracy by the base's loop state on the SAME
   base sample creates opposite-signed spurious terms that cancel in the total; selecting strata on one half of the
   samples and comparing on the other removes them. Also the break-even loop share of a two-sided ledger.
   One problem: the base loops with probability p; accuracy given a loop aL, given none aN; abar = p aL + (1-p) aN.
   Two samples are independent given the problem, so E[c2 | loop1] = abar while E[c1 | loop1] = aL.
     bias_looped   abar - aL = (1-p) (aN - aL)                     (same-sample "gain" on looped samples, no edit)
     bias_free     abar - aN = p (aL - aN)                         (same-sample "cost" on loop-free samples, no edit)
     bias_cancel   p (abar - aL) + (1-p) (abar - aN) = 0           (the total is unbiased; the split is not)
     bias_signs    0 <= p <= 1, aL <= aN -> 0 <= abar - aL and abar - aN <= 0
     pooled_bias_nonneg  over a list of problems (w >= 0, 0 <= p <= 1, aL <= aN), the pooled same-sample looped-stratum
                   numerator  sum w p (1-p) (aN - aL) >= 0
     split_null    split half: numerator sum w s (x - b) with x = b on every problem is 0 (s = stratum probability from
                   the selection half; x, b = edited and base accuracy on the comparison half)
     split_sign    w, s >= 0 and x >= b on every problem -> the split-half numerator >= 0
     break_even    0 < g + h -> (L g - (1-L) h > 0 <-> L > h / (g + h))
   Mechanism study, 2026-11-10. *)
From Stdlib Require Import Reals Lra List.
Import ListNotations.
Open Scope R_scope.

Definition abar (p aL aN : R) : R := p * aL + (1 - p) * aN.

Lemma bias_looped : forall p aL aN, abar p aL aN - aL = (1 - p) * (aN - aL).
Proof. intros; unfold abar; ring. Qed.

Lemma bias_free : forall p aL aN, abar p aL aN - aN = p * (aL - aN).
Proof. intros; unfold abar; ring. Qed.

Lemma bias_cancel : forall p aL aN, p * (abar p aL aN - aL) + (1 - p) * (abar p aL aN - aN) = 0.
Proof. intros; unfold abar; ring. Qed.

Lemma bias_signs : forall p aL aN, 0 <= p <= 1 -> aL <= aN ->
  0 <= abar p aL aN - aL /\ abar p aL aN - aN <= 0.
Proof.
  intros p aL aN [h0 h1] h. rewrite bias_looped, bias_free. split.
  - apply Rmult_le_pos; lra.
  - assert (0 <= p * (aN - aL)) by (apply Rmult_le_pos; lra). lra.
Qed.

Fixpoint pooled (l : list (R * R * R * R)) : R :=
  match l with
  | [] => 0
  | (w, p, aL, aN) :: t => w * p * ((1 - p) * (aN - aL)) + pooled t
  end.

Lemma pooled_bias_nonneg : forall l,
  (forall w p aL aN, In (w, p, aL, aN) l -> 0 <= w /\ 0 <= p <= 1 /\ aL <= aN) -> 0 <= pooled l.
Proof.
  induction l as [| [[[w p] aL] aN] t IH]; intros H; simpl.
  - lra.
  - destruct (H w p aL aN (or_introl eq_refl)) as [hw [[hp0 hp1] ha]].
    assert (0 <= w * p) by (apply Rmult_le_pos; lra).
    assert (0 <= (1 - p) * (aN - aL)) by (apply Rmult_le_pos; lra).
    assert (0 <= w * p * ((1 - p) * (aN - aL))) by (apply Rmult_le_pos; lra).
    assert (0 <= pooled t) by (apply IH; intros; apply (H w0 p0 aL0 aN0); right; assumption).
    lra.
Qed.

Fixpoint split (l : list (R * R * R * R)) : R :=
  match l with
  | [] => 0
  | (w, s, x, b) :: t => w * s * (x - b) + split t
  end.

Lemma split_null : forall l, (forall w s x b, In (w, s, x, b) l -> x = b) -> split l = 0.
Proof.
  induction l as [| [[[w s] x] b] t IH]; intros H; simpl.
  - reflexivity.
  - rewrite (H w s x b (or_introl eq_refl)).
    rewrite IH by (intros; apply (H w0 s0 x0 b0); right; assumption). ring.
Qed.

Lemma split_sign : forall l, (forall w s x b, In (w, s, x, b) l -> 0 <= w /\ 0 <= s /\ b <= x) -> 0 <= split l.
Proof.
  induction l as [| [[[w s] x] b] t IH]; intros H; simpl.
  - lra.
  - destruct (H w s x b (or_introl eq_refl)) as [hw [hs hx]].
    assert (0 <= w * s) by (apply Rmult_le_pos; lra).
    assert (0 <= w * s * (x - b)) by (apply Rmult_le_pos; lra).
    assert (0 <= split t) by (apply IH; intros; apply (H w0 s0 x0 b0); right; assumption).
    lra.
Qed.

Lemma break_even : forall L g h, 0 < g + h -> (L * g - (1 - L) * h > 0 <-> L > h / (g + h)).
Proof.
  intros L g h hs.
  assert (e : h / (g + h) * (g + h) = h) by (field; lra).
  split; intro H.
  - destruct (Rlt_or_le (h / (g + h)) L) as [k | k]; [exact k |].
    exfalso.
    assert (L * (g + h) <= h / (g + h) * (g + h)) by (apply Rmult_le_compat_r; lra).
    lra.
  - assert (h / (g + h) * (g + h) < L * (g + h)) by (apply Rmult_lt_compat_r; lra).
    lra.
Qed.

Print Assumptions bias_cancel.
Print Assumptions pooled_bias_nonneg.
Print Assumptions split_null.
Print Assumptions split_sign.
