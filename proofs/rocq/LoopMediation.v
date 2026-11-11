(* LoopMediation.v (T92-S post hoc, the project log): accuracy = L aL + (1 - L) aN (loop share L; accuracy among looped aL and
   among non-looped aN). For an edit (L', aL', aN'):
     mediation  acc' - acc = (L' - L)(aL - aN) + L' (aL' - aL) + (1 - L') (aN' - aN)
   (loop-mediated term at the base's conditional accuracies + change within looped + change within non-looped; exact).
     pure_loop  aL' = aL, aN' = aN -> acc' - acc = (L' - L)(aL - aN)       (an edit that only moves samples across states)
   Mechanism study, 2026-11-10. *)
From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Definition acc (L aL aN : R) : R := L * aL + (1 - L) * aN.

Lemma mediation : forall L aL aN L' aL' aN',
  acc L' aL' aN' - acc L aL aN = (L' - L) * (aL - aN) + L' * (aL' - aL) + (1 - L') * (aN' - aN).
Proof. intros; unfold acc; ring. Qed.

Lemma pure_loop : forall L aL aN L', acc L' aL aN - acc L aL aN = (L' - L) * (aL - aN).
Proof. intros; unfold acc; ring. Qed.
