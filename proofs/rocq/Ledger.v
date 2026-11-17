(* Ledger.v -- a stratified mean is the share-weighted sum of the stratum means.
   Mechanism study, 2026-11-10 (paper appendix A; used for the two-sided ledger of section 4.7).
   Each stratum is (n, t): n problems and the sum t of their per-problem accuracy differences.  With N the total
   number of problems:  (sum t) / N = sum (n / N) (t / n),  provided N <> 0 and every n <> 0.
   Cross-check: ../lean/Ledger.lean. *)

From Stdlib Require Import Reals Lra List.
Import ListNotations.
Open Scope R_scope.

Fixpoint tsum (l : list (R * R)) : R := match l with [] => 0 | (n, t) :: r => t + tsum r end.
Fixpoint wsum (N : R) (l : list (R * R)) : R := match l with [] => 0 | (n, t) :: r => (n / N) * (t / n) + wsum N r end.

Theorem stratified_mean : forall N l, N <> 0 -> (forall n t, In (n, t) l -> n <> 0) -> tsum l / N = wsum N l.
Proof.
  intros N l HN. induction l as [|[n t] r IH]; intros H; simpl.
  - field. exact HN.
  - assert (Hn : n <> 0) by (apply (H n t); left; reflexivity).
    rewrite <- IH by (intros n' t' Hin; apply (H n' t'); right; exact Hin).
    field. split; assumption.
Qed.

Print Assumptions stratified_mean.
