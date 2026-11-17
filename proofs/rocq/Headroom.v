(* Headroom.v: why a termination edit cannot help a model whose runs end (the project log, limits line, G1).
   Mechanism study, 2026-11-09.

   Paired four-cell accounting. A sample (problem, seed) is in state N (terminates before the cap) or L (hits the
   cap) under the base (first letter) and under the edit (second letter). p_xy >= 0 are the cell shares, summing to 1.
   b_xy / e_xy in [0, 1] are the base / edit accuracies within the cell.
     accB = sum p_xy b_xy,  accE = sum p_xy e_xy,  DB = p_LN + p_LL,  DE = p_NL + p_LL.

   gain_identity   accE - accB = sum p_xy (e_xy - b_xy)                       (exact)
   loop_rate_law   if only the state changes (e_NN = b_NN, e_LL = b_LL) and rescued and broken samples have the same
                   finished accuracy a (e_LN = a, b_NL = a, b_LN = e_NL = 0), then accE - accB = - a (DE - DB).
                   T63's slope -0.94 is this law with a = acc|fin.
   headroom        if finished-in-both answers improve by at most epsN (no capability channel beyond epsN), samples
                   that hit the cap under the edit score at most epsL, and rescued samples score at most aR, then
                     accE - accB <= epsN + epsL + DB * aR.
                   A model whose runs rarely hit the cap (small DB) has a small ceiling whatever the edit, unless epsN is large.
   Assumptions are hypotheses of the theorems; whether they hold is an empirical question (measured separately). *)

From Stdlib Require Import Reals Lra Psatz.
Open Scope R_scope.

Definition acc (pNN pNL pLN pLL xNN xNL xLN xLL : R) : R :=
  pNN * xNN + pNL * xNL + pLN * xLN + pLL * xLL.

Theorem gain_identity : forall pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL : R,
  acc pNN pNL pLN pLL eNN eNL eLN eLL - acc pNN pNL pLN pLL bNN bNL bLN bLL =
  pNN * (eNN - bNN) + pNL * (eNL - bNL) + pLN * (eLN - bLN) + pLL * (eLL - bLL).
Proof. intros. unfold acc. ring. Qed.

Theorem loop_rate_law : forall pNN pNL pLN pLL bNN bLL a : R,
  acc pNN pNL pLN pLL bNN 0 a bLL - acc pNN pNL pLN pLL bNN a 0 bLL =
  - a * ((pNL + pLL) - (pLN + pLL)).
Proof. intros. unfold acc. ring. Qed.

Theorem headroom : forall pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL epsN epsL aR : R,
  0 <= pNN -> 0 <= pNL -> 0 <= pLN -> 0 <= pLL -> pNN + pNL + pLN + pLL = 1 ->
  0 <= bNL -> 0 <= bLN -> 0 <= bLL -> 0 <= epsN -> 0 <= epsL ->
  eNN <= bNN + epsN -> eNL <= epsL -> eLL <= epsL -> eLN <= aR ->
  acc pNN pNL pLN pLL eNN eNL eLN eLL - acc pNN pNL pLN pLL bNN bNL bLN bLL
    <= epsN + epsL + (pLN + pLL) * aR + pLL * (- aR).
Proof.
  intros pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL epsN epsL aR
         H1 H2 H3 H4 Hs Hb2 Hb3 Hb4 He1 He2 Hn Hl1 Hl2 Hr.
  rewrite gain_identity.
  assert (A1 : pNN * (eNN - bNN) <= pNN * epsN) by (apply Rmult_le_compat_l; lra).
  assert (A2 : pNL * (eNL - bNL) <= pNL * epsL) by (apply Rmult_le_compat_l; lra).
  assert (A3 : pLN * (eLN - bLN) <= pLN * aR) by (apply Rmult_le_compat_l; lra).
  assert (A4 : pLL * (eLL - bLL) <= pLL * epsL) by (apply Rmult_le_compat_l; lra).
  assert (B1 : pNN * epsN <= epsN) by nra.
  assert (B2 : pNL * epsL + pLL * epsL <= epsL) by nra.
  lra.
Qed.

(* The stated corollary: since pLN <= DB = pLN + pLL and the bound above equals epsN + epsL + pLN * aR,
   accE - accB <= epsN + epsL + DB * aR whenever aR >= 0. *)
Corollary headroom_DB : forall pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL epsN epsL aR : R,
  0 <= pNN -> 0 <= pNL -> 0 <= pLN -> 0 <= pLL -> pNN + pNL + pLN + pLL = 1 ->
  0 <= bNL -> 0 <= bLN -> 0 <= bLL -> 0 <= epsN -> 0 <= epsL -> 0 <= aR ->
  eNN <= bNN + epsN -> eNL <= epsL -> eLL <= epsL -> eLN <= aR ->
  acc pNN pNL pLN pLL eNN eNL eLN eLL - acc pNN pNL pLN pLL bNN bNL bLN bLL
    <= epsN + epsL + (pLN + pLL) * aR.
Proof.
  intros pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL epsN epsL aR
         H1 H2 H3 H4 Hs Hb2 Hb3 Hb4 He1 He2 Ha Hn Hl1 Hl2 Hr.
  pose proof (headroom pNN pNL pLN pLL bNN bNL bLN bLL eNN eNL eLN eLL epsN epsL aR
                H1 H2 H3 H4 Hs Hb2 Hb3 Hb4 He1 He2 Hn Hl1 Hl2 Hr) as H.
  assert (pLL * aR >= 0) by nra.
  lra.
Qed.

Print Assumptions gain_identity.
Print Assumptions headroom.
Print Assumptions headroom_DB.
