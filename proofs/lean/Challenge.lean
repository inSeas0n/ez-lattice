import EzLattice

/-!
# The Theorems of EZ-Lattice, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `List`, `Prod`, `Prop`).
- Each theorem `example` restates all 38 curated headline theorems across all six core paper
  theorem families (`T1`–`T6`, spanning `T1a`–`T1c`, `T2a`–`T2d`, `T3a`–`T3c`, `T4a`–`T4f`,
  `T5a`–`T5c`, and `T6a`–`T6e`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`3` zero-axiom,
  `11` `[propext]`-only, `24` `[propext, Classical.choice, Quot.sound]`; `0` `sorryAx`,
  `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms; `0` `Classical.choice`
  across all `T6` `MaxSimCert` theorems).
-/

namespace EZLattice.Challenge

/-! ## Section 1: Theorem Family T1 — Metadata-Exact EZ Allocation, Schur–Horn Dominance & Bin-Packing Regret -/

section T1
open EZLattice.Allocation

/-! ### T1 Definitions (Definitional Unfolding Checks) -/

example : totalDist [] = 0 := rfl
example (x : BlockChoice) (xs : List BlockChoice) :
    totalDist (x :: xs) = x.dist + totalDist xs := rfl

example : totalBits [] = 0 := rfl
example (x : BlockChoice) (xs : List BlockChoice) :
    totalBits (x :: xs) = (x.payloadBits + x.metaBits) + totalBits xs := rfl

example : totalLB [] = 0 := rfl
example (x : BlockChoice) (xs : List BlockChoice) :
    totalLB (x :: xs) = x.lbTerm + totalLB xs := rfl

example (lam : Int) : LagrangianDom lam [] = True := rfl
example (lam : Int) (x : BlockChoice) (xs : List BlockChoice) :
    LagrangianDom lam (x :: xs) =
      (x.lbTerm ≤ x.dist + lam * (x.payloadBits + x.metaBits) ∧ LagrangianDom lam xs) := rfl

example : sumFirst [] = 0 := rfl
example (v p : Int) (xs : List (Int × Int)) : sumFirst ((v, p) :: xs) = v + sumFirst xs := rfl

example : sumSecond [] = 0 := rfl
example (v p : Int) (xs : List (Int × Int)) : sumSecond ((v, p) :: xs) = p + sumSecond xs := rfl

example : sumProd [] = 0 := rfl
example (v p : Int) (xs : List (Int × Int)) : sumProd ((v, p) :: xs) = v * p + sumProd xs := rfl

example : AntitoneFirstMonotoneSecond [] = True := rfl
example (v p : Int) (xs : List (Int × Int)) :
    AntitoneFirstMonotoneSecond ((v, p) :: xs) =
      ((∀ w q, (w, q) ∈ xs → w ≤ v ∧ p ≤ q) ∧ AntitoneFirstMonotoneSecond xs) := rfl

example : HasStrictAnisotropyPair [] = False := rfl
example (v p : Int) (xs : List (Int × Int)) :
    HasStrictAnisotropyPair ((v, p) :: xs) =
      ((∃ w q, (w, q) ∈ xs ∧ w < v ∧ p < q) ∨ HasStrictAnisotropyPair xs) := rfl

example : sumWeightedDelta [] = 0 := rfl
example (b : BinPackedBand) (bs : List BinPackedBand) :
    sumWeightedDelta (b :: bs) = b.width * b.delta + sumWeightedDelta bs := rfl

example : sumBandDStar [] = 0 := rfl
example (b : BinPackedBand) (bs : List BinPackedBand) :
    sumBandDStar (b :: bs) = b.dStar + sumBandDStar bs := rfl

example : sumBandDAct [] = 0 := rfl
example (b : BinPackedBand) (bs : List BinPackedBand) :
    sumBandDAct (b :: bs) = b.dAct + sumBandDAct bs := rfl

example : sumBandWidths [] = 0 := rfl
example (b : BinPackedBand) (bs : List BinPackedBand) :
    sumBandWidths (b :: bs) = b.width + sumBandWidths bs := rfl

example (lam M : Int) : BandTaylorBound lam M [] = True := rfl
example (lam M : Int) (b : BinPackedBand) (bs : List BinPackedBand) :
    BandTaylorBound lam M (b :: bs) =
      (2 * (b.dAct - b.dStar) ≤
          -(2 * lam) * (b.width * b.delta) + M * (b.width * (b.delta * b.delta))
        ∧ BandTaylorBound lam M bs) := rfl

example (dMaxSq : Int) : BandDeltaBounded dMaxSq [] = True := rfl
example (dMaxSq : Int) (b : BinPackedBand) (bs : List BinPackedBand) :
    BandDeltaBounded dMaxSq (b :: bs) =
      (0 ≤ b.width ∧ b.delta * b.delta ≤ dMaxSq ∧ BandDeltaBounded dMaxSq bs) := rfl

/-! ### T1 Headline Theorems -/

example (lam B_tot : Int) (xs : List BlockChoice)
    (hlam : 0 ≤ lam)
    (hdom : LagrangianDom lam xs)
    (hbudget : totalBits xs ≤ B_tot) :
    totalLB xs - lam * B_tot ≤ totalDist xs :=
  ez_lower_bound_sound lam B_tot xs hlam hdom hbudget

example (p m B_tot : Int) (hm : 0 < m) (hp : p = B_tot) :
    ¬ (p + m ≤ B_tot) :=
  ez_metadata_strictly_tightens_budget p m B_tot hm hp

example (xs : List (Int × Int))
    (hsorted : AntitoneFirstMonotoneSecond xs)
    (hstrict : HasStrictAnisotropyPair xs) :
    (xs.length : Int) * sumProd xs < sumFirst xs * sumSecond xs :=
  schur_horn_svd_dominates_isotropic xs hsorted hstrict

example (v1 v2 : Int) (hne : v1 ≠ v2) :
    4 * v1 * v2 < (v1 + v2) * (v1 + v2) :=
  am_gm_zador_strict_anisotropy v1 v2 hne

example (r1 r2 r3 psi1 psi2 psi3 : Int)
    (h12 : r1 < r2) (h23 : r2 < r3)
    (habove : (r3 - r2) * psi1 + (r2 - r1) * psi3 < (r3 - r1) * psi2) :
    let n1 := r3 - r2
    let n3 := r2 - r1
    0 < n1 ∧ 0 < n3 ∧
    n1 * r1 + n3 * r3 = (n1 + n3) * r2 ∧
    n1 * psi1 + n3 * psi3 < (n1 + n3) * psi2 :=
  lower_convex_hull_timeshare r1 r2 r3 psi1 psi2 psi3 h12 h23 habove

example (lam M dMaxSq : Int) (bs : List BinPackedBand)
    (hM : 0 ≤ M)
    (ht : BandTaylorBound lam M bs)
    (hcancel : sumWeightedDelta bs = 0)
    (hb : BandDeltaBounded dMaxSq bs) :
    2 * (sumBandDAct bs - sumBandDStar bs) ≤ M * (dMaxSq * sumBandWidths bs) :=
  bin_packing_regret_uniform_cap lam M dMaxSq bs hM ht hcancel hb

end T1

/-! ## Section 2: Theorem Family T2 — Composite-Band Unbiasedness, Progressive Pruning, SiftMax & CapCover -/

section T2
open EZLattice.Bounds

/-! ### T2 Definitions (Definitional Unfolding Checks) -/

example (bs : List Int) : dot [] bs = 0 := rfl
example (a : Int) (as : List Int) : dot (a :: as) [] = 0 := rfl
example (a : Int) (as : List Int) (b : Int) (bs : List Int) :
    dot (a :: as) (b :: bs) = a * b + dot as bs := rfl

example (ps vals : List Int) : wSum ps vals = dot ps vals := rfl

example (bs : List Int) : vecAdd [] bs = [] := rfl
example (a : Int) (as : List Int) (b : Int) (bs : List Int) :
    vecAdd (a :: as) (b :: bs) = (a + b) :: vecAdd as bs := rfl

example (bs : List Int) : vecMul [] bs = [] := rfl
example (a : Int) (as : List Int) (b : Int) (bs : List Int) :
    vecMul (a :: as) (b :: bs) = (a * b) :: vecMul as bs := rfl

example : sumTrue [] = 0 := rfl
example (b : BandReading) (bs : List BandReading) :
    sumTrue (b :: bs) = b.trueVal + sumTrue bs := rfl

example : sumReadUCB [] = 0 := rfl
example (b : BandReading) (bs : List BandReading) :
    sumReadUCB (b :: bs) = (b.estVal + b.errRad) + sumReadUCB bs := rfl

example : sumUnreadCS [] = 0 := rfl
example (b : BandReading) (bs : List BandReading) :
    sumUnreadCS (b :: bs) = b.csBound + sumUnreadCS bs := rfl

example : BandsValid [] = True := rfl
example (b : BandReading) (bs : List BandReading) :
    BandsValid (b :: bs) = (b.trueVal ≤ b.estVal + b.errRad ∧ BandsValid bs) := rfl

example : UnreadValid [] = True := rfl
example (b : BandReading) (bs : List BandReading) :
    UnreadValid (b :: bs) = (b.trueVal ≤ b.csBound ∧ UnreadValid bs) := rfl

example : PairwiseLe [] = True := rfl
example (p d : Int) (xs : List (Int × Int)) :
    PairwiseLe ((p, d) :: xs) = (p ≤ d ∧ PairwiseLe xs) := rfl

example : sumFst [] = 0 := rfl
example (p d : Int) (xs : List (Int × Int)) : sumFst ((p, d) :: xs) = p + sumFst xs := rfl

example : sumSnd [] = 0 := rfl
example (p d : Int) (xs : List (Int × Int)) : sumSnd ((p, d) :: xs) = d + sumSnd xs := rfl

example (init : Int) : pairListMaxTrue init [] = init := rfl
example (init t u : Int) (xs : List (Int × Int)) :
    pairListMaxTrue init ((t, u) :: xs) = max t (pairListMaxTrue init xs) := rfl

example (init : Int) : pairListMaxUB init [] = init := rfl
example (init t u : Int) (xs : List (Int × Int)) :
    pairListMaxUB init ((t, u) :: xs) = max u (pairListMaxUB init xs) := rfl

example : AllLe [] = True := rfl
example (t u : Int) (xs : List (Int × Int)) : AllLe ((t, u) :: xs) = (t ≤ u ∧ AllLe xs) := rfl

example (init : Int) : maxSimTrue init [] = 0 := rfl
example (init : Int) (row : List (Int × Int)) (rows : List (List (Int × Int))) :
    maxSimTrue init (row :: rows) = pairListMaxTrue init row + maxSimTrue init rows := rfl

example (init : Int) : maxSimUB init [] = 0 := rfl
example (init : Int) (row : List (Int × Int)) (rows : List (List (Int × Int))) :
    maxSimUB init (row :: rows) = pairListMaxUB init row + maxSimUB init rows := rfl

example : AllRowsLe [] = True := rfl
example (row : List (Int × Int)) (rows : List (List (Int × Int))) :
    AllRowsLe (row :: rows) = (AllLe row ∧ AllRowsLe rows) := rfl

example : AllNonneg [] = True := rfl
example (r : Int) (rs : List Int) : AllNonneg (r :: rs) = (0 ≤ r ∧ AllNonneg rs) := rfl

example : sumRad [] = 0 := rfl
example (r : Int) (rs : List Int) : sumRad (r :: rs) = r + sumRad rs := rfl

example : sumSqRad [] = 0 := rfl
example (r : Int) (rs : List Int) : sumSqRad (r :: rs) = r * r + sumSqRad rs := rfl

/-! ### T2 Headline Theorems -/

example (ps e1 e2 : List Int) (W s1 s2 : Int)
    (h1 : ps.length = e1.length) (h2 : e1.length = e2.length)
    (hu1 : wSum ps e1 = W * s1) (hu2 : wSum ps e2 = W * s2) :
    wSum ps (vecAdd e1 e2) = W * (s1 + s2) :=
  composite_band_ip_unbiased ps e1 e2 W s1 s2 h1 h2 hu1 hu2

example (ps e1 e2 : List Int)
    (h1 : ps.length = e1.length) (h2 : e1.length = e2.length)
    (huncorr : wSum ps (vecMul e1 e2) = 0) :
    wSum ps (vecMul (vecAdd e1 e2) (vecAdd e1 e2)) =
      wSum ps (vecMul e1 e1) + wSum ps (vecMul e2 e2) :=
  orthogonal_band_variance_additive ps e1 e2 h1 h2 huncorr

example
    (readB unreadB : List BandReading)
    (trueTail tailCS tau : Int)
    (hread : BandsValid readB)
    (hunread : UnreadValid unreadB)
    (htail : trueTail ≤ tailCS)
    (hprune : sumReadUCB readB + sumUnreadCS unreadB + tailCS < tau) :
    sumTrue readB + sumTrue unreadB + trueTail < tau :=
  progressive_band_ucb_sound readB unreadB trueTail tailCS tau hread hunread htail hprune

example (stages : List (Int × Int)) (delta : Int)
    (hle : PairwiseLe stages)
    (halloc : sumSnd stages ≤ delta) :
    sumFst stages ≤ delta :=
  bonferroni_band_union_bound stages delta hle halloc

example (init tau : Int) (docRows : List (List (Int × Int)))
    (hrows : AllRowsLe docRows)
    (hprune : maxSimUB init docRows < tau) :
    maxSimTrue init docRows < tau :=
  siftmax_maxsim_ub_sound init tau docRows hrows hprune

example
    (ipAct ipHatAct ipTail errCov tailCS tau : Int)
    (hcov : ipAct - ipHatAct ≤ errCov)
    (htail : ipTail ≤ tailCS)
    (hmember : tau ≤ ipAct + ipTail) :
    tau - errCov - tailCS ≤ ipHatAct :=
  capcover_zero_fn_sound ipAct ipHatAct ipTail errCov tailCS tau hcov htail hmember

example (rs : List Int) (h : AllNonneg rs) :
    sumSqRad rs ≤ sumRad rs * sumRad rs :=
  composite_band_l2_le_l1_sq rs h

end T2

/-! ## Section 3: Theorem Family T3 — Offline-Fused Basis Folding, Pythagorean Tail & OOD Logit Ceiling -/

section T3
open EZLattice.Safety

/-! ### T3 Definitions (Definitional Unfolding Checks) -/

example (bs : List Int) : dot [] bs = 0 := rfl
example (a : Int) (as : List Int) (b : Int) (bs : List Int) :
    dot (a :: as) (b :: bs) = a * b + dot as bs := rfl

example (x : List Int) : normSq x = dot x x := rfl

example (s : Int) (T : List Int → List Int) :
    IsScaledOrth s T = (∀ x y, dot (T x) (T y) = s * dot x y) := rfl

example (bys : List (List Int)) : dotBlocks [] bys = 0 := rfl
example (bx : List Int) (bxs : List (List Int)) (by_ : List Int) (bys : List (List Int)) :
    dotBlocks (bx :: bxs) (by_ :: bys) = dot bx by_ + dotBlocks bxs bys := rfl

example (bxs : List (List Int)) : applyBlkDiag [] bxs = [] := rfl
example (f : List Int → List Int) (fs : List (List Int → List Int))
    (bx : List Int) (bxs : List (List Int)) :
    applyBlkDiag (f :: fs) (bx :: bxs) = f bx :: applyBlkDiag fs bxs := rfl

example (s : Int) : AllBlocksScaledOrth s [] = True := rfl
example (s : Int) (f : List Int → List Int) (fs : List (List Int → List Int)) :
    AllBlocksScaledOrth s (f :: fs) = (IsScaledOrth s f ∧ AllBlocksScaledOrth s fs) := rfl

example {V W : Type} (sv : LinSpace V) (sw : LinSpace W) (F : V → W) :
    IsLinear sv sw F =
      (F sv.zero = sw.zero ∧
        (∀ u v, F (sv.add u v) = sw.add (F u) (F v)) ∧
        (∀ a u, F (sv.smul a u) = sw.smul a (F u))) := rfl

example {V : Type} (sv : LinSpace V) : attnWeightedSum sv [] = sv.zero := rfl
example {V : Type} (sv : LinSpace V) (alpha : Int) (v : V) (rest : List (Int × V)) :
    attnWeightedSum sv ((alpha, v) :: rest) =
      sv.add (sv.smul alpha v) (attnWeightedSum sv rest) := rfl

example (z : Int) : absInt z = (z.natAbs : Int) := rfl

example (halfStep : Int) : CoordErrBounded halfStep [] = True := rfl
example (halfStep q k khat : Int) (xs : List (Int × Int × Int)) :
    CoordErrBounded halfStep ((q, k, khat) :: xs) =
      (absInt (k - khat) ≤ halfStep ∧ CoordErrBounded halfStep xs) := rfl

example : topDotErr [] = 0 := rfl
example (q k khat : Int) (xs : List (Int × Int × Int)) :
    topDotErr ((q, k, khat) :: xs) = q * (k - khat) + topDotErr xs := rfl

example : topQL1 [] = 0 := rfl
example (q k khat : Int) (xs : List (Int × Int × Int)) :
    topQL1 ((q, k, khat) :: xs) = absInt q + topQL1 xs := rfl

example (c s x y : Int) : rope2 c s (x, y) = (c * x - s * y, s * x + c * y) := rfl
example (p q : Int × Int) : dot2 p q = p.1 * q.1 + p.2 * q.2 := rfl

example : splitKDenom [] = 0 := rfl
example (a z v : Int) (ts : List (Int × Int × Int)) :
    splitKDenom ((a, z, v) :: ts) = a * z + splitKDenom ts := rfl

example : splitKNum [] = 0 := rfl
example (a z v : Int) (ts : List (Int × Int × Int)) :
    splitKNum ((a, z, v) :: ts) = a * v + splitKNum ts := rfl

example (c : Int) : AllTilesConst c [] = True := rfl
example (c a z v : Int) (ts : List (Int × Int × Int)) :
    AllTilesConst c ((a, z, v) :: ts) = (v = z * c ∧ AllTilesConst c ts) := rfl

/-! ### T3 Headline Theorems -/

example
    (sU sH : Int)
    (U_split : List Int → List (List Int))
    (H_blocks : List (List Int → List Int))
    (hU : ∀ x y, dotBlocks (U_split x) (U_split y) = sU * dot x y)
    (hH : AllBlocksScaledOrth sH H_blocks)
    (hlen : ∀ x, H_blocks.length = (U_split x).length) :
    ∀ q x,
      dotBlocks (applyBlkDiag H_blocks (U_split q)) (applyBlkDiag H_blocks (U_split x)) =
        (sH * sU) * dot q x :=
  fused_orth_inner_product_invariant sU sH U_split H_blocks hU hH hlen

example
    (x_act x_tail : List Int) (x : List Int)
    (horth : dot x_act x_act + dot x_tail x_tail = dot x x) :
    normSq x_tail = normSq x - normSq x_act :=
  pythagorean_tail_energy_exact x_act x_tail x horth

example
    {H V O : Type} (sv : LinSpace V)
    (W_V : H → V) (W_O : V → O)
    (P P_inv : V → V)
    (hP_lin : IsLinear sv sv P)
    (hinv : ∀ v, P_inv (P v) = v)
    (tokens : List (Int × H)) :
    let W_V_fold : H → V := fun h => P (W_V h)
    let W_O_fold : V → O := fun z => W_O (P_inv z)
    W_O_fold (attnWeightedSum sv (tokens.map (fun p => (p.1, W_V_fold p.2)))) =
      W_O (attnWeightedSum sv (tokens.map (fun p => (p.1, W_V p.2)))) :=
  value_wo_wv_fold_exact sv W_V W_O P P_inv hP_lin hinv tokens

example (halfStep : Int) (coords : List (Int × Int × Int))
    (herr : CoordErrBounded halfStep coords) :
    absInt (topDotErr coords) ≤ halfStep * topQL1 coords :=
  top_r_l1_deterministic_bound halfStep coords herr

example
    (eTop eBands eTailDrop eTailFB : Int)
    (epsTop epsBands qTailNorm tailNorm tauOOD epsFB : Int)
    (hqnn : 0 ≤ qTailNorm)
    (htop : absInt eTop ≤ epsTop)
    (hbands : absInt eBands ≤ epsBands)
    (hcsDrop : absInt eTailDrop ≤ qTailNorm * tailNorm)
    (hfb : absInt eTailFB ≤ epsFB)
    (hfbSafe : epsFB ≤ qTailNorm * tauOOD) :
    let eTail := if tailNorm ≤ tauOOD then eTailDrop else eTailFB
    absInt (eTop + eBands + eTail) ≤ epsTop + epsBands + qTailNorm * tauOOD :=
  top_r_and_ood_tail_logit_bound eTop eBands eTailDrop eTailFB epsTop epsBands
    qTailNorm tailNorm tauOOD epsFB hqnn htop hbands hcsDrop hfb hfbSafe

example (c s qx qy kx ky mux muy : Int) :
    let norm2 := c * c + s * s
    rope2 c (-s) (rope2 c s (kx, ky)) = (norm2 * kx, norm2 * ky) ∧
    dot2 (rope2 c s (qx, qy)) (rope2 c s ((kx - mux) + mux, (ky - muy) + muy)) =
      norm2 * dot2 (qx, qy) (kx, ky) :=
  rope_orth_preserves_centered_dot c s qx qy kx ky mux muy

example (c : Int) (tiles : List (Int × Int × Int))
    (hconst : AllTilesConst c tiles) :
    splitKNum tiles = splitKDenom tiles * c :=
  splitk_weighted_merge_exact c tiles hconst

end T3

/-! ## Section 4: Theorem Family T4 — v2.0 GQA Metric Folding, Bijective NV-E8, Whole-Pair RoPE & On-Chip FWHT -/

section T4
open EZLattice.MetricFolding

/-! ### T4 Definitions (Definitional Unfolding Checks) -/

example {V W : Type} (sv : LinSpace V) (sw : LinSpace W) (F : V → W) :
    IsLinear sv sw F =
      (F sv.zero = sw.zero ∧
        (∀ u v, F (sv.add u v) = sw.add (F u) (F v)) ∧
        (∀ a u, F (sv.smul a u) = sw.smul a (F u))) := rfl

example {V : Type} (sv : LinSpace V) : attnWeightedSum sv [] = sv.zero := rfl
example {V : Type} (sv : LinSpace V) (alpha : Int) (v : V) (rest : List (Int × V)) :
    attnWeightedSum sv ((alpha, v) :: rest) =
      sv.add (sv.smul alpha v) (attnWeightedSum sv rest) := rfl

example {X V Y : Type} (sv : LinSpace V) (W_V : X → V) :
    evalGQAGroup (Y := Y) sv W_V [] = [] := rfl
example {X V Y : Type} (sv : LinSpace V) (W_V : X → V)
    (W_O : V → Y) (toks : List (Int × X)) (rest : List ((V → Y) × List (Int × X))) :
    evalGQAGroup sv W_V ((W_O, toks) :: rest) =
      W_O (attnWeightedSum sv (toks.map (fun p => (p.1, W_V p.2)))) ::
        evalGQAGroup sv W_V rest := rfl

example : sumInt [] = 0 := rfl
example (x : Int) (xs : List Int) : sumInt (x :: xs) = x + sumInt xs := rfl

example : AllNonneg [] = True := rfl
example (x : Int) (xs : List Int) : AllNonneg (x :: xs) = (0 ≤ x ∧ AllNonneg xs) := rfl

example (bs : List Int) : vecAdd [] bs = [] := rfl
example (a : Int) (as : List Int) (b : Int) (bs : List Int) :
    vecAdd (a :: as) (b :: bs) = (a + b) :: vecAdd as bs := rfl

example (bs : List Int) : vecSub [] bs = [] := rfl
example (a : Int) (as : List Int) (b : Int) (bs : List Int) :
    vecSub (a :: as) (b :: bs) = (a - b) :: vecSub as bs := rfl

example (s : Int) : vecScale s [] = [] := rfl
example (s a : Int) (as : List Int) : vecScale s (a :: as) = (s * a) :: vecScale s as := rfl

example (bs : List Int) : dot [] bs = 0 := rfl
example (a : Int) (as : List Int) (b : Int) (bs : List Int) :
    dot (a :: as) (b :: bs) = a * b + dot as bs := rfl

example (x : List Int) : normSq x = dot x x := rfl

example : ropeTailNormSqBase [] = 0 := rfl
example (c s x y : Int) (rest : List (Int × Int × Int × Int)) :
    ropeTailNormSqBase ((c, s, x, y) :: rest) = (x * x + y * y) + ropeTailNormSqBase rest := rfl

example : ropeTailNormSqRot [] = 0 := rfl
example (c s x y : Int) (rest : List (Int × Int × Int × Int)) :
    ropeTailNormSqRot ((c, s, x, y) :: rest) =
      ((c * x - s * y) * (c * x - s * y) + (s * x + c * y) * (s * x + c * y)) +
        ropeTailNormSqRot rest := rfl

example (scaleSq : Int) : AllPairsUnit scaleSq [] = True := rfl
example (scaleSq c s x y : Int) (rest : List (Int × Int × Int × Int)) :
    AllPairsUnit scaleSq ((c, s, x, y) :: rest) =
      (c * c + s * s = scaleSq ∧ AllPairsUnit scaleSq rest) := rfl

/-! ### T4 Headline Theorems -/

example {X V Z Y : Type}
    (sv : LinSpace V) (sz : LinSpace Z)
    (W_V : X → V)
    (A : V → Z) (Ainv : Z → V)
    (hA : IsLinear sv sz A)
    (hinv : ∀ v, Ainv (A v) = v)
    (group : List ((V → Y) × List (Int × X))) :
    let W_V_fold := fun x => A (W_V x)
    let foldedGroup := group.map (fun q => ((fun z => q.1 (Ainv z)), q.2))
    evalGQAGroup sz W_V_fold foldedGroup = evalGQAGroup sv W_V group :=
  gqa_invertible_fold_group_exact sv sz W_V A Ainv hA hinv group

example
    (zErr lam invNormSq : Int) (headErrs : List Int)
    (hnn : AllNonneg headErrs)
    (hdecomp : zErr = sumInt headErrs + lam * invNormSq)
    (hlam : 0 ≤ lam)
    (hinv : 0 ≤ invNormSq) :
    sumInt headErrs ≤ zErr ∧ ∀ e, e ∈ headErrs → e ≤ zErr :=
  tikhonov_multi_head_sum_bound zErr lam invNormSq headErrs hnn hdecomp hlam hinv

example
    (q : Int) (u c : List Int) (Q_coarse : List Int → List Int)
    (hlen : u.length = c.length)
    (hcov : Q_coarse (vecSub u (vecScale q c)) = vecSub (Q_coarse u) c)
    (hinCell : Q_coarse u = List.replicate u.length 0) :
    vecSub (vecSub u (vecScale q c)) (vecScale q (Q_coarse (vecSub u (vecScale q c)))) = u :=
  shifted_voronoi_coset_roundtrip_exact q u c Q_coarse hlen hcov hinCell

example
    (r2 step2 : List Int)
    (hlen : r2.length = step2.length)
    (horth : dot r2 step2 = 0) :
    normSq (vecAdd r2 step2) = normSq r2 + normSq step2 ∧
      normSq r2 ≤ normSq (vecAdd r2 step2) :=
  residual_two_stage_pythagorean_contraction r2 step2 hlen horth

example
    (pageSize pos1 pos2 : Nat)
    (hp : 0 < pageSize) :
    (pos1 / pageSize) * pageSize + (pos1 % pageSize) = pos1 ∧
    pos1 % pageSize < pageSize ∧
    ((pos1 / pageSize = pos2 / pageSize ∧ pos1 % pageSize = pos2 % pageSize) ↔ pos1 = pos2) :=
  paged_token_address_bijection pageSize pos1 pos2 hp

example
    (scaleSq : Int) (pairs : List (Int × Int × Int × Int))
    (hunit : AllPairsUnit scaleSq pairs) :
    ropeTailNormSqRot pairs = scaleSq * ropeTailNormSqBase pairs :=
  rope_whole_pair_tail_norm_invariant scaleSq pairs hunit

example (c s qa qb ma mb ra rb : Int) :
    qa * (c * (ma + ra) - s * (mb + rb)) + qb * (s * (ma + ra) + c * (mb + rb)) =
      ((qa * ma + qb * mb) * c + (qb * ma - qa * mb) * s) +
      (qa * (c * ra - s * rb) + qb * (s * ra + c * rb)) :=
  rope_mean_separation_pair_exact c s qa qb ma mb ra rb

example {V : Type}
    (sv : LinSpace V)
    (H H_inv : V → V)
    (hH : IsLinear sv sv H)
    (hinv : ∀ v, H_inv (H v) = v)
    (tokens : List (Int × V)) :
    H_inv (attnWeightedSum sv (tokens.map (fun p => (p.1, H p.2)))) =
      attnWeightedSum sv tokens :=
  fused_fwht_value_invariance sv H H_inv hH hinv tokens

end T4

/-! ## Section 5: Theorem Family T5 — `.ezkv` v1 Binary Container Alignment, Band Budget & Non-Vacuity -/

section T5
open EZLattice.EzKvInterop

/-! ### T5 Definitions (Definitional Unfolding Checks) -/

example : ezkvHeaderBytes = 64 := rfl
example : ezkvDigestBytes = 32 := rfl

example (headDim : Nat) :
    ezkvEntryBytes headDim = 4 * headDim + headDim / 2 + 1 + 4 := rfl

example (l : EzKvLayout) :
    ezkvPayloadBytes l = l.numLayers * l.numKvHeads * ezkvEntryBytes l.headDim := rfl

example (l : EzKvLayout) :
    ezkvTotalFileBytes l = ezkvHeaderBytes + ezkvPayloadBytes l + ezkvDigestBytes := rfl

example (b : EzKvBandBudget) :
    ezkvKeyBytes b = b.kTopBytes + b.kNvE8Bytes + b.kE8qBytes := rfl

example (b : EzKvBandBudget) :
    ezkvValBytes b = b.vNvE8Bytes + b.vResidBytes := rfl

example (b : EzKvBandBudget) :
    ezkvTotalHeadTokBytes b = ezkvKeyBytes b + ezkvValBytes b := rfl

example :
    profile1Budget =
      { kTopBytes := 9, kNvE8Bytes := 13, kE8qBytes := 9, vNvE8Bytes := 33, vResidBytes := 0 } := rfl

example :
    profile2Budget =
      { kTopBytes := 17, kNvE8Bytes := 29, kE8qBytes := 0, vNvE8Bytes := 33, vResidBytes := 17 } := rfl

example (headDim : Nat) : fp16HeadTokBytes headDim = 4 * headDim := rfl

example (l : EzKvLayout) (numPairs : Nat) :
    EzKvHeaderAligned l numPairs =
      (0 < l.numLayers ∧ 0 < l.numKvHeads ∧ 0 < numPairs ∧ numPairs ≤ 256 ∧ l.headDim = 2 * numPairs) := rfl

example :
    qwen3EzKvLayout = { numLayers := 28, numKvHeads := 8, headDim := 128 } := rfl

/-! ### T5 Headline Theorems -/

example (numTokens : Nat) (b : EzKvBandBudget) :
    numTokens * ezkvTotalHeadTokBytes b =
      numTokens * ezkvKeyBytes b + numTokens * ezkvValBytes b ∧
    ezkvKeyBytes profile1Budget = 31 ∧
    ezkvValBytes profile1Budget = 33 ∧
    ezkvTotalHeadTokBytes profile1Budget = 64 ∧
    8 * (numTokens * ezkvTotalHeadTokBytes profile1Budget) = numTokens * fp16HeadTokBytes 128 ∧
    ezkvKeyBytes profile2Budget = 46 ∧
    ezkvValBytes profile2Budget = 50 ∧
    ezkvTotalHeadTokBytes profile2Budget = 96 ∧
    16 * (numTokens * ezkvTotalHeadTokBytes profile2Budget) =
      3 * (numTokens * fp16HeadTokBytes 128) :=
  ezkv_band_budget_exact numTokens b

example (l : EzKvLayout) (p : Nat)
    (h : EzKvHeaderAligned l p) :
    2 * (l.headDim / 2) = l.headDim ∧
    l.headDim % 2 = 0 ∧
    ezkvEntryBytes l.headDim = 9 * p + 5 ∧
    ezkvTotalFileBytes l =
      ezkvHeaderBytes + ezkvDigestBytes + l.numLayers * l.numKvHeads * (9 * p + 5) ∧
    ezkvHeaderBytes + ezkvDigestBytes < ezkvTotalFileBytes l ∧
    (∀ r, r < p → r < l.headDim ∧ r + p < l.headDim ∧ r ≠ r + p) :=
  ezkv_header_alignment_sound l p h

example :
    ∃ (l : EzKvLayout) (p : Nat),
      EzKvHeaderAligned l p ∧
      ezkvEntryBytes l.headDim = 581 ∧
      ezkvPayloadBytes l = 130144 ∧
      ezkvTotalFileBytes l = 130240 ∧
      ezkvTotalHeadTokBytes profile1Budget = 64 :=
  ezkv_non_vacuity_witness

end T5

/-! ## Section 6: Theorem Family T6 — v2.2 Certified `MaxSim + LITHE + KeyWi` Pruning Soundness -/

section T6
open EZLattice.MaxSimCert

/-! ### T6 Definitions (Definitional Unfolding Checks) -/

example (z : Int) : absInt z = (z.natAbs : Int) := rfl

example : TokensBoundValid [] = True := rfl
example (t : TokenEval) (ts : List TokenEval) :
    TokensBoundValid (t :: ts) =
      (0 ≤ t.errBound ∧ absInt (t.exactDot - t.approxDot) ≤ t.errBound ∧ TokensBoundValid ts) := rfl

example (best : Int) : maxSimRowExact best [] = best := rfl
example (best : Int) (t : TokenEval) (ts : List TokenEval) :
    maxSimRowExact best (t :: ts) = maxSimRowExact (max best t.exactDot) ts := rfl

example (best : Int) : maxSimRowPruned best [] = best := rfl
example (best : Int) (t : TokenEval) (ts : List TokenEval) :
    maxSimRowPruned best (t :: ts) =
      (if t.approxDot + t.errBound ≤ best then
         maxSimRowPruned best ts
       else
         maxSimRowPruned (max best t.exactDot) ts) := rfl

example : docMaxSim [] = 0 := rfl
example (r : QueryRowSummary) (rs : List QueryRowSummary) :
    docMaxSim (r :: rs) = r.rowMax + docMaxSim rs := rfl

example : docUpperSum [] = 0 := rfl
example (r : QueryRowSummary) (rs : List QueryRowSummary) :
    docUpperSum (r :: rs) = r.rowUpper + docUpperSum rs := rfl

example : AllRowsBounded [] = True := rfl
example (r : QueryRowSummary) (rs : List QueryRowSummary) :
    AllRowsBounded (r :: rs) = (r.rowMax ≤ r.rowUpper ∧ AllRowsBounded rs) := rfl

example {V : Type} (ip : V → V → Int) (d : Int) (T : V → V) :
    IsScaledOrth ip d T = (∀ x y, ip (T x) (T y) = d * ip x y) := rfl

example {V : Type} (ip : V → V → Int) (q d0 : V) :
    rowMaxIp ip q d0 [] = ip q d0 := rfl
example {V : Type} (ip : V → V → Int) (q d0 d1 : V) (ds : List V) :
    rowMaxIp ip q d0 (d1 :: ds) = max (ip q d0) (rowMaxIp ip q d1 ds) := rfl

example {V : Type} (ip : V → V → Int) (d0 : V) (ds : List V) :
    docMaxSimIp ip [] d0 ds = 0 := rfl
example {V : Type} (ip : V → V → Int) (q : V) (qs : List V) (d0 : V) (ds : List V) :
    docMaxSimIp ip (q :: qs) d0 ds = rowMaxIp ip q d0 ds + docMaxSimIp ip qs d0 ds := rfl

example (a b : Vec4) :
    dot4 a b = a.x0 * b.x0 + a.x1 * b.x1 + a.x2 * b.x2 + a.x3 * b.x3 := rfl

example (si0 si1 so0 so1 : Int) (v : Vec4) :
    twinHadamard4 si0 si1 so0 so1 v =
      { x0 := so0 * (si0 * v.x0 + si1 * v.x1)
        x1 := so1 * (si0 * v.x0 - si1 * v.x1)
        x2 := so0 * (si0 * v.x2 + si1 * v.x3)
        x3 := so1 * (si0 * v.x2 - si1 * v.x3) } := rfl

/-! ### T6 Headline Theorems -/

example (s s_hat eps best : Int)
    (heps : 0 ≤ eps)
    (herr : absInt (s - s_hat) ≤ eps)
    (hprune : s_hat + eps ≤ best) :
    max best s = best :=
  maxsim_token_prune_sound s s_hat eps best heps herr hprune

example (best : Int) (toks : List TokenEval)
    (hvalid : TokensBoundValid toks) :
    maxSimRowPruned best toks = maxSimRowExact best toks :=
  maxsim_token_list_prune_sound best toks hvalid

example (rows : List QueryRowSummary) (tau_k : Int)
    (hrows : AllRowsBounded rows)
    (hexit : docUpperSum rows ≤ tau_k) :
    docMaxSim rows ≤ tau_k :=
  maxsim_doc_early_exit_sound rows tau_k hrows hexit

example (scored remaining : List QueryRowSummary) (tau_k : Int)
    (hrem : AllRowsBounded remaining)
    (hexit : docMaxSim scored + docUpperSum remaining ≤ tau_k) :
    docMaxSim (scored ++ remaining) ≤ tau_k :=
  maxsim_doc_progressive_early_exit_sound scored remaining tau_k hrem hexit

example {V : Type} (ip : V → V → Int) (d : Int) (T : V → V)
    (hd : 0 < d)
    (hT : IsScaledOrth ip d T) :
    (∀ q x, ip (T q) (T x) = d * ip q x) ∧
    (∀ q x y, (ip (T q) (T x) ≤ ip (T q) (T y) ↔ ip q x ≤ ip q y) ∧
              (ip (T q) (T x) < ip (T q) (T y) ↔ ip q x < ip q y)) ∧
    (∀ qs d0 ds, docMaxSimIp ip (qs.map T) (T d0) (ds.map T) = d * docMaxSimIp ip qs d0 ds) ∧
    (∀ qs a0 as_ b0 bs,
      (docMaxSimIp ip (qs.map T) (T a0) (as_.map T) ≤ docMaxSimIp ip (qs.map T) (T b0) (bs.map T) ↔
        docMaxSimIp ip qs a0 as_ ≤ docMaxSimIp ip qs b0 bs) ∧
      (docMaxSimIp ip (qs.map T) (T a0) (as_.map T) < docMaxSimIp ip (qs.map T) (T b0) (bs.map T) ↔
        docMaxSimIp ip qs a0 as_ < docMaxSimIp ip qs b0 bs)) :=
  maxsim_lithe_invariance_exact ip d T hd hT

example (si0 si1 so0 so1 : Int)
    (hsi0 : si0 * si0 = 1) (hsi1 : si1 * si1 = 1)
    (hso0 : so0 * so0 = 1) (hso1 : so1 * so1 = 1) :
    IsScaledOrth dot4 2 (twinHadamard4 si0 si1 so0 so1) :=
  twinHadamard4_is_scaled_orth si0 si1 so0 so1 hsi0 hsi1 hso0 hso1

example :
    let T := twinHadamard4 1 (-1) (-1) 1
    TokensBoundValid witnessToks ∧
    maxSimRowPruned 0 witnessToks = 15 ∧
    maxSimRowExact 0 witnessToks = 15 ∧
    AllRowsBounded witnessRows ∧
    docUpperSum witnessRows ≤ 11 ∧
    docMaxSim witnessRows ≤ 11 ∧
    dot4 (T { x0 := 2, x1 := 1, x2 := 0, x3 := 1 }) (T witnessDocA0) =
      2 * dot4 { x0 := 2, x1 := 1, x2 := 0, x3 := 1 } witnessDocA0 ∧
    docMaxSimIp dot4 witnessQ witnessDocA0 witnessDocAs = 3 ∧
    docMaxSimIp dot4 witnessQ witnessDocB0 witnessDocBs = 8 ∧
    docMaxSimIp dot4 (witnessQ.map T) (T witnessDocA0) (witnessDocAs.map T) = 6 ∧
    docMaxSimIp dot4 (witnessQ.map T) (T witnessDocB0) (witnessDocBs.map T) = 16 :=
  maxsim_concrete_non_vacuity_witness

end T6

/-! ## Section 7: Strict `#guard_msgs` Axiom Pins (38/38 Audited Headline Theorems) -/

/-- info: 'EZLattice.Allocation.ez_lower_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Allocation.ez_lower_bound_sound

/-- info: 'EZLattice.Allocation.ez_metadata_strictly_tightens_budget' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Allocation.ez_metadata_strictly_tightens_budget

/-- info: 'EZLattice.Allocation.schur_horn_svd_dominates_isotropic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Allocation.schur_horn_svd_dominates_isotropic

/-- info: 'EZLattice.Allocation.am_gm_zador_strict_anisotropy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Allocation.am_gm_zador_strict_anisotropy

/-- info: 'EZLattice.Allocation.lower_convex_hull_timeshare' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Allocation.lower_convex_hull_timeshare

/-- info: 'EZLattice.Allocation.bin_packing_regret_uniform_cap' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Allocation.bin_packing_regret_uniform_cap

/-- info: 'EZLattice.Bounds.composite_band_ip_unbiased' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Bounds.composite_band_ip_unbiased

/-- info: 'EZLattice.Bounds.orthogonal_band_variance_additive' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Bounds.orthogonal_band_variance_additive

/-- info: 'EZLattice.Bounds.progressive_band_ucb_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Bounds.progressive_band_ucb_sound

/-- info: 'EZLattice.Bounds.bonferroni_band_union_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Bounds.bonferroni_band_union_bound

/-- info: 'EZLattice.Bounds.siftmax_maxsim_ub_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Bounds.siftmax_maxsim_ub_sound

/-- info: 'EZLattice.Bounds.capcover_zero_fn_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Bounds.capcover_zero_fn_sound

/-- info: 'EZLattice.Bounds.composite_band_l2_le_l1_sq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Bounds.composite_band_l2_le_l1_sq

/-- info: 'EZLattice.Safety.fused_orth_inner_product_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Safety.fused_orth_inner_product_invariant

/-- info: 'EZLattice.Safety.pythagorean_tail_energy_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Safety.pythagorean_tail_energy_exact

/-- info: 'EZLattice.Safety.value_wo_wv_fold_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Safety.value_wo_wv_fold_exact

/-- info: 'EZLattice.Safety.top_r_l1_deterministic_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Safety.top_r_l1_deterministic_bound

/-- info: 'EZLattice.Safety.top_r_and_ood_tail_logit_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Safety.top_r_and_ood_tail_logit_bound

/-- info: 'EZLattice.Safety.rope_orth_preserves_centered_dot' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Safety.rope_orth_preserves_centered_dot

/-- info: 'EZLattice.Safety.splitk_weighted_merge_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.Safety.splitk_weighted_merge_exact

/-- info: 'EZLattice.MetricFolding.gqa_invertible_fold_group_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.gqa_invertible_fold_group_exact

/-- info: 'EZLattice.MetricFolding.tikhonov_multi_head_sum_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.tikhonov_multi_head_sum_bound

/-- info: 'EZLattice.MetricFolding.shifted_voronoi_coset_roundtrip_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.shifted_voronoi_coset_roundtrip_exact

/-- info: 'EZLattice.MetricFolding.residual_two_stage_pythagorean_contraction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.residual_two_stage_pythagorean_contraction

/-- info: 'EZLattice.MetricFolding.paged_token_address_bijection' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.paged_token_address_bijection

/-- info: 'EZLattice.MetricFolding.rope_whole_pair_tail_norm_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.rope_whole_pair_tail_norm_invariant

/-- info: 'EZLattice.MetricFolding.rope_mean_separation_pair_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.rope_mean_separation_pair_exact

/-- info: 'EZLattice.MetricFolding.fused_fwht_value_invariance' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MetricFolding.fused_fwht_value_invariance

/-- info: 'EZLattice.EzKvInterop.ezkv_band_budget_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.EzKvInterop.ezkv_band_budget_exact

/-- info: 'EZLattice.EzKvInterop.ezkv_header_alignment_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.EzKvInterop.ezkv_header_alignment_sound

/-- info: 'EZLattice.EzKvInterop.ezkv_non_vacuity_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.EzKvInterop.ezkv_non_vacuity_witness

/-- info: 'EZLattice.MaxSimCert.maxsim_token_prune_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MaxSimCert.maxsim_token_prune_sound

/-- info: 'EZLattice.MaxSimCert.maxsim_token_list_prune_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MaxSimCert.maxsim_token_list_prune_sound

/-- info: 'EZLattice.MaxSimCert.maxsim_doc_early_exit_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MaxSimCert.maxsim_doc_early_exit_sound

/-- info: 'EZLattice.MaxSimCert.maxsim_doc_progressive_early_exit_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MaxSimCert.maxsim_doc_progressive_early_exit_sound

/-- info: 'EZLattice.MaxSimCert.maxsim_lithe_invariance_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MaxSimCert.maxsim_lithe_invariance_exact

/-- info: 'EZLattice.MaxSimCert.twinHadamard4_is_scaled_orth' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MaxSimCert.twinHadamard4_is_scaled_orth

/-- info: 'EZLattice.MaxSimCert.maxsim_concrete_non_vacuity_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.MaxSimCert.maxsim_concrete_non_vacuity_witness

/-! ## Section 7: Theorem Family T7 — Certified Split-K Sink+Recency-Seeded Sparse-Page EZ-KV Decode -/

example (init tau s : Int) (seedScores allScores : List Int)
    (hsub : ∀ x, x ∈ seedScores → x ∈ allScores)
    (hskip : s ≤ EZLattice.CertifiedPageSkip.listMax init seedScores - tau) :
    EZLattice.CertifiedPageSkip.listMax init seedScores ≤ EZLattice.CertifiedPageSkip.listMax init allScores ∧
    s ≤ EZLattice.CertifiedPageSkip.listMax init allScores - tau :=
  EZLattice.CertifiedPageSkip.splitk_seed_monotonicity init tau s seedScores allScores hsub hskip

example (epsW : Int) (xs : List (Int × Int))
    (hcap : EZLattice.CertifiedPageSkip.AllWeightCapped epsW xs) :
    0 ≤ EZLattice.CertifiedPageSkip.weightTotal xs ∧
    EZLattice.CertifiedPageSkip.weightTotal xs ≤ (xs.length : Int) * epsW :=
  EZLattice.CertifiedPageSkip.omitted_mass_cardinality_bound epsW xs hcap

example (epsW vMax : Int) (kept omitted : List (Int × Int))
    (hv : 0 ≤ vMax)
    (hkept_b : EZLattice.CertifiedPageSkip.AllBounded vMax kept)
    (homit_b : EZLattice.CertifiedPageSkip.AllBounded vMax omitted)
    (homit_c : EZLattice.CertifiedPageSkip.AllWeightCapped epsW omitted)
    (hz_pos : 0 < EZLattice.CertifiedPageSkip.weightTotal kept) :
    let nKeep := EZLattice.CertifiedPageSkip.weightedSum kept
    let nSkip := EZLattice.CertifiedPageSkip.weightedSum omitted
    let zKeep := EZLattice.CertifiedPageSkip.weightTotal kept
    let wSkip := EZLattice.CertifiedPageSkip.weightTotal omitted
    EZLattice.CertifiedPageSkip.absInt (nKeep * (zKeep + wSkip) - (nKeep + nSkip) * zKeep)
      ≤ 2 * ((omitted.length : Int) * epsW) * zKeep * vMax :=
  EZLattice.CertifiedPageSkip.omitted_mass_and_output_perturbation_exact epsW vMax kept omitted hv hkept_b homit_b homit_c hz_pos

example (G : Nat) (tau : Int) (blockMax mSeed mTrue : Nat → Int)
    (hseed : ∀ g, g < G → mSeed g ≤ mTrue g)
    (hgate : ∀ g, g < G → blockMax g ≤ mSeed g - tau) :
    ∀ g, g < G → ∀ s, s ≤ blockMax g → s ≤ mTrue g - tau :=
  EZLattice.CertifiedPageSkip.gqa_union_page_skip_sound G tau blockMax mSeed mTrue hseed hgate

example (epsW : Int) (w0 w1 : List (Int × Int))
    (hc0 : EZLattice.CertifiedPageSkip.AllWeightCapped epsW w0)
    (hc1 : EZLattice.CertifiedPageSkip.AllWeightCapped epsW w1) :
    EZLattice.CertifiedPageSkip.AllWeightCapped epsW (w0 ++ w1) ∧
    EZLattice.CertifiedPageSkip.weightTotal (w0 ++ w1) ≤ ((w0.length + w1.length : Nat) : Int) * epsW :=
  EZLattice.CertifiedPageSkip.warp_partition_skip_sound epsW w0 w1 hc0 hc1

example (n : Nat) (a b : Nat → Int) :
    EZLattice.CertifiedPageSkip.dotN n a b * EZLattice.CertifiedPageSkip.dotN n a b
      ≤ EZLattice.CertifiedPageSkip.sqNormN n a * EZLattice.CertifiedPageSkip.sqNormN n b :=
  EZLattice.CertifiedPageSkip.cauchy_schwarz_sq_int n a b

example (d : Nat) (q k c : Nat → Int) (rSq : Int)
    (hr : EZLattice.CertifiedPageSkip.sqNormN d (EZLattice.CertifiedPageSkip.vecSub k c) ≤ rSq) :
    EZLattice.CertifiedPageSkip.dotN d q (EZLattice.CertifiedPageSkip.vecSub k c)
      * EZLattice.CertifiedPageSkip.dotN d q (EZLattice.CertifiedPageSkip.vecSub k c)
      ≤ EZLattice.CertifiedPageSkip.sqNormN d q * rSq :=
  EZLattice.CertifiedPageSkip.page_envelope_cs_sq_sound d q k c rSq hr

example :
    let seedScores : List Int := [20, 18]
    let allScores : List Int := [20, 18, 4, 2, 19]
    let kept : List (Int × Int) := [(1000, 5), (500, -3)]
    let omitted : List (Int × Int) := [(1, 8), (1, -6)]
    EZLattice.CertifiedPageSkip.listMax (-100) seedScores ≤ EZLattice.CertifiedPageSkip.listMax (-100) allScores ∧
    EZLattice.CertifiedPageSkip.absInt
      (EZLattice.CertifiedPageSkip.weightedSum kept * (EZLattice.CertifiedPageSkip.weightTotal kept + EZLattice.CertifiedPageSkip.weightTotal omitted)
       - (EZLattice.CertifiedPageSkip.weightedSum kept + EZLattice.CertifiedPageSkip.weightedSum omitted) * EZLattice.CertifiedPageSkip.weightTotal kept)
      ≤ 2 * ((omitted.length : Int) * 1) * EZLattice.CertifiedPageSkip.weightTotal kept * 10 :=
  EZLattice.CertifiedPageSkip.pageskip_concrete_non_vacuity_witness

/-- info: 'EZLattice.CertifiedPageSkip.splitk_seed_monotonicity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.splitk_seed_monotonicity

/-- info: 'EZLattice.CertifiedPageSkip.omitted_mass_cardinality_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.omitted_mass_cardinality_bound

/-- info: 'EZLattice.CertifiedPageSkip.omitted_mass_and_output_perturbation_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.omitted_mass_and_output_perturbation_exact

/-- info: 'EZLattice.CertifiedPageSkip.gqa_union_page_skip_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.gqa_union_page_skip_sound

/-- info: 'EZLattice.CertifiedPageSkip.warp_partition_skip_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.warp_partition_skip_sound

/-- info: 'EZLattice.CertifiedPageSkip.cauchy_schwarz_sq_int' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.cauchy_schwarz_sq_int

/-- info: 'EZLattice.CertifiedPageSkip.page_envelope_cs_sq_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.page_envelope_cs_sq_sound

/-- info: 'EZLattice.CertifiedPageSkip.pageskip_concrete_non_vacuity_witness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EZLattice.CertifiedPageSkip.pageskip_concrete_non_vacuity_witness

end EZLattice.Challenge
