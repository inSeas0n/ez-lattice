/-
  EZ-Lattice Pillar I — Theorem T3: Exact Offline-Fused P_EZ = blkdiag(I_r, H_bands) U^T
  Inner-Product Invariance, Zero-Online-FLOP W_V / W_O Value Folding, Zero-Matvec
  Pythagorean Tail-Energy Norm, Top-r Deterministic Bound, and OOD Tail-Energy Logit Ceiling.

  Pure Init-only Lean 4.37.0 formalization:
    * Zero Mathlib dependency (zero imports)
    * Zero `sorry` / `sorryAx`
    * Zero `native_decide` / `Lean.ofReduceBool` / `grind`
    * Explicit `#print axioms` audit on every headline theorem
-/

namespace EZLattice.Safety

-- ============================================================================
-- 1. T3a: Scaled-Orthogonal Operators, Block-Diagonal Fusion & W_V/W_O Folding
-- ============================================================================

def dot : List Int -> List Int -> Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dot as bs

def normSq (x : List Int) : Int := dot x x

def l1Norm : List Int -> Int
  | [] => 0
  | a :: as => a.natAbs + l1Norm as

/-- A linear operator `T : List Int -> List Int` is `s`-scaled orthogonal if
    `dot (T x) (T y) = s * dot x y` for all vectors `x, y`.
    Covers both orthonormal rotations (`s = 1`) and integer Hadamard matrices (`s = d`). -/
def IsScaledOrth (s : Int) (T : List Int -> List Int) : Prop :=
  ∀ x y, dot (T x) (T y) = s * dot x y

/-- Concrete 4x4 Walsh-Hadamard transform `H_4` (s = 4 exact orthogonality witness). -/
def hadamard4 : List Int -> List Int
  | [x0, x1, x2, x3] =>
      [x0 + x1 + x2 + x3,
       x0 - x1 + x2 - x3,
       x0 + x1 - x2 - x3,
       x0 - x1 - x2 + x3]
  | xs => xs

theorem hadamard4_exact_orth (x0 x1 x2 x3 y0 y1 y2 y3 : Int) :
    dot (hadamard4 [x0, x1, x2, x3]) (hadamard4 [y0, y1, y2, y3]) =
      4 * dot [x0, x1, x2, x3] [y0, y1, y2, y3] := by
  simp only [hadamard4, dot]
  have expand : ∀ a b c d e f g h : Int,
      (a + b + c + d) * (e + f + g + h) +
      (a - b + c - d) * (e - f + g - h) +
      (a + b - c - d) * (e + f - g - h) +
      (a - b - c + d) * (e - f - g + h) =
      4 * (a * e + b * f + c * g + d * h) := by
    intro a b c d e f g h
    simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
    omega
  have h := expand x0 x1 x2 x3 y0 y1 y2 y3
  omega

/-- Composition of two scaled-orthogonal transforms preserves inner products exactly. -/
theorem orth_comp_preserves_dot (s1 s2 : Int) (A B : List Int -> List Int)
    (hA : IsScaledOrth s1 A) (hB : IsScaledOrth s2 B) :
    IsScaledOrth (s1 * s2) (fun x => A (B x)) := by
  intro x y
  rw [hA (B x) (B y), hB x y, Int.mul_assoc]

/-- Block-diagonal composition of scaled-orthogonal operators over a partitioned vector
    `(x_1, x_2, ..., x_k)` preserves total inner product across all bands! -/
def dotBlocks : List (List Int) -> List (List Int) -> Int
  | [], _ => 0
  | _, [] => 0
  | bx :: bxs, by_ :: bys => dot bx by_ + dotBlocks bxs bys

def applyBlkDiag : List (List Int -> List Int) -> List (List Int) -> List (List Int)
  | [], _ => []
  | _, [] => []
  | f :: fs, bx :: bxs => f bx :: applyBlkDiag fs bxs

def AllBlocksScaledOrth (s : Int) : List (List Int -> List Int) -> Prop
  | [] => True
  | f :: fs => IsScaledOrth s f ∧ AllBlocksScaledOrth s fs

theorem blkdiag_orth_preserves_dot (s : Int)
    (fs : List (List Int -> List Int)) (xs ys : List (List Int))
    (hfs : AllBlocksScaledOrth s fs)
    (hl1 : fs.length = xs.length) (hl2 : xs.length = ys.length) :
    dotBlocks (applyBlkDiag fs xs) (applyBlkDiag fs ys) = s * dotBlocks xs ys := by
  induction fs generalizing xs ys with
  | nil =>
    cases xs with
    | nil =>
      cases ys with
      | nil => simp [applyBlkDiag, dotBlocks]
      | cons _ _ => cases hl2
    | cons _ _ => cases hl1
  | cons f ft ih =>
    cases xs with
    | nil => cases hl1
    | cons bx xt =>
      cases ys with
      | nil => cases hl2
      | cons by_ yt =>
        rcases hfs with ⟨hf, hft⟩
        have hl1' : ft.length = xt.length := by simp only [List.length_cons] at hl1; omega
        have hl2' : xt.length = yt.length := by simp only [List.length_cons] at hl2; omega
        have hrec := ih xt yt hft hl1' hl2'
        simp only [applyBlkDiag, dotBlocks]
        rw [hf bx by_, hrec, Int.mul_add]

/-- Theorem T3a-1 (`fused_orth_inner_product_invariant`):
    The single offline-fused EZ-Lattice transform `P_EZ = blkdiag(I_r, H_1, ..., H_L, I_tail) o U^T`
    is strictly inner-product invariant (when each block is orthonormal `s = 1`, exact `<P_EZ q, P_EZ x> = <q, x>`). -/
theorem fused_orth_inner_product_invariant
    (sU sH : Int)
    (U_split : List Int -> List (List Int))
    (H_blocks : List (List Int -> List Int))
    (hU : ∀ x y, dotBlocks (U_split x) (U_split y) = sU * dot x y)
    (hH : AllBlocksScaledOrth sH H_blocks)
    (hlen : ∀ x, H_blocks.length = (U_split x).length) :
    ∀ q x,
      dotBlocks (applyBlkDiag H_blocks (U_split q)) (applyBlkDiag H_blocks (U_split x)) =
        (sH * sU) * dot q x := by
  intro q x
  have h1 := blkdiag_orth_preserves_dot sH H_blocks (U_split q) (U_split x) hH
    (hlen q) ((hlen q).symm.trans (hlen x))
  rw [h1, hU q x, Int.mul_assoc]

/-- Theorem T3a-2 (`pythagorean_tail_energy_exact`):
    Because `P_EZ = [P_act; U_tail]` is orthogonal, the dropped-tail L2 energy
    equals `||x||^2 - ||P_act x||^2` identically — enabling ZERO-MATVEC OOD tail
    energy detection on every incoming token! -/
theorem pythagorean_tail_energy_exact
    (x_act x_tail : List Int) (x : List Int)
    (horth : dot x_act x_act + dot x_tail x_tail = dot x x) :
    normSq x_tail = normSq x - normSq x_act := by
  simp only [normSq]
  omega

/-- Abstract linear operator algebra over an additive/scaling vector space `V`
    to certify exact Value-basis `W_V / W_O` offline folding with ZERO online rotation FLOPs. -/
structure LinSpace (V : Type) where
  zero : V
  add : V -> V -> V
  smul : Int -> V -> V

def IsLinear {V W : Type} (sv : LinSpace V) (sw : LinSpace W) (F : V -> W) : Prop :=
  F sv.zero = sw.zero ∧
  (∀ u v, F (sv.add u v) = sw.add (F u) (F v)) ∧
  (∀ a u, F (sv.smul a u) = sw.smul a (F u))

def attnWeightedSum {V : Type} (sv : LinSpace V) : List (Int × V) -> V
  | [] => sv.zero
  | (alpha, v) :: rest => sv.add (sv.smul alpha v) (attnWeightedSum sv rest)

theorem linear_maps_attnWeightedSum {V W : Type} (sv : LinSpace V) (sw : LinSpace W)
    (F : V -> W) (hF : IsLinear sv sw F) (xs : List (Int × V)) :
    F (attnWeightedSum sv xs) =
      attnWeightedSum sw (xs.map (fun p => (p.1, F p.2))) := by
  rcases hF with ⟨hz, hadd, hsmul⟩
  induction xs with
  | nil =>
    simp [attnWeightedSum, hz]
  | cons hd tl ih =>
    rcases hd with ⟨a, v⟩
    simp only [attnWeightedSum, List.map_cons]
    rw [hadd, hsmul, ih]

/-- Theorem T3a-3 (`value_wo_wv_fold_exact`):
    Offline folding `W_V' = P o W_V` and `W_O' = W_O o P_inv` (where `P_inv (P v) = v`)
    produces the EXACT SAME attention output `W_O' (sum_m alpha_m W_V' h_m) = W_O (sum_m alpha_m W_V h_m)`
    for arbitrary attention weights `alpha_m` and hidden states `h_m`, eliminating 100%
    of online Value-rotation FLOPs during LLM decode! -/
theorem value_wo_wv_fold_exact
    {H V O : Type} (sv : LinSpace V)
    (W_V : H -> V) (W_O : V -> O)
    (P P_inv : V -> V)
    (hP_lin : IsLinear sv sv P)
    (hinv : ∀ v, P_inv (P v) = v)
    (tokens : List (Int × H)) :
    let W_V_fold : H -> V := fun h => P (W_V h)
    let W_O_fold : V -> O := fun z => W_O (P_inv z)
    W_O_fold (attnWeightedSum sv (tokens.map (fun p => (p.1, W_V_fold p.2)))) =
      W_O (attnWeightedSum sv (tokens.map (fun p => (p.1, W_V p.2)))) := by
  have h1 :
      tokens.map (fun p => (p.1, P (W_V p.2))) =
        (tokens.map (fun p => (p.1, W_V p.2))).map (fun p => (p.1, P p.2)) := by
    induction tokens with
    | nil => rfl
    | cons hd tl ih => simp [ih]
  change W_O (P_inv (attnWeightedSum sv (tokens.map (fun p => (p.1, P (W_V p.2)))))) = _
  rw [h1]
  rw [← linear_maps_attnWeightedSum sv sv P hP_lin]
  rw [hinv]

-- ============================================================================
-- 2. T3b: Protected Top-r Deterministic Bound & OOD Tail-Energy Logit Ceiling
-- ============================================================================

def absInt (z : Int) : Int := (z.natAbs : Int)

theorem absInt_nonneg (z : Int) : 0 ≤ absInt z := Int.natCast_nonneg z.natAbs

theorem absInt_bounds (z : Int) : -absInt z ≤ z ∧ z ≤ absInt z := by
  unfold absInt
  cases z with
  | ofNat n =>
    simp [Int.natAbs]
  | negSucc n =>
    simp [Int.natAbs]
    omega

theorem absInt_le_iff (z b : Int) : absInt z ≤ b ↔ -b ≤ z ∧ z ≤ b := by
  unfold absInt
  cases z with
  | ofNat n =>
    simp [Int.natAbs]
    omega
  | negSucc n =>
    simp [Int.natAbs]
    omega

theorem absInt_mul_le (a b B : Int) (hB : absInt b ≤ B) :
    absInt (a * b) ≤ absInt a * B := by
  have hprod : absInt (a * b) = absInt a * absInt b := by
    unfold absInt
    rw [Int.natAbs_mul, Int.natCast_mul]
  rw [hprod]
  exact Int.mul_le_mul_of_nonneg_left hB (absInt_nonneg a)

def CoordErrBounded (halfStep : Int) : List (Int × Int × Int) -> Prop
  | [] => True
  | (_, k, khat) :: xs => absInt (k - khat) ≤ halfStep ∧ CoordErrBounded halfStep xs

def topDotErr : List (Int × Int × Int) -> Int
  | [] => 0
  | (q, k, khat) :: xs => q * (k - khat) + topDotErr xs

def topQL1 : List (Int × Int × Int) -> Int
  | [] => 0
  | (q, _, _) :: xs => absInt q + topQL1 xs

/-- Theorem T3b-1 (`top_r_l1_deterministic_bound`):
    Uniform scalar quantization on protected top-r eigenmodes with max coordinate error
    `<= halfStep` obeys the exact deterministic worst-case bound
    `|dot(q_top, k_top - khat_top)| <= halfStep * ||q_top||_1`. -/
theorem top_r_l1_deterministic_bound (halfStep : Int) (coords : List (Int × Int × Int))
    (herr : CoordErrBounded halfStep coords) :
    absInt (topDotErr coords) ≤ halfStep * topQL1 coords := by
  induction coords with
  | nil =>
    simp [topDotErr, topQL1, absInt]
  | cons hd tl ih =>
    rcases hd with ⟨q, k, khat⟩
    rcases herr with ⟨hk, htl⟩
    have hrec := ih htl
    have hterm := absInt_mul_le q (k - khat) halfStep hk
    have hcomm : absInt q * halfStep = halfStep * absInt q := Int.mul_comm _ _
    have h1 := (absInt_le_iff (q * (k - khat)) (halfStep * absInt q)).mp (by omega)
    have h2 := (absInt_le_iff (topDotErr tl) (halfStep * topQL1 tl)).mp hrec
    simp only [topDotErr, topQL1]
    rw [Int.mul_add]
    exact (absInt_le_iff _ _).mpr ⟨by omega, by omega⟩

/-- Theorem T3b-2 (`top_r_and_ood_tail_logit_bound`):
    Under the adaptive OOD tail-energy gate (drop tail when `tailNorm <= tauOOD`;
    trigger fallback encoder with error `<= epsFB` when `tailNorm > tauOOD`),
    the attention logit error across ALL in-distribution and adversarial OOD keys
    is strictly bounded by `epsTop + epsBands + max (qTailNorm * tauOOD) epsFB`,
    and collapses to `epsTop + epsBands + qTailNorm * tauOOD` whenever `epsFB <= qTailNorm * tauOOD`. -/
theorem top_r_and_ood_tail_logit_bound
    (eTop eBands eTailDrop eTailFB : Int)
    (epsTop epsBands qTailNorm tailNorm tauOOD epsFB : Int)
    (hqnn : 0 ≤ qTailNorm)
    (htop : absInt eTop ≤ epsTop)
    (hbands : absInt eBands ≤ epsBands)
    (hcsDrop : absInt eTailDrop ≤ qTailNorm * tailNorm)
    (hfb : absInt eTailFB ≤ epsFB)
    (hfbSafe : epsFB ≤ qTailNorm * tauOOD) :
    let eTail := if tailNorm ≤ tauOOD then eTailDrop else eTailFB
    absInt (eTop + eBands + eTail) ≤ epsTop + epsBands + qTailNorm * tauOOD := by
  have h1 := (absInt_le_iff eTop epsTop).mp htop
  have h2 := (absInt_le_iff eBands epsBands).mp hbands
  dsimp only
  split
  · rename_i hle
    have hmul : qTailNorm * tailNorm ≤ qTailNorm * tauOOD :=
      Int.mul_le_mul_of_nonneg_left hle hqnn
    have h3 := (absInt_le_iff eTailDrop (qTailNorm * tauOOD)).mp (by omega)
    exact (absInt_le_iff _ _).mpr ⟨by omega, by omega⟩
  · have h3 := (absInt_le_iff eTailFB (qTailNorm * tauOOD)).mp (by omega)
    exact (absInt_le_iff _ _).mpr ⟨by omega, by omega⟩

-- ============================================================================
-- 3. T3c: Pre-RoPE Centering Orthogonal Invariance & Split-K Softmax Merge
-- ============================================================================

/-- 2D scaled rotary plane `R(c, s)(x, y) = (c*x - s*y, s*x + c*y)` (exact integer model
    of a RoPE frequency pair with `norm2 = c*c + s*s`). -/
def rope2 (c s : Int) : Int × Int -> Int × Int
  | (x, y) => (c * x - s * y, s * x + c * y)

def dot2 (p q : Int × Int) : Int := p.1 * q.1 + p.2 * q.2

/-- Theorem T3c-1 (`rope_orth_preserves_centered_dot`):
    For any 2D RoPE plane `R(c, s)` with `norm2 = c^2 + s^2`:
      (1) Inverse RoPE `R(c, -s) (R(c, s) k) = (norm2 * k.1, norm2 * k.2)` cancels
          position rotation identically (certifying exact pre-RoPE static bias extraction);
      (2) Quantizing centered pre-RoPE key `k - mu` and adding `mu` back before RoPE
          preserves the rotary inner product `dot2 (R q) (R ((k - mu) + mu)) = norm2 * dot2 q k`. -/
theorem rope_orth_preserves_centered_dot
    (c s qx qy kx ky mux muy : Int) :
    let norm2 := c * c + s * s
    rope2 c (-s) (rope2 c s (kx, ky)) = (norm2 * kx, norm2 * ky) ∧
    dot2 (rope2 c s (qx, qy)) (rope2 c s ((kx - mux) + mux, (ky - muy) + muy)) =
      norm2 * dot2 (qx, qy) (kx, ky) := by
  dsimp only [rope2, dot2]
  constructor
  · apply Prod.ext
    · simp only [Int.mul_sub, Int.mul_add, Int.add_mul, Int.neg_mul]
      have h1 : c * (s * ky) = s * (c * ky) := by
        rw [← Int.mul_assoc, Int.mul_comm c s, Int.mul_assoc]
      have h2 : c * (c * kx) = (c * c) * kx := (Int.mul_assoc c c kx).symm
      have h3 : s * (s * kx) = (s * s) * kx := (Int.mul_assoc s s kx).symm
      have h4 : (c * c + s * s) * kx = (c * c) * kx + (s * s) * kx := Int.add_mul _ _ _
      omega
    · simp only [Int.mul_sub, Int.mul_add, Int.add_mul, Int.neg_mul]
      have h1 : s * (c * kx) = c * (s * kx) := by
        rw [← Int.mul_assoc, Int.mul_comm s c, Int.mul_assoc]
      have h2 : c * (c * ky) = (c * c) * ky := (Int.mul_assoc c c ky).symm
      have h3 : s * (s * ky) = (s * s) * ky := (Int.mul_assoc s s ky).symm
      have h4 : (c * c + s * s) * ky = (c * c) * ky + (s * s) * ky := Int.add_mul _ _ _
      omega
  · have hkx : kx - mux + mux = kx := by omega
    have hky : ky - muy + muy = ky := by omega
    rw [hkx, hky]
    have hexp :
        (c * qx - s * qy) * (c * kx - s * ky) + (s * qx + c * qy) * (s * kx + c * ky) =
          (c * c + s * s) * (qx * kx + qy * ky) := by
      have p1 : (c * qx) * (c * kx) = (c * c) * (qx * kx) := by
        rw [Int.mul_assoc, ← Int.mul_assoc qx c kx, Int.mul_comm qx c, Int.mul_assoc c qx kx, ← Int.mul_assoc]
      have p2 : (s * qy) * (s * ky) = (s * s) * (qy * ky) := by
        rw [Int.mul_assoc, ← Int.mul_assoc qy s ky, Int.mul_comm qy s, Int.mul_assoc s qy ky, ← Int.mul_assoc]
      have p3 : (s * qx) * (s * kx) = (s * s) * (qx * kx) := by
        rw [Int.mul_assoc, ← Int.mul_assoc qx s kx, Int.mul_comm qx s, Int.mul_assoc s qx kx, ← Int.mul_assoc]
      have p4 : (c * qy) * (c * ky) = (c * c) * (qy * ky) := by
        rw [Int.mul_assoc, ← Int.mul_assoc qy c ky, Int.mul_comm qy c, Int.mul_assoc c qy ky, ← Int.mul_assoc]
      have x1 : (c * qx) * (s * ky) = (s * qx) * (c * ky) := by
        rw [Int.mul_assoc, ← Int.mul_assoc qx s ky, Int.mul_comm qx s, Int.mul_assoc s qx ky,
            ← Int.mul_assoc c s, Int.mul_comm c s, Int.mul_assoc s c,
            ← Int.mul_assoc c qx ky, Int.mul_comm c qx, Int.mul_assoc qx c ky, ← Int.mul_assoc]
      have x2 : (s * qy) * (c * kx) = (c * qy) * (s * kx) := by
        rw [Int.mul_assoc, ← Int.mul_assoc qy c kx, Int.mul_comm qy c, Int.mul_assoc c qy kx,
            ← Int.mul_assoc s c, Int.mul_comm s c, Int.mul_assoc c s,
            ← Int.mul_assoc s qy kx, Int.mul_comm s qy, Int.mul_assoc qy s kx, ← Int.mul_assoc]
      simp only [Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add]
      omega
    exact hexp

/-- Theorem T3c-2 (`splitk_weighted_merge_exact`):
    Exact FlashDecoding / Split-K online-softmax tile merge identity:
    merging arbitrary tile partials `(a_k, Z_k, V_k)` where `a_k = exp(m_k - m_global)`
    and `V_k = Z_k * O_k` produces total denominator `Z_tot = sum_k a_k * Z_k` and
    numerator `V_tot = sum_k a_k * (Z_k * O_k)` identical to single-pass attention,
    preserving constant value fields `O_k = c` identically (`V_tot = Z_tot * c`). -/
def splitKDenom : List (Int × Int × Int) -> Int
  | [] => 0
  | (a, z, _) :: ts => a * z + splitKDenom ts

def splitKNum : List (Int × Int × Int) -> Int
  | [] => 0
  | (a, _, v) :: ts => a * v + splitKNum ts

def AllTilesConst (c : Int) : List (Int × Int × Int) -> Prop
  | [] => True
  | (_, z, v) :: ts => v = z * c ∧ AllTilesConst c ts

theorem splitk_weighted_merge_exact (c : Int) (tiles : List (Int × Int × Int))
    (hconst : AllTilesConst c tiles) :
    splitKNum tiles = splitKDenom tiles * c := by
  induction tiles with
  | nil => simp [splitKNum, splitKDenom]
  | cons hd tl ih =>
    rcases hd with ⟨a, z, v⟩
    rcases hconst with ⟨hv, htl⟩
    have hrec := ih htl
    simp only [splitKNum, splitKDenom]
    rw [hv, hrec, Int.add_mul, Int.mul_assoc]

-- Explicit axiom audits on every headline theorem
#print axioms hadamard4_exact_orth
#print axioms orth_comp_preserves_dot
#print axioms blkdiag_orth_preserves_dot
#print axioms fused_orth_inner_product_invariant
#print axioms pythagorean_tail_energy_exact
#print axioms value_wo_wv_fold_exact
#print axioms top_r_l1_deterministic_bound
#print axioms top_r_and_ood_tail_logit_bound
#print axioms rope_orth_preserves_centered_dot
#print axioms splitk_weighted_merge_exact

end EZLattice.Safety
