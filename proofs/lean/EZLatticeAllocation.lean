/-
  EZ-Lattice Pillar I — Theorem T1: Discrete Lattice-EZ Optimality,
  Schur-Horn Anisotropy Dominance, Convex-Hull Time-Sharing & Bin-Packing Bounds.

  Pure Init-only Lean 4.37.0 formalization:
    * Zero Mathlib dependency (zero imports)
    * Zero `sorry` / `sorryAx`
    * Zero `native_decide` / `Lean.ofReduceBool` / `grind`
    * Explicit `#print axioms` audit on every headline theorem
-/

namespace EZLattice.Allocation

-- ============================================================================
-- 1. T1a: Metadata-Inclusive Discrete Lattice-EZ Lagrangian Lower Bound
-- ============================================================================

/-- One spectral block/band assignment with exact metadata-inclusive accounting:
    `dist` = weighted distortion `w_j * psi(c_j)`,
    `payloadBits` = payload bits for this block/band,
    `metaBits` = explicit metadata bits (band scales, adaptive beta, OOD flags),
    `lbTerm` = per-block Lagrangian envelope `min_c (w_j * psi_c + lam * b_c)`. -/
structure BlockChoice where
  dist : Int
  payloadBits : Int
  metaBits : Int
  lbTerm : Int

def totalDist : List BlockChoice -> Int
  | [] => 0
  | x :: xs => x.dist + totalDist xs

def totalPayloadBits : List BlockChoice -> Int
  | [] => 0
  | x :: xs => x.payloadBits + totalPayloadBits xs

def totalMetaBits : List BlockChoice -> Int
  | [] => 0
  | x :: xs => x.metaBits + totalMetaBits xs

def totalBits : List BlockChoice -> Int
  | [] => 0
  | x :: xs => (x.payloadBits + x.metaBits) + totalBits xs

def totalLB : List BlockChoice -> Int
  | [] => 0
  | x :: xs => x.lbTerm + totalLB xs

theorem totalBits_eq_payload_plus_meta (xs : List BlockChoice) :
    totalBits xs = totalPayloadBits xs + totalMetaBits xs := by
  induction xs with
  | nil => rfl
  | cons x tl ih =>
    simp [totalBits, totalPayloadBits, totalMetaBits]
    omega

/-- Pointwise Lagrangian envelope domination over a partition. -/
def LagrangianDom (lam : Int) : List BlockChoice -> Prop
  | [] => True
  | x :: xs => x.lbTerm ≤ x.dist + lam * (x.payloadBits + x.metaBits) ∧ LagrangianDom lam xs

theorem sum_lagrangian_dom (lam : Int) (xs : List BlockChoice)
    (hdom : LagrangianDom lam xs) :
    totalLB xs ≤ totalDist xs + lam * totalBits xs := by
  induction xs with
  | nil =>
    simp [totalLB, totalDist, totalBits]
  | cons x tl ih =>
    rcases hdom with ⟨hx, htl⟩
    have hrec := ih htl
    simp only [totalLB, totalDist, totalBits]
    have hmul : lam * (x.payloadBits + x.metaBits + totalBits tl) =
        lam * (x.payloadBits + x.metaBits) + lam * totalBits tl := Int.mul_add lam _ _
    omega

/-- Theorem T1a (`ez_lower_bound_sound`):
    For ANY feasible discrete band-lattice partition whose metadata-inclusive
    bit count satisfies `totalBits xs <= B_tot` and ANY multiplier `lam >= 0`,
    total distortion is bounded below by the Lagrangian dual `totalLB xs - lam * B_tot`. -/
theorem ez_lower_bound_sound (lam B_tot : Int) (xs : List BlockChoice)
    (hlam : 0 ≤ lam)
    (hdom : LagrangianDom lam xs)
    (hbudget : totalBits xs ≤ B_tot) :
    totalLB xs - lam * B_tot ≤ totalDist xs := by
  have h1 := sum_lagrangian_dom lam xs hdom
  have h2 : lam * totalBits xs ≤ lam * B_tot := Int.mul_le_mul_of_nonneg_left hbudget hlam
  omega

/-- Mechanical Wall #2 (Anti-Free-Metadata): charging positive metadata bits
    strictly increases end-to-end bit cost and makes tight payload-only budgets infeasible. -/
theorem ez_metadata_strictly_tightens_budget (p m B_tot : Int)
    (hm : 0 < m) (hp : p = B_tot) :
    ¬ (p + m ≤ B_tot) := by
  omega

-- ============================================================================
-- 2. T1b: Schur-Horn / Chebyshev Strict Anisotropy Dominance Over Isotropic
-- ============================================================================

def sumFirst : List (Int × Int) -> Int
  | [] => 0
  | (v, _) :: xs => v + sumFirst xs

def sumSecond : List (Int × Int) -> Int
  | [] => 0
  | (_, p) :: xs => p + sumSecond xs

def sumProd : List (Int × Int) -> Int
  | [] => 0
  | (v, p) :: xs => v * p + sumProd xs

def pairDiffHead (v p : Int) : List (Int × Int) -> Int
  | [] => 0
  | (w, q) :: xs => (v - w) * (q - p) + pairDiffHead v p xs

def pairDiffSum : List (Int × Int) -> Int
  | [] => 0
  | (v, p) :: xs => pairDiffHead v p xs + pairDiffSum xs

theorem pairDiffHead_identity (v p : Int) (xs : List (Int × Int)) :
    pairDiffHead v p xs =
      v * sumSecond xs + p * sumFirst xs - (xs.length : Int) * (v * p) - sumProd xs := by
  induction xs with
  | nil =>
    simp [pairDiffHead, sumFirst, sumSecond, sumProd]
  | cons hd tl ih =>
    rcases hd with ⟨w, q⟩
    simp only [pairDiffHead, sumFirst, sumSecond, sumProd, List.length_cons]
    have h1 : (v - w) * (q - p) = v * q - v * p - w * q + w * p := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      omega
    have h2 : v * (q + sumSecond tl) = v * q + v * sumSecond tl := Int.mul_add v q _
    have h3 : p * (w + sumFirst tl) = p * w + p * sumFirst tl := Int.mul_add p w _
    have h4 : (↑(tl.length + 1) : Int) * (v * p) = (tl.length : Int) * (v * p) + v * p := by
      have hcast : (↑(tl.length + 1) : Int) = (tl.length : Int) + 1 := Int.natCast_succ tl.length
      rw [hcast, Int.add_mul, Int.one_mul]
    have hpw : p * w = w * p := Int.mul_comm p w
    omega

/-- Exact Chebyshev pairwise identity for arbitrary dimension D = xs.length:
    (sum v_i)(sum psi_i) - D * (sum v_i psi_i) = sum_{i < j} (v_i - v_j)(psi_j - psi_i). -/
theorem chebyshev_pair_identity (xs : List (Int × Int)) :
    sumFirst xs * sumSecond xs - (xs.length : Int) * sumProd xs = pairDiffSum xs := by
  induction xs with
  | nil =>
    simp [sumFirst, sumSecond, sumProd, pairDiffSum]
  | cons hd tl ih =>
    rcases hd with ⟨v, p⟩
    simp only [sumFirst, sumSecond, sumProd, pairDiffSum, List.length_cons]
    have hhead := pairDiffHead_identity v p tl
    have hmul1 : (v + sumFirst tl) * (p + sumSecond tl) =
        v * p + v * sumSecond tl + sumFirst tl * p + sumFirst tl * sumSecond tl := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
    have hmul2 : (↑(tl.length + 1) : Int) * (v * p + sumProd tl) =
        (tl.length : Int) * (v * p) + (tl.length : Int) * sumProd tl + v * p + sumProd tl := by
      have hcast : (↑(tl.length + 1) : Int) = (tl.length : Int) + 1 := Int.natCast_succ tl.length
      rw [hcast, Int.add_mul, Int.one_mul, Int.mul_add]
      omega
    have hcomm : sumFirst tl * p = p * sumFirst tl := Int.mul_comm _ p
    omega

/-- Sorted spectral allocation: variances weakly decreasing, distortion factors weakly increasing. -/
def AntitoneFirstMonotoneSecond : List (Int × Int) -> Prop
  | [] => True
  | (v, p) :: xs =>
      (∀ w q, (w, q) ∈ xs -> w ≤ v ∧ p ≤ q) ∧ AntitoneFirstMonotoneSecond xs

/-- Strict anisotropy + non-trivial bit reallocation witness inside sorted spectrum. -/
def HasStrictAnisotropyPair : List (Int × Int) -> Prop
  | [] => False
  | (v, p) :: xs =>
      (∃ w q, (w, q) ∈ xs ∧ w < v ∧ p < q) ∨ HasStrictAnisotropyPair xs

theorem pairDiffHead_nonneg (v p : Int) (xs : List (Int × Int))
    (h : ∀ w q, (w, q) ∈ xs -> w ≤ v ∧ p ≤ q) :
    0 ≤ pairDiffHead v p xs := by
  induction xs with
  | nil => simp [pairDiffHead]
  | cons hd tl ih =>
    rcases hd with ⟨w, q⟩
    have hhd := h w q (List.Mem.head tl)
    have htl := ih (fun w' q' hm => h w' q' (List.Mem.tail _ hm))
    have hprod : 0 ≤ (v - w) * (q - p) := Int.mul_nonneg (by omega) (by omega)
    simp only [pairDiffHead]
    omega

theorem pairDiffHead_pos (v p : Int) (xs : List (Int × Int))
    (h : ∀ w q, (w, q) ∈ xs -> w ≤ v ∧ p ≤ q)
    (hstrict : ∃ w q, (w, q) ∈ xs ∧ w < v ∧ p < q) :
    0 < pairDiffHead v p xs := by
  induction xs with
  | nil =>
    rcases hstrict with ⟨_, _, hm, _, _⟩
    cases hm
  | cons hd tl ih =>
    rcases hd with ⟨w, q⟩
    have hhd := h w q (List.Mem.head tl)
    have htl_nonneg := pairDiffHead_nonneg v p tl (fun w' q' hm => h w' q' (List.Mem.tail _ hm))
    rcases hstrict with ⟨w0, q0, hm0, hw0, hq0⟩
    cases hm0 with
    | head =>
      have hpos : 0 < (v - w) * (q - p) := Int.mul_pos (by omega) (by omega)
      simp only [pairDiffHead]
      omega
    | tail _ hm_tl =>
      have hprod : 0 ≤ (v - w) * (q - p) := Int.mul_nonneg (by omega) (by omega)
      have htl_pos := ih (fun w' q' hm => h w' q' (List.Mem.tail _ hm)) ⟨w0, q0, hm_tl, hw0, hq0⟩
      simp only [pairDiffHead]
      omega

theorem pairDiffSum_nonneg (xs : List (Int × Int))
    (hsorted : AntitoneFirstMonotoneSecond xs) :
    0 ≤ pairDiffSum xs := by
  induction xs with
  | nil => simp [pairDiffSum]
  | cons hd tl ih =>
    rcases hd with ⟨v, p⟩
    rcases hsorted with ⟨h1, h2⟩
    have hh := pairDiffHead_nonneg v p tl h1
    have ht := ih h2
    simp only [pairDiffSum]
    omega

theorem pairDiffSum_pos (xs : List (Int × Int))
    (hsorted : AntitoneFirstMonotoneSecond xs)
    (hstrict : HasStrictAnisotropyPair xs) :
    0 < pairDiffSum xs := by
  induction xs with
  | nil => cases hstrict
  | cons hd tl ih =>
    rcases hd with ⟨v, p⟩
    rcases hsorted with ⟨h1, h2⟩
    simp only [pairDiffSum]
    rcases hstrict with hhead | htail
    · have hp := pairDiffHead_pos v p tl h1 hhead
      have ht := pairDiffSum_nonneg tl h2
      omega
    · have hh := pairDiffHead_nonneg v p tl h1
      have hp := ih h2 htail
      omega

/-- Theorem T1b (`schur_horn_svd_dominates_isotropic`):
    For ANY dimension D, ANY sorted anisotropic eigen-spectrum `v_1 >= ... >= v_D`
    with non-increasing bit allocation (`psi_1 <= ... <= psi_D`) containing at least
    one strict spectral step (`v_i > v_j` and `psi_j > psi_i`), the SVD-aligned
    distortion `sum_i v_i psi_i` is STRICTLY smaller than isotropic mean-equalized
    distortion `(1/D)(sum v_i)(sum psi_i)` (cleared of denominators: `D * sumProd < sumFirst * sumSecond`). -/
theorem schur_horn_svd_dominates_isotropic (xs : List (Int × Int))
    (hsorted : AntitoneFirstMonotoneSecond xs)
    (hstrict : HasStrictAnisotropyPair xs) :
    (xs.length : Int) * sumProd xs < sumFirst xs * sumSecond xs := by
  have hid := chebyshev_pair_identity xs
  have hpos := pairDiffSum_pos xs hsorted hstrict
  omega

/-- Classical Zador AM-GM Strict Anisotropy Dominance:
    Equalizing distinct variances `v1 != v2` to `(v1 + v2)/2` strictly worsens
    the geometric-mean Zador optimum `sqrt(v1 * v2)`. -/
theorem am_gm_zador_strict_anisotropy (v1 v2 : Int) (hne : v1 ≠ v2) :
    4 * v1 * v2 < (v1 + v2) * (v1 + v2) := by
  have hdiff : v1 - v2 ≠ 0 := by omega
  have hsq : 0 < (v1 - v2) * (v1 - v2) := by
    rcases Int.lt_trichotomy (v1 - v2) 0 with hlt | heq | hgt
    · have hneg : 0 < -(v1 - v2) := by omega
      have hpos := Int.mul_pos hneg hneg
      have heq2 : (-(v1 - v2)) * (-(v1 - v2)) = (v1 - v2) * (v1 - v2) := Int.neg_mul_neg _ _
      omega
    · exact False.elim (hdiff heq)
    · exact Int.mul_pos hgt hgt
  have hexp1 : (v1 - v2) * (v1 - v2) = v1 * v1 - 2 * (v1 * v2) + v2 * v2 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have hc : v2 * v1 = v1 * v2 := Int.mul_comm v2 v1
    omega
  have hexp2 : (v1 + v2) * (v1 + v2) = v1 * v1 + 2 * (v1 * v2) + v2 * v2 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hc : v2 * v1 = v1 * v2 := Int.mul_comm v2 v1
    omega
  have ha : 4 * v1 * v2 = 4 * (v1 * v2) := Int.mul_assoc 4 v1 v2
  omega

/-- Concrete exact rational witness for strict SVD dominance:
    `v = [9, 1]`, SVD allocation `(r1=2 -> psi=1/16, r2=0 -> psi=1)` gives total
    `9*(1/16) + 1*1 = 25/16`, beating isotropic uniform `r=1 -> psi=1/4` (`10/4 = 40/16`). -/
theorem svd_beats_iso_concrete_witness :
    (9 : Int) * 1 + 1 * 16 < (9 + 1) * 4 := by
  omega

-- ============================================================================
-- 3. T1c: Lower Convex Hull Time-Sharing & 1st-Order Discrepancy Cancellation
-- ============================================================================

/-- Theorem T1c-1 (`lower_convex_hull_timeshare`):
    If a discrete lattice operating point `(r2, psi2)` lies strictly above the chord
    connecting `(r1, psi1)` and `(r3, psi3)` with `r1 < r2 < r3`, then time-sharing
    `n1 = r3 - r2` blocks of codec 1 and `n3 = r2 - r1` blocks of codec 3 achieves
    the EXACT same average rate `r2` with STRICTLY lower distortion than pure codec 2. -/
theorem lower_convex_hull_timeshare (r1 r2 r3 psi1 psi2 psi3 : Int)
    (h12 : r1 < r2) (h23 : r2 < r3)
    (habove : (r3 - r2) * psi1 + (r2 - r1) * psi3 < (r3 - r1) * psi2) :
    let n1 := r3 - r2
    let n3 := r2 - r1
    0 < n1 ∧ 0 < n3 ∧
    n1 * r1 + n3 * r3 = (n1 + n3) * r2 ∧
    n1 * psi1 + n3 * psi3 < (n1 + n3) * psi2 := by
  refine ⟨by omega, by omega, ?_, ?_⟩
  · have h1 : (r3 - r2) * r1 = r3 * r1 - r2 * r1 := Int.sub_mul r3 r2 r1
    have h2 : (r2 - r1) * r3 = r2 * r3 - r1 * r3 := Int.sub_mul r2 r1 r3
    have h3 : (r3 - r2 + (r2 - r1)) * r2 = r3 * r2 - r1 * r2 := by
      have hs : r3 - r2 + (r2 - r1) = r3 - r1 := by omega
      rw [hs, Int.sub_mul]
    have hc1 : r3 * r1 = r1 * r3 := Int.mul_comm r3 r1
    have hc2 : r2 * r1 = r1 * r2 := Int.mul_comm r2 r1
    have hc3 : r2 * r3 = r3 * r2 := Int.mul_comm r2 r3
    omega
  · have hs : r3 - r2 + (r2 - r1) = r3 - r1 := by omega
    rw [hs]
    exact habove

/-- One active band in locally optimal 1D bin-packed EZ-Lattice allocation. -/
structure BinPackedBand where
  width : Int
  delta : Int       -- discrete bit discrepancy r_l - r_l^*
  dStar : Int       -- continuous water-filling optimum D_l(r_l^*)
  dAct : Int        -- actual bin-packed distortion D_l(r_l)

def sumWeightedDelta : List BinPackedBand -> Int
  | [] => 0
  | b :: bs => b.width * b.delta + sumWeightedDelta bs

def sumWeightedDeltaSq : List BinPackedBand -> Int
  | [] => 0
  | b :: bs => b.width * (b.delta * b.delta) + sumWeightedDeltaSq bs

def sumBandDStar : List BinPackedBand -> Int
  | [] => 0
  | b :: bs => b.dStar + sumBandDStar bs

def sumBandDAct : List BinPackedBand -> Int
  | [] => 0
  | b :: bs => b.dAct + sumBandDAct bs

def sumBandWidths : List BinPackedBand -> Int
  | [] => 0
  | b :: bs => b.width + sumBandWidths bs

/-- Per-band 2nd-order Taylor upper bound around shared KKT water-filling slope `lam`. -/
def BandTaylorBound (lam M : Int) : List BinPackedBand -> Prop
  | [] => True
  | b :: bs =>
      2 * (b.dAct - b.dStar) ≤
        -(2 * lam) * (b.width * b.delta) + M * (b.width * (b.delta * b.delta))
      ∧ BandTaylorBound lam M bs

theorem sum_band_taylor_bound (lam M : Int) (bs : List BinPackedBand)
    (ht : BandTaylorBound lam M bs) :
    2 * (sumBandDAct bs - sumBandDStar bs) ≤
      -(2 * lam) * sumWeightedDelta bs + M * sumWeightedDeltaSq bs := by
  induction bs with
  | nil =>
    simp [sumBandDAct, sumBandDStar, sumWeightedDelta, sumWeightedDeltaSq]
  | cons b tl ih =>
    rcases ht with ⟨hb, htl⟩
    have hrec := ih htl
    simp only [sumBandDAct, sumBandDStar, sumWeightedDelta, sumWeightedDeltaSq]
    have hm1 : -(2 * lam) * (b.width * b.delta + sumWeightedDelta tl) =
        -(2 * lam) * (b.width * b.delta) + -(2 * lam) * sumWeightedDelta tl :=
      Int.mul_add _ _ _
    have hm2 : M * (b.width * (b.delta * b.delta) + sumWeightedDeltaSq tl) =
        M * (b.width * (b.delta * b.delta)) + M * sumWeightedDeltaSq tl :=
      Int.mul_add _ _ _
    omega

/-- Theorem T1c-2 (`local_opt_first_order_cancel`):
    When discrete bin-packing preserves exact total bit budget (`sumWeightedDelta bs = 0`)
    around the KKT water-filling optimum (common marginal slope `lam`), the entire
    1st-order discrepancy cancels identically to ZERO, leaving purely a 2nd-order
    regret ceiling `2 * (D_act - D_star) <= M * sum_l d_l delta_l^2`. -/
theorem local_opt_first_order_cancel (lam M : Int) (bs : List BinPackedBand)
    (ht : BandTaylorBound lam M bs)
    (hcancel : sumWeightedDelta bs = 0) :
    2 * (sumBandDAct bs - sumBandDStar bs) ≤ M * sumWeightedDeltaSq bs := by
  have h := sum_band_taylor_bound lam M bs ht
  rw [hcancel, Int.mul_zero] at h
  omega

/-- Uniform discrepancy bound: if `0 <= width` and `delta^2 <= Dmax^2` per band,
    total weighted squared discrepancy is bounded by `Dmax^2 * sumBandWidths`. -/
def BandDeltaBounded (dMaxSq : Int) : List BinPackedBand -> Prop
  | [] => True
  | b :: bs => 0 ≤ b.width ∧ b.delta * b.delta ≤ dMaxSq ∧ BandDeltaBounded dMaxSq bs

theorem sumWeightedDeltaSq_le_cap (dMaxSq : Int) (bs : List BinPackedBand)
    (hb : BandDeltaBounded dMaxSq bs) :
    sumWeightedDeltaSq bs ≤ dMaxSq * sumBandWidths bs := by
  induction bs with
  | nil => simp [sumWeightedDeltaSq, sumBandWidths]
  | cons b tl ih =>
    rcases hb with ⟨hw, hdsq, htl⟩
    have hrec := ih htl
    have h1 : b.width * (b.delta * b.delta) ≤ b.width * dMaxSq :=
      Int.mul_le_mul_of_nonneg_left hdsq hw
    have hc : b.width * dMaxSq = dMaxSq * b.width := Int.mul_comm _ _
    have hm : dMaxSq * (b.width + sumBandWidths tl) = dMaxSq * b.width + dMaxSq * sumBandWidths tl :=
      Int.mul_add _ _ _
    simp only [sumWeightedDeltaSq, sumBandWidths]
    omega

theorem bin_packing_regret_uniform_cap (lam M dMaxSq : Int) (bs : List BinPackedBand)
    (hM : 0 ≤ M)
    (ht : BandTaylorBound lam M bs)
    (hcancel : sumWeightedDelta bs = 0)
    (hb : BandDeltaBounded dMaxSq bs) :
    2 * (sumBandDAct bs - sumBandDStar bs) ≤ M * (dMaxSq * sumBandWidths bs) := by
  have h1 := local_opt_first_order_cancel lam M bs ht hcancel
  have h2 := sumWeightedDeltaSq_le_cap dMaxSq bs hb
  have h3 : M * sumWeightedDeltaSq bs ≤ M * (dMaxSq * sumBandWidths bs) :=
    Int.mul_le_mul_of_nonneg_left h2 hM
  omega

-- Explicit axiom audits on every headline theorem
#print axioms ez_lower_bound_sound
#print axioms ez_metadata_strictly_tightens_budget
#print axioms schur_horn_svd_dominates_isotropic
#print axioms am_gm_zador_strict_anisotropy
#print axioms lower_convex_hull_timeshare
#print axioms local_opt_first_order_cancel
#print axioms bin_packing_regret_uniform_cap

end EZLattice.Allocation
