/-
  EZ-Lattice v2.2 Pillar I — Theorem T6 (`MaxSimCertProof`):
    Certified `MaxSim + LITHE + KeyWi` Late-Interaction Pruning Soundness
    * T6a (`maxsim_token_prune_sound`): Token-level certified bound pruning leaves the
      running query-token incumbent `max best s = best` bit-exact invariant (`0` false pruning).
    * T6b (`maxsim_token_list_prune_sound`): List-level induction proving left-to-right
      skipping of every dominated token leaves `maxSimRowPruned = maxSimRowExact` bit-exact.
    * T6c (`maxsim_doc_early_exit_sound` & `maxsim_doc_progressive_early_exit_sound`):
      Document-level and progressive mid-document early exit (`sum upper_i <= tau_k`)
      certifies `docMaxSim <= tau_k`, guaranteeing exact Top-k invariance.
    * T6d (`maxsim_lithe_invariance_exact` & `twinHadamard4_is_scaled_orth`):
      Constructive proof that any `d`-scaled orthogonal transform `T` (`T^T T = d * I`, `d > 0`)
      — instantiated constructively by signed Twin-Hadamard `S_out H_2 S_in ⊕ S_out H_2 S_in`
      (`d = 2`) — scales every pairwise dot product, row MaxSim, and document MaxSim by exact
      constant `d > 0`, preserving token `argmax` and document Top-k rankings identically.
    * T6e (`maxsim_concrete_non_vacuity_witness`): Zero-axiom (`[]`) concrete `ESC-05`
      non-vacuity witness jointly instantiating token pruning, document early exit, and
      signed Twin-Hadamard MaxSim ranking invariance.

  Pure Init-only Lean 4.37.0 formalization:
    * Zero Mathlib dependency (zero imports)
    * Zero `sorry` / `sorryAx`
    * Zero `native_decide` / `Lean.ofReduceBool` / `Lean.trustCompiler` / `grind`
    * Zero `Classical.choice` across ALL theorems (0-axiom constructive proofs!)
    * Explicit `#print axioms` audit on every headline theorem
-/

namespace EZLattice.MaxSimCert

-- ============================================================================
-- 1. Constructive Pure-Init Integer Helpers (Zero Axioms)
-- ============================================================================

/-- Exact integer absolute value as a non-negative `Int`. -/
def absInt (z : Int) : Int := (z.natAbs : Int)

theorem le_absInt (z : Int) : z ≤ absInt z := by
  cases z with
  | ofNat n =>
    exact Int.le_refl (Int.ofNat n)
  | negSucc n =>
    exact Int.le_trans (Int.le_of_lt (Int.negSucc_lt_zero n)) (Int.natCast_nonneg (n + 1))

theorem max_eq_left_of_le {a b : Int} (h : b ≤ a) : max a b = a := by
  change (if a ≤ b then b else a) = a
  split
  · rename_i hab
    exact Int.le_antisymm h hab
  · rfl

theorem mul_max_of_pos {d a b : Int} (hd : 0 < d) :
    max (d * a) (d * b) = d * max a b := by
  change (if d * a ≤ d * b then d * b else d * a) = d * (if a ≤ b then b else a)
  split
  · rename_i h1
    split
    · rfl
    · rename_i h2
      exact False.elim (h2 (Int.le_of_mul_le_mul_left h1 hd))
  · rename_i h1
    split
    · rename_i h2
      exact False.elim (h1 (Int.mul_le_mul_of_nonneg_left h2 (Int.le_of_lt hd)))
    · rfl

-- ============================================================================
-- 2. T6a: Token-Level Certified Pruning Soundness
-- ============================================================================

/-- Theorem T6a (`maxsim_token_prune_sound`):
    For any exact query-doc token dot `s`, approximate score `s_hat`, non-negative error
    bound `eps >= 0`, and running incumbent `best`, if `|s - s_hat| <= eps` and
    `s_hat + eps <= best`, then `max best s = best` (`0` false pruning!). -/
theorem maxsim_token_prune_sound
    (s s_hat eps best : Int)
    (_heps : 0 ≤ eps)
    (herr : absInt (s - s_hat) ≤ eps)
    (hprune : s_hat + eps ≤ best) :
    max best s = best := by
  have hsub : s - s_hat ≤ eps := Int.le_trans (le_absInt (s - s_hat)) herr
  have hadd : (s - s_hat) + s_hat ≤ eps + s_hat := Int.add_le_add_right hsub s_hat
  have hs_le_ub : s ≤ s_hat + eps := by
    rw [Int.sub_add_cancel] at hadd
    rw [Int.add_comm] at hadd
    exact hadd
  have hs_le_best : s ≤ best := Int.le_trans hs_le_ub hprune
  exact max_eq_left_of_le hs_le_best

-- ============================================================================
-- 3. T6b: List-Level Token-Pruning Invariance (Running Incumbent Induction)
-- ============================================================================

/-- Single candidate document token for a fixed query token. -/
structure TokenEval where
  exactDot : Int
  approxDot : Int
  errBound : Int

/-- Soundness invariant: every token's certified error radius is non-negative and valid. -/
def TokensBoundValid : List TokenEval -> Prop
  | [] => True
  | t :: ts =>
      0 ≤ t.errBound ∧ absInt (t.exactDot - t.approxDot) ≤ t.errBound ∧ TokensBoundValid ts

/-- Exhaustive row MaxSim scan over all document tokens with running incumbent `best`. -/
def maxSimRowExact (best : Int) : List TokenEval -> Int
  | [] => best
  | t :: ts => maxSimRowExact (max best t.exactDot) ts

/-- Certified pruned row MaxSim scan skipping `t.exactDot` whenever `t.approxDot + t.errBound <= best`. -/
def maxSimRowPruned (best : Int) : List TokenEval -> Int
  | [] => best
  | t :: ts =>
      if t.approxDot + t.errBound ≤ best then
        maxSimRowPruned best ts
      else
        maxSimRowPruned (max best t.exactDot) ts

/-- Theorem T6b (`maxsim_token_list_prune_sound`):
    List-level induction proving that skipping every token whose certified upper bound
    `t.approxDot + t.errBound <= best` leaves `maxSimRowPruned best toks = maxSimRowExact best toks`
    bit-exact invariant for arbitrary running incumbents and token lists. -/
theorem maxsim_token_list_prune_sound
    (best : Int) (toks : List TokenEval)
    (hvalid : TokensBoundValid toks) :
    maxSimRowPruned best toks = maxSimRowExact best toks := by
  induction toks generalizing best with
  | nil => rfl
  | cons t ts ih =>
    rcases hvalid with ⟨heps, herr, hts⟩
    dsimp only [maxSimRowPruned, maxSimRowExact]
    split
    · rename_i hprune
      have hmax : max best t.exactDot = best :=
        maxsim_token_prune_sound t.exactDot t.approxDot t.errBound best heps herr hprune
      rw [hmax]
      exact ih best hts
    · exact ih (max best t.exactDot) hts

-- ============================================================================
-- 4. T6c: Document-Level & Progressive Mid-Document Early Exit Soundness
-- ============================================================================

/-- Per-query-token row summary pairing exact `rowMax` with certified `rowUpper`. -/
structure QueryRowSummary where
  rowMax : Int
  rowUpper : Int

/-- Exact document MaxSim score `sum_i rowMax_i`. -/
def docMaxSim : List QueryRowSummary -> Int
  | [] => 0
  | r :: rs => r.rowMax + docMaxSim rs

/-- Document upper bound `sum_i rowUpper_i`. -/
def docUpperSum : List QueryRowSummary -> Int
  | [] => 0
  | r :: rs => r.rowUpper + docUpperSum rs

/-- Every query token row satisfies `rowMax_i <= rowUpper_i`. -/
def AllRowsBounded : List QueryRowSummary -> Prop
  | [] => True
  | r :: rs => r.rowMax ≤ r.rowUpper ∧ AllRowsBounded rs

theorem docMaxSim_le_docUpperSum
    (rows : List QueryRowSummary)
    (hrows : AllRowsBounded rows) :
    docMaxSim rows ≤ docUpperSum rows := by
  induction rows with
  | nil => exact Int.le_refl 0
  | cons r rs ih =>
    rcases hrows with ⟨hr, hrs⟩
    exact Int.add_le_add hr (ih hrs)

theorem docMaxSim_append (xs ys : List QueryRowSummary) :
    docMaxSim (xs ++ ys) = docMaxSim xs + docMaxSim ys := by
  induction xs with
  | nil =>
    dsimp only [List.nil_append, docMaxSim]
    exact (Int.zero_add (docMaxSim ys)).symm
  | cons r rs ih =>
    dsimp only [List.cons_append, docMaxSim]
    rw [ih, Int.add_assoc]

/-- Theorem T6c-1 (`maxsim_doc_early_exit_sound`):
    If for every query token `i`, `maxSimRow_i <= upper_i`, and `sum_i upper_i <= tau_k`,
    then `docMaxSim <= tau_k`, certifying exact Top-k invariance under document-level early exit. -/
theorem maxsim_doc_early_exit_sound
    (rows : List QueryRowSummary) (tau_k : Int)
    (hrows : AllRowsBounded rows)
    (hexit : docUpperSum rows ≤ tau_k) :
    docMaxSim rows ≤ tau_k :=
  Int.le_trans (docMaxSim_le_docUpperSum rows hrows) hexit

/-- Theorem T6c-2 (`maxsim_doc_progressive_early_exit_sound`):
    Mid-document progressive early exit: after scoring query prefix `scored` exactly and
    upper-bounding the unscored suffix `remaining`, if `docMaxSim scored + docUpperSum remaining <= tau_k`,
    then the full document score `docMaxSim (scored ++ remaining) <= tau_k`. -/
theorem maxsim_doc_progressive_early_exit_sound
    (scored remaining : List QueryRowSummary) (tau_k : Int)
    (hrem : AllRowsBounded remaining)
    (hexit : docMaxSim scored + docUpperSum remaining ≤ tau_k) :
    docMaxSim (scored ++ remaining) ≤ tau_k := by
  rw [docMaxSim_append]
  have h1 : docMaxSim scored + docMaxSim remaining ≤ docMaxSim scored + docUpperSum remaining :=
    Int.add_le_add (Int.le_refl (docMaxSim scored)) (docMaxSim_le_docUpperSum remaining hrem)
  exact Int.le_trans h1 hexit

-- ============================================================================
-- 5. T6d: Exact LITHE Orthogonal / Twin-Hadamard MaxSim & Top-k Invariance
-- ============================================================================

/-- `d`-scaled orthogonality of transform `T` with respect to inner product `ip` (`T^T T = d * I`). -/
def IsScaledOrth {V : Type} (ip : V -> V -> Int) (d : Int) (T : V -> V) : Prop :=
  ∀ x y, ip (T x) (T y) = d * ip x y

/-- Exact row MaxSim over a nonempty document `(d0, ds)` for query token `q`. -/
def rowMaxIp {V : Type} (ip : V -> V -> Int) (q : V) : V -> List V -> Int
  | d0, [] => ip q d0
  | d0, d1 :: ds => max (ip q d0) (rowMaxIp ip q d1 ds)

/-- Exact document MaxSim over query token list `qs` and nonempty document `(d0, ds)`. -/
def docMaxSimIp {V : Type} (ip : V -> V -> Int) : List V -> V -> List V -> Int
  | [], _, _ => 0
  | q :: qs, d0, ds => rowMaxIp ip q d0 ds + docMaxSimIp ip qs d0 ds

theorem rowMaxIp_scaled_orth {V : Type} (ip : V -> V -> Int) (d : Int) (T : V -> V)
    (hd : 0 < d) (hT : IsScaledOrth ip d T) (q d0 : V) (ds : List V) :
    rowMaxIp ip (T q) (T d0) (ds.map T) = d * rowMaxIp ip q d0 ds := by
  induction ds generalizing d0 with
  | nil =>
    dsimp only [List.map, rowMaxIp]
    exact hT q d0
  | cons d1 tl ih =>
    dsimp only [List.map, rowMaxIp]
    rw [hT q d0, ih d1, mul_max_of_pos hd]

theorem docMaxSimIp_scaled_orth {V : Type} (ip : V -> V -> Int) (d : Int) (T : V -> V)
    (hd : 0 < d) (hT : IsScaledOrth ip d T) (qs : List V) (d0 : V) (ds : List V) :
    docMaxSimIp ip (qs.map T) (T d0) (ds.map T) = d * docMaxSimIp ip qs d0 ds := by
  induction qs with
  | nil =>
    dsimp only [List.map, docMaxSimIp]
    exact (Int.mul_zero d).symm
  | cons q rest ih =>
    dsimp only [List.map, docMaxSimIp]
    rw [rowMaxIp_scaled_orth ip d T hd hT q d0 ds, ih, ← Int.mul_add]

/-- Theorem T6d-1 (`maxsim_lithe_invariance_exact`):
    Any `d`-scaled orthogonal transform `T` (`T^T T = d * I`, `d > 0`) scales every pairwise dot
    product, every query-token row MaxSim, and every document MaxSim by the exact positive constant
    `d`, preserving token `argmax` comparisons and document Top-k rankings identically (`0` loss!). -/
theorem maxsim_lithe_invariance_exact
    {V : Type} (ip : V -> V -> Int) (d : Int) (T : V -> V)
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
        docMaxSimIp ip qs a0 as_ < docMaxSimIp ip qs b0 bs)) := by
  have hd_nn : 0 ≤ d := Int.le_of_lt hd
  refine ⟨hT, ?_, ?_, ?_⟩
  · intro q x y
    rw [hT q x, hT q y]
    refine ⟨⟨fun h => Int.le_of_mul_le_mul_left h hd,
             fun h => Int.mul_le_mul_of_nonneg_left h hd_nn⟩,
            ⟨fun h => Int.lt_of_mul_lt_mul_left h hd_nn,
             fun h => Int.mul_lt_mul_of_pos_left h hd⟩⟩
  · intro qs d0 ds
    exact docMaxSimIp_scaled_orth ip d T hd hT qs d0 ds
  · intro qs a0 as_ b0 bs
    rw [docMaxSimIp_scaled_orth ip d T hd hT qs a0 as_,
        docMaxSimIp_scaled_orth ip d T hd hT qs b0 bs]
    refine ⟨⟨fun h => Int.le_of_mul_le_mul_left h hd,
             fun h => Int.mul_le_mul_of_nonneg_left h hd_nn⟩,
            ⟨fun h => Int.lt_of_mul_lt_mul_left h hd_nn,
             fun h => Int.mul_lt_mul_of_pos_left h hd⟩⟩

/-- Concrete 4D integer vector witnessing Twin-Hadamard `diag(S_out H_2 S_in, S_out H_2 S_in)`. -/
structure Vec4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int

def dot4 (a b : Vec4) : Int :=
  a.x0 * b.x0 + a.x1 * b.x1 + a.x2 * b.x2 + a.x3 * b.x3

/-- Signed Twin-Hadamard block transform `T = diag(S_out H_2 S_in, S_out H_2 S_in)` (`d = 2`). -/
def twinHadamard4 (si0 si1 so0 so1 : Int) (v : Vec4) : Vec4 :=
  { x0 := so0 * (si0 * v.x0 + si1 * v.x1)
    x1 := so1 * (si0 * v.x0 - si1 * v.x1)
    x2 := so0 * (si0 * v.x2 + si1 * v.x3)
    x3 := so1 * (si0 * v.x2 - si1 * v.x3) }

private theorem pair_hadamard_identity
    (si0 si1 so0 so1 a0 a1 b0 b1 : Int)
    (hsi0 : si0 * si0 = 1) (hsi1 : si1 * si1 = 1)
    (hso0 : so0 * so0 = 1) (hso1 : so1 * so1 = 1) :
    (so0 * (si0 * a0 + si1 * a1)) * (so0 * (si0 * b0 + si1 * b1)) +
    (so1 * (si0 * a0 - si1 * a1)) * (so1 * (si0 * b0 - si1 * b1)) =
      2 * (a0 * b0 + a1 * b1) := by
  have hfac : ∀ s u v : Int, s * s = 1 → (s * u) * (s * v) = u * v := by
    intro s u v hs
    calc (s * u) * (s * v)
        = s * (u * (s * v)) := Int.mul_assoc s u (s * v)
      _ = s * ((s * v) * u) := by rw [Int.mul_comm u (s * v)]
      _ = s * (s * (v * u)) := by rw [Int.mul_assoc s v u]
      _ = (s * s) * (v * u) := (Int.mul_assoc s s (v * u)).symm
      _ = 1 * (v * u) := by rw [hs]
      _ = v * u := Int.one_mul (v * u)
      _ = u * v := Int.mul_comm v u
  rw [hfac so0 _ _ hso0, hfac so1 _ _ hso1]
  have h2sq : ∀ p q r t : Int, (p + q) * (r + t) + (p - q) * (r - t) = 2 * (p * r + q * t) := by
    intro p q r t
    have h1 : (p + q) * (r + t) = p * r + p * t + (q * r + q * t) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have h2 : (p - q) * (r - t) = (p * r + -(p * t)) + (-(q * r) + q * t) := by
      rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg,
          Int.add_mul, Int.mul_add, Int.mul_add,
          Int.mul_neg, Int.neg_mul, Int.neg_mul_neg]
    rw [h1, h2]
    calc (p * r + p * t + (q * r + q * t)) + ((p * r + -(p * t)) + (-(q * r) + q * t))
        = (p * r + p * t + (p * r + -(p * t))) + ((q * r + q * t) + (-(q * r) + q * t)) := by
          rw [Int.add_assoc (p * r + p * t), ← Int.add_assoc (q * r + q * t),
              Int.add_comm (q * r + q * t) (p * r + -(p * t)),
              Int.add_assoc (p * r + -(p * t)), ← Int.add_assoc (p * r + p * t)]
      _ = (p * r + p * r) + (q * t + q * t) := by
          have c1 : p * r + p * t + (p * r + -(p * t)) = p * r + p * r := by
            rw [Int.add_assoc (p * r) (p * t), Int.add_comm (p * t) (p * r + -(p * t)),
                Int.add_assoc (p * r) (-(p * t)) (p * t), Int.add_comm (-(p * t)) (p * t),
                ← Int.sub_eq_add_neg, Int.sub_self, Int.add_zero]
          have c2 : (q * r + q * t) + (-(q * r) + q * t) = q * t + q * t := by
            rw [Int.add_comm (q * r) (q * t), Int.add_assoc (q * t) (q * r),
                ← Int.add_assoc (q * r) (-(q * r)) (q * t),
                ← Int.sub_eq_add_neg, Int.sub_self, Int.zero_add]
          rw [c1, c2]
      _ = (p * r + q * t) + (p * r + q * t) := by
          calc (p * r + p * r) + (q * t + q * t)
              = p * r + (p * r + (q * t + q * t)) := Int.add_assoc _ _ _
            _ = p * r + ((q * t + q * t) + p * r) := by rw [Int.add_comm (p * r) (q * t + q * t)]
            _ = p * r + (q * t + (q * t + p * r)) := by rw [Int.add_assoc (q * t) (q * t) (p * r)]
            _ = p * r + (q * t + (p * r + q * t)) := by rw [Int.add_comm (q * t) (p * r)]
            _ = (p * r + q * t) + (p * r + q * t) := (Int.add_assoc (p * r) (q * t) (p * r + q * t)).symm
      _ = 2 * (p * r + q * t) := by
          change (p * r + q * t) + (p * r + q * t) = (1 + 1) * (p * r + q * t)
          rw [Int.add_mul, Int.one_mul]
  rw [h2sq (si0 * a0) (si1 * a1) (si0 * b0) (si1 * b1)]
  rw [hfac si0 a0 b0 hsi0, hfac si1 a1 b1 hsi1]

/-- Theorem T6d-2 (`twinHadamard4_is_scaled_orth`):
    Constructive proof that signed Twin-Hadamard `diag(S_out H_2 S_in, S_out H_2 S_in)` satisfies
    `IsScaledOrth dot4 2` for every valid sign choice `s_i^2 = 1`. -/
theorem twinHadamard4_is_scaled_orth
    (si0 si1 so0 so1 : Int)
    (hsi0 : si0 * si0 = 1) (hsi1 : si1 * si1 = 1)
    (hso0 : so0 * so0 = 1) (hso1 : so1 * so1 = 1) :
    IsScaledOrth dot4 2 (twinHadamard4 si0 si1 so0 so1) := by
  intro a b
  dsimp only [dot4, twinHadamard4]
  have h1 := pair_hadamard_identity si0 si1 so0 so1 a.x0 a.x1 b.x0 b.x1 hsi0 hsi1 hso0 hso1
  have h2 := pair_hadamard_identity si0 si1 so0 so1 a.x2 a.x3 b.x2 b.x3 hsi0 hsi1 hso0 hso1
  rw [Int.add_assoc (so0 * (si0 * a.x0 + si1 * a.x1) * (so0 * (si0 * b.x0 + si1 * b.x1)) +
                      so1 * (si0 * a.x0 - si1 * a.x1) * (so1 * (si0 * b.x0 - si1 * b.x1))),
      h1, h2, ← Int.mul_add, Int.add_assoc (a.x0 * b.x0 + a.x1 * b.x1)]

-- ============================================================================
-- 6. T6e: Zero-Axiom Concrete Non-Vacuity Witness (`ESC-05` Cure)
-- ============================================================================

def witnessToks : List TokenEval :=
  [ { exactDot := 12, approxDot := 11, errBound := 2 }
  , { exactDot := 7,  approxDot := 6,  errBound := 3 }
  , { exactDot := 15, approxDot := 14, errBound := 2 }
  , { exactDot := 9,  approxDot := 8,  errBound := 4 } ]

def witnessRows : List QueryRowSummary :=
  [ { rowMax := 5, rowUpper := 6 }
  , { rowMax := 4, rowUpper := 5 } ]

def witnessQ : List Vec4 := [{ x0 := 2, x1 := 1, x2 := 0, x3 := 1 }]
def witnessDocA0 : Vec4 := { x0 := 1, x1 := 1, x2 := 1, x3 := 0 }
def witnessDocAs : List Vec4 := [{ x0 := 0, x1 := 2, x2 := 0, x3 := 1 }]
def witnessDocB0 : Vec4 := { x0 := 3, x1 := 0, x2 := 0, x3 := 2 }
def witnessDocBs : List Vec4 := [{ x0 := 1, x1 := 0, x2 := 1, x3 := 1 }]

/-- Theorem T6e (`maxsim_concrete_non_vacuity_witness`):
    Zero-axiom (`[]`) concrete `ESC-05` non-vacuity witness showing that all predicates
    (`TokensBoundValid`, `AllRowsBounded`, `IsScaledOrth dot4 2`) are simultaneously inhabited,
    token #2 (`approx=6, eps=3 -> UB=9 <= 12`) and token #4 (`UB=12 <= 15`) are strictly pruned
    while preserving exact row MaxSim `15`, document early exit holds at `tau_k = 11`, and signed
    Twin-Hadamard scales doc MaxSim `(3 < 8)` to exact `(6 < 16)` with zero approximation loss. -/
theorem maxsim_concrete_non_vacuity_witness :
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
    docMaxSimIp dot4 (witnessQ.map T) (T witnessDocB0) (witnessDocBs.map T) = 16 := by
  dsimp only
  refine ⟨?_, rfl, rfl, ?_, Int.NonNeg.mk 0, Int.NonNeg.mk 2, rfl, rfl, rfl, rfl, rfl⟩
  · exact ⟨Int.NonNeg.mk 2, Int.NonNeg.mk 1,
           Int.NonNeg.mk 3, Int.NonNeg.mk 2,
           Int.NonNeg.mk 2, Int.NonNeg.mk 1,
           Int.NonNeg.mk 4, Int.NonNeg.mk 3,
           True.intro⟩
  · exact ⟨Int.NonNeg.mk 1, Int.NonNeg.mk 1, True.intro⟩

-- Explicit axiom audits on every headline theorem
#print axioms maxsim_token_prune_sound
#print axioms maxsim_token_list_prune_sound
#print axioms maxsim_doc_early_exit_sound
#print axioms maxsim_doc_progressive_early_exit_sound
#print axioms maxsim_lithe_invariance_exact
#print axioms twinHadamard4_is_scaled_orth
#print axioms maxsim_concrete_non_vacuity_witness

end EZLattice.MaxSimCert
