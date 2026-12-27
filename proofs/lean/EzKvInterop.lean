/-
  EZ-Lattice v2.1.0 Pillar I — Theorem T5:
    `.ezkv` v1 Binary Container Interoperability Invariants (SphereLUT <-> EZ-Lattice KV v2)
    * T5a (`ezkv_band_budget_exact`): Exact per-head-token and multi-token band byte accounting
      for `.ezkv` v1 Profile 1 (`ezlattice2_64B`, exact 31 + 33 = 64 B = 8x vs FP16) and
      Profile 2 (`ezlattice3_96B`, exact 46 + 50 = 96 B = 16/3 vs FP16).
    * T5b (`ezkv_header_alignment_sound`): Whole-pair `headDim = 2 * p` container alignment
      soundness, exact per-entry byte size `9 * p + 5`, exact total container byte count,
      strict payload positivity above the 96-byte header+SHA256 envelope, and disjoint in-bounds
      RoPE pair coordinate mapping `(r, r + p)`.
    * T5c (`ezkv_non_vacuity_witness`): Constructive `ESC-05` non-vacuity witness instantiating
      `EzKvHeaderAligned` with the exact Qwen3-0.6B `.ezkv` layout (`L = 28`, `Hkv = 8`,
      `headDim = 128`, total `130,240 B`).

  Pure Init-only Lean 4.37.0 formalization:
    * Zero Mathlib dependency (zero imports)
    * Zero `sorry` / `sorryAx`
    * Zero `native_decide` / `Lean.ofReduceBool` / `grind`
    * Explicit `#print axioms` audit on every headline theorem
-/

namespace EZLattice.EzKvInterop

-- ============================================================================
-- 1. `.ezkv` v1 Container Geometry & Band-Budget Definitions
-- ============================================================================

/-- Fixed `.ezkv` v1 binary header size in bytes (`<8sIIIIIIII16s8s`). -/
def ezkvHeaderBytes : Nat := 64

/-- Fixed `.ezkv` v1 trailing SHA-256 digest size in bytes. -/
def ezkvDigestBytes : Nat := 32

/-- Structural layout parameters stored in the `.ezkv` v1 header. -/
structure EzKvLayout where
  numLayers : Nat
  numKvHeads : Nat
  headDim : Nat

/-- Per-`(layer, kv_head)` entry byte size in `.ezkv` v1:
    `mu_k_pre` (`4 * headDim`) + `perm_pairs` (`headDim / 2`) + `top_pair_count` (`1`)
    + `ood_cap_scale` (`4`). -/
def ezkvEntryBytes (headDim : Nat) : Nat :=
  4 * headDim + headDim / 2 + 1 + 4

/-- Exact `.ezkv` v1 payload byte count across all `(layer, kv_head)` entries. -/
def ezkvPayloadBytes (l : EzKvLayout) : Nat :=
  l.numLayers * l.numKvHeads * ezkvEntryBytes l.headDim

/-- Exact `.ezkv` v1 total file byte count (`header + payload + SHA-256`). -/
def ezkvTotalFileBytes (l : EzKvLayout) : Nat :=
  ezkvHeaderBytes + ezkvPayloadBytes l + ezkvDigestBytes

/-- Metadata-exact per-`(K, V)` head-token byte breakdown for an `.ezkv` v1 profile. -/
structure EzKvBandBudget where
  kTopBytes : Nat
  kNvE8Bytes : Nat
  kE8qBytes : Nat
  vNvE8Bytes : Nat
  vResidBytes : Nat

def ezkvKeyBytes (b : EzKvBandBudget) : Nat :=
  b.kTopBytes + b.kNvE8Bytes + b.kE8qBytes

def ezkvValBytes (b : EzKvBandBudget) : Nat :=
  b.vNvE8Bytes + b.vResidBytes

def ezkvTotalHeadTokBytes (b : EzKvBandBudget) : Nat :=
  ezkvKeyBytes b + ezkvValBytes b

/-- Profile 1 (`ezlattice2_64B`): Key `31 B = (8+1) + (12+1) + (8+1)`,
    Value `33 B = (32+1) + 0`, total `64 B` (`8x` vs `512 B` FP16). -/
def profile1Budget : EzKvBandBudget :=
  { kTopBytes := 9, kNvE8Bytes := 13, kE8qBytes := 9, vNvE8Bytes := 33, vResidBytes := 0 }

/-- Profile 2 (`ezlattice3_96B`): Key `46 B = (16+1) + (28+1) + 0`,
    Value `50 B = (32+1) + (16+1)`, total `96 B` (`16/3 = 5.333x` vs `512 B` FP16). -/
def profile2Budget : EzKvBandBudget :=
  { kTopBytes := 17, kNvE8Bytes := 29, kE8qBytes := 0, vNvE8Bytes := 33, vResidBytes := 17 }

/-- Uncompressed FP16 `(K, V)` byte cost per head-token (`2 tensors * 2 B * headDim`). -/
def fp16HeadTokBytes (headDim : Nat) : Nat :=
  4 * headDim

/-- Fail-closed `.ezkv` v1 header alignment predicate (`headDim = 2 * numPairs`,
    positive layer/head/pair counts, and `numPairs ≤ 256` for `uint8` pair indices). -/
def EzKvHeaderAligned (l : EzKvLayout) (numPairs : Nat) : Prop :=
  0 < l.numLayers ∧ 0 < l.numKvHeads ∧ 0 < numPairs ∧ numPairs ≤ 256 ∧ l.headDim = 2 * numPairs

/-- Concrete Qwen3-0.6B `.ezkv` v1 container layout (`L = 28`, `Hkv = 8`, `headDim = 128`). -/
def qwen3EzKvLayout : EzKvLayout :=
  { numLayers := 28, numKvHeads := 8, headDim := 128 }

-- ============================================================================
-- 2. T5a: Exact `.ezkv` Band-Budget & Compression Accounting
-- ============================================================================

/-- Theorem T5a (`ezkv_band_budget_exact`):
    For any token count `numTokens` and `.ezkv` band budget `b`, total `(K, V)` storage
    decomposes additively as `numTokens * ezkvKeyBytes b + numTokens * ezkvValBytes b`;
    Profile 1 (`ezlattice2_64B`) achieves exact `31 + 33 = 64 B` (`8x` vs FP16 for all
    `numTokens`), and Profile 2 (`ezlattice3_96B`) achieves exact `46 + 50 = 96 B`
    (`16/3` vs FP16 for all `numTokens`). -/
theorem ezkv_band_budget_exact (numTokens : Nat) (b : EzKvBandBudget) :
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
      3 * (numTokens * fp16HeadTokBytes 128) := by
  refine ⟨Nat.mul_add numTokens (ezkvKeyBytes b) (ezkvValBytes b),
    rfl, rfl, rfl, ?_, rfl, rfl, rfl, ?_⟩
  · rw [← Nat.mul_assoc 8, Nat.mul_comm 8 numTokens, Nat.mul_assoc numTokens]
    rfl
  · rw [← Nat.mul_assoc 16, Nat.mul_comm 16 numTokens, Nat.mul_assoc numTokens,
        ← Nat.mul_assoc 3, Nat.mul_comm 3 numTokens, Nat.mul_assoc numTokens]
    rfl

-- ============================================================================
-- 3. T5b: `.ezkv` Header Whole-Pair Alignment & Container Size Soundness
-- ============================================================================

/-- Theorem T5b (`ezkv_header_alignment_sound`):
    Every `.ezkv` layout satisfying `EzKvHeaderAligned l p` guarantees:
    (1) lossless whole-pair RoPE reconstruction `2 * (l.headDim / 2) = l.headDim` and `l.headDim % 2 = 0`;
    (2) exact per-entry byte size `ezkvEntryBytes l.headDim = 9 * p + 5`;
    (3) exact total container byte size `ezkvTotalFileBytes l = 96 + L * Hkv * (9 * p + 5)`;
    (4) strict positive payload above the 96-byte header+SHA256 floor;
    (5) every RoPE pair `r < p` maps to two distinct in-bounds coordinates `(r, r + p)`. -/
theorem ezkv_header_alignment_sound (l : EzKvLayout) (p : Nat)
    (h : EzKvHeaderAligned l p) :
    2 * (l.headDim / 2) = l.headDim ∧
    l.headDim % 2 = 0 ∧
    ezkvEntryBytes l.headDim = 9 * p + 5 ∧
    ezkvTotalFileBytes l =
      ezkvHeaderBytes + ezkvDigestBytes + l.numLayers * l.numKvHeads * (9 * p + 5) ∧
    ezkvHeaderBytes + ezkvDigestBytes < ezkvTotalFileBytes l ∧
    (∀ r, r < p → r < l.headDim ∧ r + p < l.headDim ∧ r ≠ r + p) := by
  rcases h with ⟨hL, hH, hp, _hpMax, hdim⟩
  have hdiv : l.headDim / 2 = p := by
    rw [hdim]
    exact Nat.mul_div_right p (Nat.succ_pos 1)
  have hmod : l.headDim % 2 = 0 := by
    rw [hdim]
    exact Nat.mul_mod_right 2 p
  have hentry : ezkvEntryBytes l.headDim = 9 * p + 5 := by
    unfold ezkvEntryBytes
    rw [hdim, Nat.mul_div_right p (Nat.succ_pos 1)]
    omega
  have htotal :
      ezkvTotalFileBytes l =
        ezkvHeaderBytes + ezkvDigestBytes + l.numLayers * l.numKvHeads * (9 * p + 5) := by
    unfold ezkvTotalFileBytes ezkvPayloadBytes
    rw [hentry]
    omega
  have hpos_lh : 0 < l.numLayers * l.numKvHeads := Nat.mul_pos hL hH
  have hpos_entry : 0 < 9 * p + 5 := by omega
  have hpos_payload : 0 < l.numLayers * l.numKvHeads * (9 * p + 5) :=
    Nat.mul_pos hpos_lh hpos_entry
  have hgt : ezkvHeaderBytes + ezkvDigestBytes < ezkvTotalFileBytes l := by
    rw [htotal]
    omega
  refine ⟨?_, hmod, hentry, htotal, hgt, ?_⟩
  · rw [hdiv, hdim]
  · intro r hr
    omega

-- ============================================================================
-- 4. T5c: Constructive Non-Vacuity Witness (`ESC-05`)
-- ============================================================================

/-- Theorem T5c (`ezkv_non_vacuity_witness`):
    Constructive non-vacuity witness showing `EzKvHeaderAligned` is inhabited by the
    exact Qwen3-0.6B `.ezkv` v1 container (`L = 28`, `Hkv = 8`, `headDim = 128`, `p = 64`),
    certifying exact entry (`581 B`), payload (`130,144 B`), total file (`130,240 B`),
    and Profile 1 (`64 B`) budgets simultaneously. -/
theorem ezkv_non_vacuity_witness :
    ∃ (l : EzKvLayout) (p : Nat),
      EzKvHeaderAligned l p ∧
      ezkvEntryBytes l.headDim = 581 ∧
      ezkvPayloadBytes l = 130144 ∧
      ezkvTotalFileBytes l = 130240 ∧
      ezkvTotalHeadTokBytes profile1Budget = 64 := by
  refine ⟨qwen3EzKvLayout, 64, ?_, rfl, rfl, rfl, rfl⟩
  exact ⟨Nat.succ_pos 27, Nat.succ_pos 7, Nat.succ_pos 63, Nat.le_of_ble_eq_true rfl, rfl⟩

-- Explicit axiom audits on every headline theorem
#print axioms ezkv_band_budget_exact
#print axioms ezkv_header_alignment_sound
#print axioms ezkv_non_vacuity_witness

end EZLattice.EzKvInterop
