-- Negative control 17: Misaligned (odd) head_dim breaks whole-pair RoPE reconstruction `2 * (headDim / 2) = headDim`.
-- Demonstrates why `.ezkv` containers MUST reject odd `head_dim` fail-closed (orphaned trailing coordinate).
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_ezkv_misaligned_head_dim :
    ∀ (headDim : Nat),
      0 < headDim -> 2 * (headDim / 2) = headDim := by
  intro headDim _
  -- Counterexample: headDim = 127 => 2 * (127 / 2) = 126 != 127 (orphaned RoPE coordinate)!
  omega
