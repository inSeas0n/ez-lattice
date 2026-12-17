-- Negative control 15: Splitting a single coordinate out of a 2x2 RoPE pair breaks position invariance.
-- Demonstrates why dense Post-RoPE SVD splitting (j, j + D/2) leaks static bias into the dropped tail!
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_split_rope_pair_drift :
    ∀ (c s x y : Int),
      c * c + s * s = 1 ->
      (c * x - s * y) * (c * x - s * y) = x * x := by
  intro c s x y _
  -- Counterexample: c = 0, s = 1, x = 1, y = 0 => 0 != 1!
  omega
