-- Negative control 11: Mismatched GQA fold (Ainv * A != 1) breaks exact attention output invariance.
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_mismatched_gqa_fold :
    ∀ (W_O A Ainv v : Int),
      W_O * (Ainv * (A * v)) = W_O * v := by
  intro W_O A Ainv v
  -- Counterexample: W_O = 1, A = 2, Ainv = 1, v = 1 => 2 != 1!
  omega
