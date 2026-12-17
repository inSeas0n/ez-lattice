-- Negative control 16: Omitting final inverse H_inv on FWHT-encoded Values breaks exact attention output.
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_missing_fwht_inverse :
    ∀ (a b : Int),
      a + b = a := by
  intro a b
  -- Counterexample: Hadamard sum a + b != a whenever b != 0 (e.g., a = 1, b = 1 => 2 != 1)!
  omega
