-- Negative control 12: Unbilled page scale (omitting bScale > 0) violates true page bit accounting.
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_unbilled_page_scale :
    ∀ (T bPayload bScale : Nat),
      1 ≤ T -> 0 < bScale -> T * bPayload + bScale ≤ T * bPayload := by
  intro T bPayload bScale hT hb
  -- Counterexample: T = 16, bPayload = 256, bScale = 16 => 4112 <= 4096 is false!
  omega
