-- Negative control 10: Negative Tikhonov damping (lam < 0) breaks the residual ceiling gErr <= zErr.
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_negative_tikhonov_blowup :
    ∀ (zErr gErr lam invNormSq : Int),
      zErr = gErr + lam * invNormSq -> 0 ≤ invNormSq -> gErr ≤ zErr := by
  intro zErr gErr lam invNormSq hdecomp hinv
  -- Counterexample: lam = -1, invNormSq = 4, gErr = 10, zErr = 6 => gErr (10) > zErr (6)!
  omega
