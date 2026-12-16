-- Negative control 13: Non-covariant coarse Voronoi quantizer (tie drift d != 0) breaks uint16 round-trip.
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_noncovariant_voronoi_wrap :
    ∀ (q u c d : Int),
      0 < q -> d ≠ 0 -> (u - q * c) - q * (0 - c + d) = u := by
  intro q u c d hq hd
  -- Counterexample: q = 4, u = 1, c = 1, d = 1 => u - 4*1 != u!
  omega
