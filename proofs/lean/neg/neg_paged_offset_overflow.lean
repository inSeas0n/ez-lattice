-- Negative control 14: Paged addressing with unchecked offset (off >= pageSize) allows collisions.
-- MUST FAIL (exit rc=1) when compiled with `lean -D warningAsError=true`.
theorem neg_paged_offset_overflow :
    ∀ (pageSize p1 o1 p2 o2 : Nat),
      0 < pageSize -> p1 * pageSize + o1 = p2 * pageSize + o2 -> p1 = p2 ∧ o1 = o2 := by
  intro pageSize p1 o1 p2 o2 hp heq
  -- Counterexample: pageSize = 16, p1 = 0, o1 = 16, p2 = 1, o2 = 0 => 16 = 16 but (0,16) != (1,0)!
  omega
