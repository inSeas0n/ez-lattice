/-
  Mandatory Failing Negative Control 4 (`neg_free_metadata_rate.lean`).
  Attempts to ignore nonzero per-vector metadata bits `m > 0` while claiming total
  end-to-end bits stay within a tight payload-only budget `B_tot` — MUST fail (rc=1)!
-/
namespace EZLattice.Neg4

theorem bad_free_metadata_rate (p m B_tot : Int)
    (hm : 0 < m) (hp : p = B_tot) :
    p + m ≤ B_tot := by
  omega

end EZLattice.Neg4
