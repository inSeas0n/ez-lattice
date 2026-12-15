/-
  Mandatory Failing Negative Control 2 (`neg_missing_bonferroni.lean`).
  Claims multi-band progressive pruning keeps total failure rate <= delta without
  Bonferroni splitting (allowing each of 2 bands to consume full delta) — MUST fail (rc=1)!
-/
namespace EZLattice.Neg2

theorem bad_missing_bonferroni (p1 p2 delta : Int)
    (hd : 0 < delta) (h1 : p1 ≤ delta) (h2 : p2 ≤ delta) :
    p1 + p2 ≤ delta := by
  omega

end EZLattice.Neg2
