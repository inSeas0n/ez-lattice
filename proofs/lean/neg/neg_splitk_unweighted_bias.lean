/-
  Mandatory Failing Negative Control 9 (`neg_splitk_unweighted_bias.lean`).
  Falsely claims unweighted tile averaging `(o1 + o2)` equals the exact Split-K weighted
  average when tile partition sums `z1 != z2` — MUST fail (rc=1)!
-/
namespace EZLattice.Neg9

theorem bad_splitk_unweighted_bias (z1 z2 o1 o2 : Int) (h1 : 0 < z1) (h2 : 0 < z2) :
    2 * (z1 * o1 + z2 * o2) = (z1 + z2) * (o1 + o2) := by
  omega

end EZLattice.Neg9
