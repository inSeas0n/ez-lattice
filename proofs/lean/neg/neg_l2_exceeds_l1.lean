/-
  Mandatory Failing Negative Control 7 (`neg_l2_exceeds_l1.lean`).
  Falsely claims that for non-negative band radii `r1, r2 >= 0`, the squared L1 sum
  is strictly less than the squared Euclidean L2 sum (`(r1 + r2)^2 < r1^2 + r2^2`) — MUST fail (rc=1)!
-/
namespace EZLattice.Neg7

theorem bad_l2_exceeds_l1 (r1 r2 : Int) (h1 : 0 ≤ r1) (h2 : 0 ≤ r2) :
    (r1 + r2) * (r1 + r2) < r1 * r1 + r2 * r2 := by
  omega

end EZLattice.Neg7
