/-
  Mandatory Failing Negative Control 8 (`neg_rope_nonorth_drift.lean`).
  Falsely claims a non-unit rotary transform (`c^2 + s^2 != 1`) preserves raw unscaled
  inner products `dot2 (R q) (R k) = dot2 q k` — MUST fail (rc=1)!
-/
namespace EZLattice.Neg8

theorem bad_rope_nonorth_drift (c s qx qy kx ky : Int) :
    (c * qx - s * qy) * (c * kx - s * ky) + (s * qx + c * qy) * (s * kx + c * ky) =
      qx * kx + qy * ky := by
  omega

end EZLattice.Neg8
