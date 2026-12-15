/-
  Mandatory Failing Negative Control 1 (`neg_iso_beats_svd.lean`).
  Claims isotropic variance equalization strictly beats SVD allocation on a strictly
  anisotropic spectrum — MUST fail Lean 4.37.0 verification with exit code 1!
-/
namespace EZLattice.Neg1

theorem bad_iso_beats_svd (v1 v2 psi1 psi2 : Int)
    (hv : v2 < v1) (hpsi : psi1 < psi2) :
    (v1 + v2) * (psi1 + psi2) ≤ 2 * (v1 * psi1 + v2 * psi2) := by
  omega

end EZLattice.Neg1
