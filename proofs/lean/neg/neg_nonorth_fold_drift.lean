/-
  Mandatory Failing Negative Control 5 (`neg_nonorth_fold_drift.lean`).
  Claims an arbitrary non-orthogonal transform `[[1, 1], [0, 1]]` preserves Euclidean
  inner products on all vectors — MUST fail Lean 4.37.0 verification (rc=1)!
-/
namespace EZLattice.Neg5

def shear2 (x0 x1 : Int) : Int × Int := (x0 + x1, x1)

theorem bad_nonorth_preserves_dot (x0 x1 y0 y1 : Int) :
    let ax := shear2 x0 x1
    let ay := shear2 y0 y1
    ax.1 * ay.1 + ax.2 * ay.2 = x0 * y0 + x1 * y1 := by
  omega

end EZLattice.Neg5
