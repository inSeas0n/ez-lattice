/-
  Mandatory Failing Negative Control (`neg_maxsim_03_non_ortho_rank_flip.lean`).
  Falsely claims a non-orthogonal transform `T(x0, x1) = (3 * x0, x1)` preserves document
  MaxSim ranking: for `q = (1, 2)`, `d1 = (1, 1)` (`dot = 3`) < `d2 = (0, 2)` (`dot = 4`),
  yet `T(q) = (3, 2)` gives `dot(T q, T d1) = 11 > dot(T q, T d2) = 4` (strict rank flip!).
  MUST fail `lake env lean -D warningAsError=true -D warn.sorry=true` with `rc=1` and `decide` falsity!
-/
namespace EZLattice.NegMaxSim03

def dot2 (a b : Int × Int) : Int := a.1 * b.1 + a.2 * b.2
def nonOrtho (v : Int × Int) : Int × Int := (3 * v.1, v.2)

theorem bad_non_ortho_preserves_rank :
    let q : Int × Int := (1, 2)
    let d1 : Int × Int := (1, 1)
    let d2 : Int × Int := (0, 2)
    dot2 q d1 < dot2 q d2 → dot2 (nonOrtho q) (nonOrtho d1) < dot2 (nonOrtho q) (nonOrtho d2) := by
  decide

end EZLattice.NegMaxSim03
