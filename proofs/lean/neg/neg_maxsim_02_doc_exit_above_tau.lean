/-
  Mandatory Failing Negative Control (`neg_maxsim_02_doc_exit_above_tau.lean`).
  Falsely claims document early exit is sound when `sum upper_i > tau_k`
  (here `rowMax = [6, 5]`, `rowUpper = [7, 6]`, `sum upper = 13 > tau_k = 10`,
  while true `docMaxSim = 11 > 10`).
  MUST fail `lake env lean -D warningAsError=true -D warn.sorry=true` with `rc=1` and `decide` falsity!
-/
namespace EZLattice.NegMaxSim02

theorem bad_doc_exit_above_tau :
    let rowMax0 : Int := 6
    let rowMax1 : Int := 5
    let upper0 : Int := 7
    let upper1 : Int := 6
    let tau_k : Int := 10
    (rowMax0 ≤ upper0 ∧ rowMax1 ≤ upper1 ∧ upper0 + upper1 ≤ tau_k + 3) →
      rowMax0 + rowMax1 ≤ tau_k := by
  decide

end EZLattice.NegMaxSim02
