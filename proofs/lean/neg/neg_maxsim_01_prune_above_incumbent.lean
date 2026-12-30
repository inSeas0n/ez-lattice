/-
  Mandatory Failing Negative Control (`neg_maxsim_01_prune_above_incumbent.lean`).
  Falsely claims skipping a token when `s_hat <= best` WITHOUT checking `s_hat + eps <= best`
  (here `s = 13, s_hat = 10, eps = 3, best = 12`, so `s_hat + eps = 13 > best = 12`) preserves
  `max best s = best`.
  MUST fail `lake env lean -D warningAsError=true -D warn.sorry=true` with `rc=1` and `decide` falsity!
-/
namespace EZLattice.NegMaxSim01

theorem bad_prune_above_incumbent :
    let s : Int := 13
    let s_hat : Int := 10
    let eps : Int := 3
    let best : Int := 12
    (0 ≤ eps ∧ (s - s_hat).natAbs ≤ eps.natAbs ∧ s_hat ≤ best) → max best s = best := by
  decide

end EZLattice.NegMaxSim01
