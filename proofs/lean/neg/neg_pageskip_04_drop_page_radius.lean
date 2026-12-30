/-
  Mandatory Failing Negative Control 4 (`neg_pageskip_04_drop_page_radius.lean`).
  Falsely bounds `q · k ≤ q · c` by dropping the `||q|| * R_page` radius slack term.
  MUST fail standalone `lean` with `rc=1` on `decide` falsity!
-/
namespace EZLattice.NegPageSkip04

theorem bad_drop_page_radius :
    let q0 : Int := 3
    let q1 : Int := 4
    let c0 : Int := 0
    let c1 : Int := 0
    let k0 : Int := 1
    let k1 : Int := 2
    q0 * k0 + q1 * k1 ≤ q0 * c0 + q1 * c1 := by
  decide

end EZLattice.NegPageSkip04
