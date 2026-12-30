/-
  Mandatory Failing Negative Control 3 (`neg_pageskip_03_drop_cardinality_factor.lean`).
  Falsely drops the `N_skip` cardinality factor (`2` omitted tokens of weight `1` sum to `2 > 1`).
  MUST fail standalone `lean` with `rc=1` on `decide` falsity!
-/
namespace EZLattice.NegPageSkip03

def weightTotal : List (Int × Int) → Int
  | [] => 0
  | (w, _) :: xs => w + weightTotal xs

theorem bad_drop_cardinality_factor :
    weightTotal [(1, 8), (1, -6)] ≤ 1 := by
  decide

end EZLattice.NegPageSkip03
