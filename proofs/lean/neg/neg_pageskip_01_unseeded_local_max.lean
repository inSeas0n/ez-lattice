/-
  Mandatory Failing Negative Control 1 (`neg_pageskip_01_unseeded_local_max.lean`).
  Falsely claims an unseeded Split-K CTA's local max (`[4, 2]`) dominates the global max
  (`[20, 18, 4, 2]`). MUST fail standalone `lean` with `rc=1` on `decide` falsity!
-/
namespace EZLattice.NegPageSkip01

def listMax (init : Int) : List Int → Int
  | [] => init
  | x :: xs => listMax (if init < x then x else init) xs

theorem bad_unseeded_local_max_dominates_global :
    listMax (-100) [20, 18, 4, 2] ≤ listMax (-100) [4, 2] := by
  decide

end EZLattice.NegPageSkip01
