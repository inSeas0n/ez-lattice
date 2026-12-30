/-
  Mandatory Failing Negative Control 2 (`neg_pageskip_02_existential_gqa_head.lean`).
  Falsely claims that skipping a shared KV page when only ONE GQA head (`g = 0`, `blockMax 0 = 0 ≤ 20 - 14`)
  is dominated implies ALL heads (`g = 1`, `blockMax 1 = 19`) are dominated.
  MUST fail standalone `lean` with `rc=1` on `decide` falsity!
-/
namespace EZLattice.NegPageSkip02

theorem bad_existential_gqa_skip :
    let bm0 : Int := 0
    let bm1 : Int := 19
    let ms0 : Int := 20
    let ms1 : Int := 20
    let tau : Int := 14
    (bm0 ≤ ms0 - tau ∨ bm1 ≤ ms1 - tau) → (bm0 ≤ ms0 - tau ∧ bm1 ≤ ms1 - tau) := by
  decide

end EZLattice.NegPageSkip02
