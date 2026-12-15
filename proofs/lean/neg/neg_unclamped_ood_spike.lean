/-
  Mandatory Failing Negative Control 6 (`neg_unclamped_ood_spike.lean`).
  Claims the attention logit ceiling `epsTop + epsBands + qTailNorm * tauOOD` holds
  globally WITHOUT an adaptive OOD tail-energy gate when `tailNorm` is unbounded — MUST fail (rc=1)!
-/
namespace EZLattice.Neg6

theorem bad_unclamped_ood_spike
    (eTop eBands eTail epsTop epsBands qTailNorm tailNorm tauOOD : Int)
    (hq : 0 < qTailNorm)
    (htop : -epsTop ≤ eTop ∧ eTop ≤ epsTop)
    (hbands : -epsBands ≤ eBands ∧ eBands ≤ epsBands)
    (htail : -qTailNorm * tailNorm ≤ eTail ∧ eTail ≤ qTailNorm * tailNorm) :
    eTop + eBands + eTail ≤ epsTop + epsBands + qTailNorm * tauOOD := by
  omega

end EZLattice.Neg6
