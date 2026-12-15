/-
  Mandatory Failing Negative Control 3 (`neg_dropped_tail_cs.lean`).
  Omits the dropped-tail Cauchy-Schwarz slab `tailCS` from the zero-FN CapCover
  threshold — MUST fail Lean 4.37.0 verification with exit code 1!
-/
namespace EZLattice.Neg3

theorem bad_capcover_without_tail_cs (ipAct ipHatAct ipTail errCov tau : Int)
    (hcov : ipAct - ipHatAct ≤ errCov)
    (hmember : tau ≤ ipAct + ipTail) :
    tau - errCov ≤ ipHatAct := by
  omega

end EZLattice.Neg3
