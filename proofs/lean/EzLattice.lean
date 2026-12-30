import EZLatticeAllocation
import CompositeBandBounds
import FusedBasisSafety
import MetricValueFolding
import EzKvInterop
import MaxSimCertProof
import CertifiedPageSkipProof

/-!
# EZ-Lattice Umbrella Library (`EzLattice.lean`)

Single-import umbrella module exporting all six positive Pure-`Init` Lean 4.37.0 proof
modules:
- `EZLatticeAllocation` (`EZLattice.Allocation`, Theorem T1: 7 audited theorems)
- `CompositeBandBounds` (`EZLattice.Bounds`, Theorem T2: 12 audited theorems)
- `FusedBasisSafety` (`EZLattice.Safety`, Theorem T3: 10 audited theorems)
- `MetricValueFolding` (`EZLattice.MetricFolding`, Theorem T4: 14 audited theorems)
- `EzKvInterop` (`EZLattice.EzKvInterop`, Theorem T5: 3 audited theorems)
- `MaxSimCertProof` (`EZLattice.MaxSimCert`, Theorem T6: 7 audited theorems, 0 `Classical.choice`)

for minimal-import `Challenge.lean` verification and multi-kernel `lean4export` replay.
-/
