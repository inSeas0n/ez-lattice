"""EZ-Lattice: Anisotropic SVD + Bin-Packed Mixed-Lattice Quantization & Progressive Retrieval."""

from .ezkv_codec import (
    EZKV_HEADER_SIZE,
    EZKV_MAGIC,
    EZKV_VERSION,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    EzKvHeader,
    build_identity_ezkv_artifact,
    ezkv_profile_bytes_per_head_token,
    load_ezkv_artifact,
    load_ezkv_header,
    verify_ezkv_roundtrip,
    write_ezkv_artifact,
)
from .kv_v2 import KvV2Calibration, from_ezkv, to_ezkv

__version__ = "2.0.0"

__all__ = [
    "EZKV_HEADER_SIZE",
    "EZKV_MAGIC",
    "EZKV_VERSION",
    "PROFILE_EZLATTICE2_64B",
    "PROFILE_EZLATTICE3_96B",
    "EzKvArtifact",
    "EzKvHeader",
    "KvV2Calibration",
    "__version__",
    "build_identity_ezkv_artifact",
    "ezkv_profile_bytes_per_head_token",
    "from_ezkv",
    "load_ezkv_artifact",
    "load_ezkv_header",
    "to_ezkv",
    "verify_ezkv_roundtrip",
    "write_ezkv_artifact",
]
