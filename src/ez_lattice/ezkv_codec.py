"""Fail-closed `.ezkv` v1 binary container codec bit-compatible with SphereLUT.

Binary wire format (little-endian, 100% metadata-exact):
  - Fixed 64-byte header (`struct <8sIIIIIIII16s8s`):
      * `magic`:               8 bytes (`b"EZKV1\\x00\\x00\\x00"`)
      * `version`:             uint32 (`1`)
      * `profile_id`:          uint32 (`1` = `ezlattice2_64B`, `2` = `ezlattice3_96B`)
      * `num_layers`:          uint32 (`>= 1`)
      * `num_kv_heads`:        uint32 (`>= 1`)
      * `head_dim`:            uint32 (`head_dim = 2 * p`, `2 <= head_dim <= 512`)
      * `sink_tokens`:         uint32 (`>= 0`)
      * `recency_tokens`:      uint32 (`>= 0`)
      * `flags`:               uint32 (`>= 0`)
      * `model_sha256_prefix`: 16 bytes (bound to target model digest prefix, or zeros)
      * `reserved`:            8 zero bytes (`b"\\x00" * 8`)
  - Contiguous little-endian payload (`L = num_layers`, `H = num_kv_heads`, `D = head_dim`,
    `p = D // 2`):
      * `mu_k_pre`:       `[L, H, D]` `<f4` (post-k_norm, pre-RoPE key mean; finite)
      * `perm_pairs`:     `[L, H, p]` `u1`  (strict bijection of `0 .. p - 1` per `(l, h)`)
      * `top_pair_count`: `[L, H]`    `u1`  (number of top whole-pairs in K1, `<= p`)
      * `ood_cap_scale`:  `[L, H]`    `<f4` (finite non-negative OOD tail scale cap)
  - Trailing 32-byte `SHA-256(header + payload)` integrity digest.

Every parser, serializer, and verifier fails closed with `ValueError` on truncation,
corrupted magic/version/reserved fields, odd or out-of-range `head_dim`, non-finite
floats (`NaN`/`Inf`), invalid pair permutations, or SHA-256 digest mismatches.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EZKV_MAGIC: bytes = b"EZKV1\x00\x00\x00"
EZKV_VERSION: int = 1
EZKV_HEADER_SIZE: int = 64
EZKV_SHA256_SIZE: int = 32
EZKV_HEADER_STRUCT: struct.Struct = struct.Struct("<8sIIIIIIII16s8s")
EZKV_RESERVED_ZEROS: bytes = b"\x00" * 8

PROFILE_EZLATTICE2_64B: int = 1
PROFILE_EZLATTICE3_96B: int = 2
SUPPORTED_PROFILES: frozenset[int] = frozenset({PROFILE_EZLATTICE2_64B, PROFILE_EZLATTICE3_96B})

DEFAULT_SINK_TOKENS: int = 4
DEFAULT_RECENCY_TOKENS: int = 64
MAX_HEAD_DIM: int = 512
_UINT32_MAX: int = 0xFFFFFFFF


def _validate_uint32(name: str, value: int, *, min_value: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"EZKV header field {name} must be an int, got {type(value).__name__}")
    if value < min_value or value > _UINT32_MAX:
        raise ValueError(
            f"EZKV header field {name}={value} out of valid range [{min_value}, {_UINT32_MAX}]"
        )


def ezkv_profile_bytes_per_head_token(profile_id: int, head_dim: int = 128) -> dict[str, Any]:
    """Exact metadata-exact byte accounting per `(K, V)` head-token for `.ezkv` v1 profiles."""
    if head_dim != 128:
        raise ValueError(
            f"Canonical .ezkv v1 profile accounting requires head_dim == 128, got {head_dim}"
        )
    if profile_id == PROFILE_EZLATTICE2_64B:
        k_bytes = 9 + 13 + 9  # 16*INT4(8+1) + 48*NV-E8(12+1) + 64*E8Q(8+1) = 31 B
        v_bytes = 32 + 1  # 128*NV-E8(32+1) = 33 B
        name = "ezlattice2_64B"
    elif profile_id == PROFILE_EZLATTICE3_96B:
        k_bytes = 17 + 29  # 16*INT8(16+1) + 112*NV-E8(28+1) = 46 B
        v_bytes = 33 + 17  # 128*NV-E8(32+1) + 128*E8Q_resid(16+1) = 50 B
        name = "ezlattice3_96B"
    else:
        raise ValueError(f"Unsupported .ezkv profile_id: {profile_id}")
    total_bytes = k_bytes + v_bytes
    fp16_bytes = 4 * head_dim
    return {
        "profile_id": profile_id,
        "profile_name": name,
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "total_bytes": total_bytes,
        "fp16_bytes": fp16_bytes,
        "compression_vs_fp16": round(fp16_bytes / total_bytes, 4),
        "effective_bpd": round((total_bytes * 8.0) / (2.0 * head_dim), 4),
    }


@dataclass(frozen=True)
class EzKvHeader:
    """Validated 64-byte `.ezkv` v1 binary header."""

    magic: bytes
    version: int
    profile_id: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    sink_tokens: int
    recency_tokens: int
    flags: int
    model_sha256_prefix: bytes
    reserved: bytes = EZKV_RESERVED_ZEROS

    @property
    def num_pairs(self) -> int:
        return self.head_dim // 2

    @property
    def entry_size(self) -> int:
        return self.head_dim * 4 + self.num_pairs + 1 + 4

    @property
    def payload_size(self) -> int:
        return self.num_layers * self.num_kv_heads * self.entry_size

    @property
    def expected_file_size(self) -> int:
        return EZKV_HEADER_SIZE + self.payload_size + EZKV_SHA256_SIZE

    def validate(self) -> None:
        if not isinstance(self.magic, (bytes, bytearray)) or bytes(self.magic) != EZKV_MAGIC:
            raise ValueError(f"Invalid .ezkv magic: {self.magic!r} (expected {EZKV_MAGIC!r})")
        _validate_uint32("version", self.version, min_value=1)
        if self.version != EZKV_VERSION:
            raise ValueError(f"Unsupported .ezkv version: {self.version} (expected {EZKV_VERSION})")
        _validate_uint32("profile_id", self.profile_id, min_value=1)
        if self.profile_id not in SUPPORTED_PROFILES:
            raise ValueError(
                f"Unsupported .ezkv profile_id: {self.profile_id} "
                f"(supported: {sorted(SUPPORTED_PROFILES)})"
            )
        _validate_uint32("num_layers", self.num_layers, min_value=1)
        _validate_uint32("num_kv_heads", self.num_kv_heads, min_value=1)
        _validate_uint32("head_dim", self.head_dim, min_value=2)
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"Misaligned .ezkv head_dim={self.head_dim}: must satisfy head_dim = 2 * p (even)"
            )
        if self.head_dim > MAX_HEAD_DIM:
            raise ValueError(
                f"Unsupported .ezkv head_dim={self.head_dim}: exceeds uint8 pair ceiling {MAX_HEAD_DIM}"
            )
        _validate_uint32("sink_tokens", self.sink_tokens, min_value=0)
        _validate_uint32("recency_tokens", self.recency_tokens, min_value=0)
        _validate_uint32("flags", self.flags, min_value=0)
        if (
            not isinstance(self.model_sha256_prefix, (bytes, bytearray))
            or len(self.model_sha256_prefix) != 16
        ):
            raise ValueError(
                "EZKV model_sha256_prefix must be exactly 16 bytes, "
                f"got {len(self.model_sha256_prefix) if isinstance(self.model_sha256_prefix, (bytes, bytearray)) else type(self.model_sha256_prefix).__name__}"
            )
        if not isinstance(self.reserved, (bytes, bytearray)) or len(self.reserved) != 8:
            raise ValueError("EZKV header reserved field must be exactly 8 bytes")
        if bytes(self.reserved) != EZKV_RESERVED_ZEROS:
            raise ValueError(f"Non-zero .ezkv reserved header bytes: {bytes(self.reserved)!r}")

    def to_bytes(self) -> bytes:
        self.validate()
        return EZKV_HEADER_STRUCT.pack(
            bytes(self.magic),
            int(self.version),
            int(self.profile_id),
            int(self.num_layers),
            int(self.num_kv_heads),
            int(self.head_dim),
            int(self.sink_tokens),
            int(self.recency_tokens),
            int(self.flags),
            bytes(self.model_sha256_prefix),
            bytes(self.reserved),
        )

    @classmethod
    def from_bytes(cls, raw: bytes | bytearray | memoryview) -> EzKvHeader:
        buf = memoryview(raw)
        if len(buf) < EZKV_HEADER_SIZE:
            raise ValueError(
                f"Truncated .ezkv header: got {len(buf)} bytes, expected at least {EZKV_HEADER_SIZE}"
            )
        (
            magic,
            version,
            profile_id,
            num_layers,
            num_kv_heads,
            head_dim,
            sink_tokens,
            recency_tokens,
            flags,
            model_sha256_prefix,
            reserved,
        ) = EZKV_HEADER_STRUCT.unpack_from(buf, 0)
        header = cls(
            magic=bytes(magic),
            version=int(version),
            profile_id=int(profile_id),
            num_layers=int(num_layers),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            sink_tokens=int(sink_tokens),
            recency_tokens=int(recency_tokens),
            flags=int(flags),
            model_sha256_prefix=bytes(model_sha256_prefix),
            reserved=bytes(reserved),
        )
        header.validate()
        return header


@dataclass
class EzKvArtifact:
    """Complete `.ezkv` v1 calibration container (header + payload tensors + SHA-256 digest)."""

    header: EzKvHeader
    mu_k_pre: np.ndarray
    perm_pairs: np.ndarray
    top_pair_count: np.ndarray
    ood_cap_scale: np.ndarray
    sha256_digest: bytes = b""

    @property
    def profile_id(self) -> int:
        return self.header.profile_id

    @property
    def num_layers(self) -> int:
        return self.header.num_layers

    @property
    def num_kv_heads(self) -> int:
        return self.header.num_kv_heads

    @property
    def head_dim(self) -> int:
        return self.header.head_dim

    @property
    def sink_tokens(self) -> int:
        return self.header.sink_tokens

    @property
    def recency_tokens(self) -> int:
        return self.header.recency_tokens

    @property
    def flags(self) -> int:
        return self.header.flags

    @property
    def model_sha256_prefix(self) -> bytes:
        return self.header.model_sha256_prefix

    def validate(self) -> None:
        if not isinstance(self.header, EzKvHeader):
            raise ValueError(f"Expected EzKvHeader, got {type(self.header).__name__}")
        self.header.validate()

        n_layers = self.header.num_layers
        n_heads = self.header.num_kv_heads
        head_dim = self.header.head_dim
        half = self.header.num_pairs

        mu_arr = np.asarray(self.mu_k_pre)
        if mu_arr.shape != (n_layers, n_heads, head_dim):
            raise ValueError(
                f"mu_k_pre shape mismatch: got {mu_arr.shape}, expected {(n_layers, n_heads, head_dim)}"
            )
        if mu_arr.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"mu_k_pre must be numeric, got dtype={mu_arr.dtype}")
        if not np.all(np.isfinite(mu_arr)):
            raise ValueError("Non-finite float (NaN/Inf) detected in mu_k_pre")
        mu_f32 = np.ascontiguousarray(mu_arr, dtype="<f4")
        if not np.all(np.isfinite(mu_f32)):
            raise ValueError("Non-finite float32 overflow detected in mu_k_pre")

        perm_arr = np.asarray(self.perm_pairs)
        if perm_arr.shape != (n_layers, n_heads, half):
            raise ValueError(
                f"perm_pairs shape mismatch: got {perm_arr.shape}, expected {(n_layers, n_heads, half)}"
            )
        if perm_arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"perm_pairs must have integer dtype, got {perm_arr.dtype}")
        max_perm = min(half - 1, 255)
        if perm_arr.size > 0 and (
            int(perm_arr.min()) < 0 or int(perm_arr.max()) >= half or int(perm_arr.max()) > max_perm
        ):
            raise ValueError(
                f"perm_pairs contains index outside [0, {max_perm}]: "
                f"min={int(perm_arr.min())}, max={int(perm_arr.max())}"
            )
        perm_u8 = np.ascontiguousarray(perm_arr, dtype=np.uint8)
        ref = np.arange(half, dtype=np.uint8)
        for li in range(n_layers):
            for hi in range(n_heads):
                if not np.array_equal(np.sort(perm_u8[li, hi]), ref):
                    raise ValueError(
                        f"perm_pairs[{li},{hi}] is not a strict bijection on 0..{half - 1}"
                    )

        top_arr = np.asarray(self.top_pair_count)
        if top_arr.shape != (n_layers, n_heads):
            raise ValueError(
                f"top_pair_count shape mismatch: got {top_arr.shape}, expected {(n_layers, n_heads)}"
            )
        if top_arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"top_pair_count must have integer dtype, got {top_arr.dtype}")
        max_top = min(half, 255)
        if top_arr.size > 0 and (int(top_arr.min()) < 0 or int(top_arr.max()) > max_top):
            raise ValueError(
                f"top_pair_count out of valid uint8 range [0, {max_top}]: "
                f"min={int(top_arr.min())}, max={int(top_arr.max())}"
            )

        cap_arr = np.asarray(self.ood_cap_scale)
        if cap_arr.shape != (n_layers, n_heads):
            raise ValueError(
                f"ood_cap_scale shape mismatch: got {cap_arr.shape}, expected {(n_layers, n_heads)}"
            )
        if cap_arr.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"ood_cap_scale must be numeric, got dtype={cap_arr.dtype}")
        if not np.all(np.isfinite(cap_arr)):
            raise ValueError("Non-finite float (NaN/Inf) detected in ood_cap_scale")
        cap_f32 = np.ascontiguousarray(cap_arr, dtype="<f4")
        if not np.all(np.isfinite(cap_f32)):
            raise ValueError("Non-finite float32 overflow detected in ood_cap_scale")
        if np.any(cap_f32 < 0.0):
            raise ValueError("Negative ood_cap_scale detected (must be >= 0)")

        if self.sha256_digest and (
            not isinstance(self.sha256_digest, (bytes, bytearray))
            or len(self.sha256_digest) != EZKV_SHA256_SIZE
        ):
            raise ValueError(f"sha256_digest must be empty or exactly {EZKV_SHA256_SIZE} bytes")

    def expand_dim_permutation(self, layer_idx: int) -> np.ndarray:
        """Expand whole-pair permutation `[Hkv, p]` into coordinate permutation `[Hkv, 2*p]`."""
        self.header.validate()
        half = self.header.num_pairs
        p = np.asarray(self.perm_pairs[layer_idx], dtype=np.int64)
        out = np.empty((self.header.num_kv_heads, self.header.head_dim), dtype=np.int64)
        out[:, 0::2] = p
        out[:, 1::2] = p + half
        return out

    def payload_bytes(self) -> bytes:
        self.validate()
        return b"".join(
            (
                np.ascontiguousarray(self.mu_k_pre, dtype="<f4").tobytes(),
                np.ascontiguousarray(self.perm_pairs, dtype=np.uint8).tobytes(),
                np.ascontiguousarray(self.top_pair_count, dtype=np.uint8).tobytes(),
                np.ascontiguousarray(self.ood_cap_scale, dtype="<f4").tobytes(),
            )
        )

    def to_bytes(self) -> bytes:
        body = self.header.to_bytes() + self.payload_bytes()
        digest = hashlib.sha256(body).digest()
        return body + digest

    def profile_budget(self) -> dict[str, Any]:
        return ezkv_profile_bytes_per_head_token(self.header.profile_id, self.header.head_dim)


def _normalize_expected_prefix(expected_model_sha256: str | bytes) -> bytes:
    if isinstance(expected_model_sha256, str):
        try:
            raw = bytes.fromhex(expected_model_sha256.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid hex string for expected_model_sha256: {expected_model_sha256!r}"
            ) from exc
    elif isinstance(expected_model_sha256, (bytes, bytearray, memoryview)):
        raw = bytes(expected_model_sha256)
    else:
        raise ValueError(
            f"expected_model_sha256 must be str or bytes, got {type(expected_model_sha256).__name__}"
        )
    if len(raw) < 16:
        raise ValueError(f"expected_model_sha256 must contain at least 16 bytes, got {len(raw)}")
    return raw[:16]


def build_identity_ezkv_artifact(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int = 128,
    profile_id: int = PROFILE_EZLATTICE2_64B,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    recency_tokens: int = DEFAULT_RECENCY_TOKENS,
    flags: int = 0,
    model_sha256_prefix: bytes = b"\x00" * 16,
    top_pairs: int | None = None,
    ood_cap_scale: float = 1e6,
) -> EzKvArtifact:
    """Create a validated identity-permutation, zero-mean `.ezkv` v1 artifact."""
    header = EzKvHeader(
        magic=EZKV_MAGIC,
        version=EZKV_VERSION,
        profile_id=profile_id,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sink_tokens=sink_tokens,
        recency_tokens=recency_tokens,
        flags=flags,
        model_sha256_prefix=bytes(model_sha256_prefix),
    )
    header.validate()
    half = header.num_pairs
    max_top = min(half, 255)
    if top_pairs is None:
        resolved_top = min(8, max_top)
    else:
        if isinstance(top_pairs, bool) or not isinstance(top_pairs, int):
            raise ValueError(f"top_pairs must be an int, got {type(top_pairs).__name__}")
        if top_pairs < 0 or top_pairs > max_top:
            raise ValueError(f"top_pairs={top_pairs} out of valid uint8 wire range [0, {max_top}]")
        resolved_top = top_pairs
    perm = np.broadcast_to(np.arange(half, dtype=np.uint8), (num_layers, num_kv_heads, half)).copy()
    artifact = EzKvArtifact(
        header=header,
        mu_k_pre=np.zeros((num_layers, num_kv_heads, head_dim), dtype=np.float32),
        perm_pairs=perm,
        top_pair_count=np.full((num_layers, num_kv_heads), resolved_top, dtype=np.uint8),
        ood_cap_scale=np.full((num_layers, num_kv_heads), ood_cap_scale, dtype=np.float32),
    )
    raw = artifact.to_bytes()
    artifact.sha256_digest = raw[-EZKV_SHA256_SIZE:]
    return artifact


def load_ezkv_header(source: str | Path | bytes | bytearray | memoryview) -> EzKvHeader:
    """Read and fail-closed validate the 64-byte `.ezkv` v1 header from a path or byte buffer."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        with p.open("rb") as fh:
            raw = fh.read(EZKV_HEADER_SIZE)
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source[:EZKV_HEADER_SIZE])
    else:
        raise ValueError(f"Unsupported source type for load_ezkv_header: {type(source).__name__}")
    return EzKvHeader.from_bytes(raw)


def load_ezkv_artifact(
    source: str | Path | bytes | bytearray | memoryview,
    *,
    expected_model_sha256: str | bytes | None = None,
) -> EzKvArtifact:
    """Load and fail-closed verify a complete `.ezkv` v1 binary artifact."""
    if isinstance(source, (str, Path)):
        blob = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        blob = bytes(source)
    else:
        raise ValueError(f"Unsupported source type for load_ezkv_artifact: {type(source).__name__}")

    min_len = EZKV_HEADER_SIZE + EZKV_SHA256_SIZE
    if len(blob) < min_len:
        raise ValueError(
            f"Truncated .ezkv artifact: got {len(blob)} bytes, minimum valid size is {min_len}"
        )

    body = blob[:-EZKV_SHA256_SIZE]
    trailing_sha = blob[-EZKV_SHA256_SIZE:]

    header = EzKvHeader.from_bytes(body)

    actual_sha = hashlib.sha256(body).digest()
    if actual_sha != trailing_sha:
        raise ValueError(
            "EZKV integrity error: SHA-256 digest mismatch "
            f"(computed={actual_sha.hex()}, trailing={trailing_sha.hex()})"
        )

    if expected_model_sha256 is not None:
        exp_prefix = _normalize_expected_prefix(expected_model_sha256)
        if header.model_sha256_prefix != exp_prefix:
            raise ValueError(
                "EZKV model binding mismatch: "
                f"sidecar={header.model_sha256_prefix.hex()} != expected={exp_prefix.hex()}"
            )

    expected_body = EZKV_HEADER_SIZE + header.payload_size
    if len(body) != expected_body:
        raise ValueError(
            f"EZKV payload size mismatch: got {len(body)} body bytes, expected {expected_body}"
        )

    n_layers = header.num_layers
    n_heads = header.num_kv_heads
    head_dim = header.head_dim
    half = header.num_pairs

    off = EZKV_HEADER_SIZE
    n_mu = n_layers * n_heads * head_dim
    mu_k_pre = (
        np.frombuffer(body, dtype="<f4", count=n_mu, offset=off)
        .reshape((n_layers, n_heads, head_dim))
        .astype(np.float32, copy=True)
    )
    off += n_mu * 4

    n_perm = n_layers * n_heads * half
    perm_pairs = (
        np.frombuffer(body, dtype=np.uint8, count=n_perm, offset=off)
        .reshape((n_layers, n_heads, half))
        .copy()
    )
    off += n_perm

    n_top = n_layers * n_heads
    top_pair_count = (
        np.frombuffer(body, dtype=np.uint8, count=n_top, offset=off)
        .reshape((n_layers, n_heads))
        .copy()
    )
    off += n_top

    ood_cap_scale = (
        np.frombuffer(body, dtype="<f4", count=n_top, offset=off)
        .reshape((n_layers, n_heads))
        .astype(np.float32, copy=True)
    )

    artifact = EzKvArtifact(
        header=header,
        mu_k_pre=mu_k_pre,
        perm_pairs=perm_pairs,
        top_pair_count=top_pair_count,
        ood_cap_scale=ood_cap_scale,
        sha256_digest=actual_sha,
    )
    artifact.validate()
    return artifact


def write_ezkv_artifact(path: str | Path, artifact: EzKvArtifact) -> dict[str, Any]:
    """Atomically validate and serialize an `EzKvArtifact` to `.ezkv` v1 binary format."""
    if not isinstance(artifact, EzKvArtifact):
        raise ValueError(f"Expected EzKvArtifact, got {type(artifact).__name__}")
    artifact.validate()
    blob = artifact.to_bytes()
    body_sha = blob[-EZKV_SHA256_SIZE:]
    artifact.sha256_digest = body_sha

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_bytes(blob)
        tmp.replace(target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    return {
        "path": str(target),
        "bytes": len(blob),
        "body_sha256": body_sha.hex(),
        "file_sha256": hashlib.sha256(blob).hexdigest(),
        "profile_id": artifact.header.profile_id,
        "num_layers": artifact.header.num_layers,
        "num_kv_heads": artifact.header.num_kv_heads,
        "head_dim": artifact.header.head_dim,
    }


def verify_ezkv_roundtrip(
    artifact: EzKvArtifact,
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed bit-exact round-trip verification of an `EzKvArtifact`."""
    if not isinstance(artifact, EzKvArtifact):
        raise ValueError(f"Expected EzKvArtifact, got {type(artifact).__name__}")
    artifact.validate()
    expected_blob = artifact.to_bytes()

    if path is not None:
        write_ezkv_artifact(path, artifact)
        header_rt = load_ezkv_header(path)
        reloaded = load_ezkv_artifact(path)
    else:
        header_rt = load_ezkv_header(expected_blob)
        reloaded = load_ezkv_artifact(expected_blob)

    if header_rt != artifact.header or reloaded.header != artifact.header:
        raise ValueError("EZKV round-trip header mismatch")
    if not np.array_equal(reloaded.mu_k_pre, np.ascontiguousarray(artifact.mu_k_pre, dtype="<f4")):
        raise ValueError("EZKV round-trip mu_k_pre mismatch")
    if not np.array_equal(reloaded.perm_pairs, np.asarray(artifact.perm_pairs)):
        raise ValueError("EZKV round-trip perm_pairs mismatch")
    if not np.array_equal(reloaded.top_pair_count, np.asarray(artifact.top_pair_count)):
        raise ValueError("EZKV round-trip top_pair_count mismatch")
    if not np.array_equal(
        reloaded.ood_cap_scale, np.ascontiguousarray(artifact.ood_cap_scale, dtype="<f4")
    ):
        raise ValueError("EZKV round-trip ood_cap_scale mismatch")

    reloaded_blob = reloaded.to_bytes()
    if reloaded_blob != expected_blob:
        raise ValueError("EZKV round-trip binary byte stream mismatch")
    if reloaded.sha256_digest != expected_blob[-EZKV_SHA256_SIZE:]:
        raise ValueError("EZKV round-trip SHA-256 digest mismatch")

    return {
        "ok": True,
        "bit_exact": True,
        "bytes": len(reloaded_blob),
        "body_sha256": reloaded.sha256_digest.hex(),
        "file_sha256": hashlib.sha256(reloaded_blob).hexdigest(),
        "profile_id": reloaded.header.profile_id,
        "num_layers": reloaded.header.num_layers,
        "num_kv_heads": reloaded.header.num_kv_heads,
        "head_dim": reloaded.header.head_dim,
    }
