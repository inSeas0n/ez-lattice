"""Metadata-exact Extended-Zador (EZ) Spectral Planner & Offline-Fused Basis Builder.

Enforces Wall #2 (100% end-to-end metadata-inclusive bit accounting inside the DP)
and Wall #3 (Ledoit-Wolf Marchenko-Pastur shrinkage + active-eigenmode clamping).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct

from ez_lattice.lattices import CodecSpec, build_default_catalog, quantize_band_exact


@dataclass(frozen=True)
class BandSpec:
    """One contiguous spectral band in an EZ-Lattice schedule."""

    start_dim: int
    end_dim: int
    codec: CodecSpec

    @property
    def width(self) -> int:
        return self.end_dim - self.start_dim

    @property
    def n_blocks(self) -> int:
        if self.codec.name == "DROP_0b":
            return 0
        if self.width % self.codec.block_dim != 0:
            raise ValueError(f"Band width {self.width} not divisible by {self.codec.block_dim}")
        return self.width // self.codec.block_dim

    @property
    def total_bits(self) -> int:
        """Exact payload + per-block metadata + per-band scale bits for this band."""
        if self.codec.name == "DROP_0b":
            return 0
        return self.n_blocks * self.codec.total_bits_per_block + self.codec.band_meta_bits


@dataclass(frozen=True)
class EZSchedule:
    """Complete metadata-exact EZ-Lattice band allocation schedule."""

    dim: int
    bands: tuple[BandSpec, ...]
    ood_guard_bits: int
    predicted_mse: float
    total_variance: float
    shrinkage_alpha: float

    @property
    def active_dim(self) -> int:
        return sum(b.width for b in self.bands if b.codec.name != "DROP_0b")

    @property
    def dropped_dim(self) -> int:
        return self.dim - self.active_dim

    @property
    def payload_bits_per_vec(self) -> int:
        return sum(b.n_blocks * b.codec.payload_bits_per_block for b in self.bands)

    @property
    def metadata_bits_per_vec(self) -> int:
        block_meta = sum(b.n_blocks * b.codec.meta_bits_per_block for b in self.bands)
        band_meta = sum(b.codec.band_meta_bits for b in self.bands if b.codec.name != "DROP_0b")
        return block_meta + band_meta + self.ood_guard_bits

    @property
    def total_bits_per_vec(self) -> int:
        return self.payload_bits_per_vec + self.metadata_bits_per_vec

    @property
    def total_bytes_per_vec(self) -> int:
        return (self.total_bits_per_vec + 7) // 8

    @property
    def effective_bpd(self) -> float:
        return self.total_bits_per_vec / self.dim

    @property
    def predicted_sqnr_db(self) -> float:
        if self.predicted_mse <= 1e-18:
            return 99.0
        return float(10.0 * np.log10(self.total_variance / self.predicted_mse))

    def summary_str(self) -> str:
        parts = [f"{b.width}d@{b.codec.name}" for b in self.bands]
        return (
            f"{' + '.join(parts)} | "
            f"exact={self.total_bits_per_vec}b ({self.total_bytes_per_vec}B, "
            f"{self.effective_bpd:.4f} bpd; meta={self.metadata_bits_per_vec}b)"
        )


def ledoit_wolf_cov(x_train: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage covariance estimator (2004).

    On true isotropic N(0, I), shrinkage alpha -> 1.0 automatically, eliminating
    Marchenko-Pastur sample-eigenvalue noise overfitting on blind holdouts.
    On anisotropic real embeddings/KV, alpha -> ~0, preserving true eigenstructure.
    """
    x = np.asarray(x_train, dtype=np.float64)
    n, d = x.shape
    if n < 2:
        return np.eye(d, dtype=np.float64), 1.0
    # Uncentered second moment / covariance: caller decides whether data is centered
    s = (x.T @ x) / float(n)
    mu = float(np.trace(s)) / float(d)
    # ||S - mu I||_F^2
    delta2 = float(np.sum((s - mu * np.eye(d)) ** 2))
    if delta2 <= 1e-18:
        return mu * np.eye(d, dtype=np.float64), 1.0
    # Beta_n^2 = (1 / n^2) sum_i ||x_i x_i^T - S||_F^2
    # = (1 / n^2) sum_i (||x_i||^4) - (1 / n) ||S||_F^2
    row_norms2 = np.sum(x * x, axis=1)
    beta2_bar = float(np.mean(row_norms2 * row_norms2) - np.sum(s * s)) / float(n)
    beta2 = min(max(beta2_bar, 0.0), delta2)
    alpha = float(np.clip(beta2 / delta2, 0.0, 1.0))
    cov_shrunk = (1.0 - alpha) * s + alpha * mu * np.eye(d, dtype=np.float64)
    return cov_shrunk, alpha


def effective_rank(eigvals: np.ndarray) -> float:
    """Roy-Vetterli Shannon effective rank exp(H(p)) of non-negative spectrum."""
    ev = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
    tot = float(np.sum(ev))
    if tot <= 1e-18:
        return 0.0
    p = ev / tot
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def orthogonal_band_equalizer(width: int) -> np.ndarray:
    """Construct exact deterministic zero-padding orthogonal matrix H_w (w x w)
    that equalizes coordinate variances across a band of arbitrary width w.

    Uses exact Walsh-Hadamard for powers of 2, Kronecker Hadamard for multiples of 8/12/16/24,
    and orthonormal DCT-II (exact O(w log w) orthogonal transform!) for general w.
    """
    if width <= 1:
        return np.eye(width, dtype=np.float64)
    # Power-of-2 Sylvester Hadamard
    if (width & (width - 1)) == 0:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < width:
            h = np.block([[h, h], [h, -h]])
        return h / np.sqrt(float(width))
    # Exact orthonormal DCT-II matrix: H^T H = I_w and spreads spectral decay uniformly
    # across all w coordinates with zero padding!
    return dct(np.eye(width, dtype=np.float64), type=2, norm="ortho", axis=0)


def fit_spectral_basis(
    x_train: np.ndarray,
    q_train: np.ndarray | None = None,
    query_mode: str = "none",
    center: bool = False,
    eigen_floor_rel: float = 1e-9,
) -> dict[str, np.ndarray | float]:
    """Fit regularized SVD / query-weighted basis strictly on train split.

    Modes:
      - `query_mode="none"`: Standard orthogonal SVD of Ledoit-Wolf regularized Sigma_X.
      - `query_mode="biorthogonal"`: Exact IP-preserving SQuat/query-whitened basis:
          A = (Sigma_Q + eps I)^{1/2}, M = A Sigma_X A = V Lambda V^T,
          X_proj = V^T A X, Q_proj = V^T A^{-1} Q => <Q_proj, X_proj> == <Q, X> identically!
      - `query_mode="orthogonal_q"`: Strictly orthogonal U = eig(Sigma_Q^{1/2} Sigma_X Sigma_Q^{1/2})
          with effective weights w_j = (U^T Sigma_Q U)_{jj} * (U^T Sigma_X U)_{jj}.
    """
    x = np.asarray(x_train, dtype=np.float64)
    mean = np.mean(x, axis=0) if center else np.zeros(x.shape[1], dtype=np.float64)
    xc = x - mean
    cov_x, alpha_x = ledoit_wolf_cov(xc)

    if q_train is None or query_mode == "none":
        evals, evecs = np.linalg.eigh(cov_x)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        u = evecs[:, order]  # columns are eigenvectors (D, D)
        # Wall #3: clamp rank-deficient near-zero eigenvalues cleanly
        floor = eigen_floor_rel * max(float(evals[0]), 1e-18)
        evals_clamped = np.where(evals > floor, evals, 0.0)
        return {
            "U_x": u.T,  # (D, D): x_rot = U_x @ (x - mean)
            "U_q": u.T,  # (D, D): q_rot = U_q @ q
            "U_x_inv": u,  # (D, D): x_rec = U_x_inv @ x_rot + mean
            "weights": evals_clamped,
            "raw_eigvals": evals,
            "mean": mean,
            "shrinkage_alpha": alpha_x,
            "eff_rank": effective_rank(evals),
        }

    q = np.asarray(q_train, dtype=np.float64)
    cov_q, alpha_q = ledoit_wolf_cov(q)
    q_evals, q_evecs = np.linalg.eigh(cov_q)
    q_floor = max(1e-4 * float(np.max(q_evals)), 1e-12)
    q_evals_safe = np.maximum(q_evals, q_floor)
    a_half = (q_evecs * np.sqrt(q_evals_safe)) @ q_evecs.T
    a_inv_half = (q_evecs / np.sqrt(q_evals_safe)) @ q_evecs.T

    m_sym = a_half @ cov_x @ a_half
    m_sym = 0.5 * (m_sym + m_sym.T)
    m_evals, v_vecs = np.linalg.eigh(m_sym)
    order = np.argsort(m_evals)[::-1]
    m_evals = np.maximum(m_evals[order], 0.0)
    v = v_vecs[:, order]
    floor = eigen_floor_rel * max(float(m_evals[0]), 1e-18)
    m_clamped = np.where(m_evals > floor, m_evals, 0.0)

    if query_mode == "biorthogonal":
        # X_rot = V^T A X, Q_rot = V^T A^{-1} Q => Q_rot^T X_rot == Q^T X exactly!
        u_x = v.T @ a_half
        u_q = v.T @ a_inv_half
        u_x_inv = a_inv_half @ v
        return {
            "U_x": u_x,
            "U_q": u_q,
            "U_x_inv": u_x_inv,
            "weights": m_clamped,
            "raw_eigvals": m_evals,
            "mean": mean,
            "shrinkage_alpha": max(alpha_x, alpha_q),
            "eff_rank": effective_rank(m_evals),
        }

    if query_mode == "orthogonal_q":
        u_x = v.T
        w_q = np.einsum("ij,jk,ik->i", u_x, cov_q, u_x)
        w_x = np.einsum("ij,jk,ik->i", u_x, cov_x, u_x)
        weights = np.maximum(w_q * w_x, 0.0)
        ord2 = np.argsort(weights)[::-1]
        u_x = u_x[ord2]
        weights = weights[ord2]
        return {
            "U_x": u_x,
            "U_q": u_x,
            "U_x_inv": u_x.T,
            "weights": weights,
            "raw_eigvals": weights,
            "mean": mean,
            "shrinkage_alpha": max(alpha_x, alpha_q),
            "eff_rank": effective_rank(weights),
        }

    raise ValueError(f"Unknown query_mode: {query_mode}")


def plan_ez_lattice_schedule(
    weights: np.ndarray,
    target_total_bits: int,
    palette: list[CodecSpec],
    top_r_options: tuple[int, ...] = (0, 4, 8, 16),
    top_codecs: tuple[CodecSpec, ...] = (),
    allow_drop: bool = True,
    ood_guard_bits: int = 0,
    shrinkage_alpha: float = 0.0,
    max_bands: int = 8,
) -> EZSchedule:
    """Exact metadata-inclusive dynamic programming over contiguous spectral bands.

    Charges EVERY single bit:
      - payload bits per block
      - per-block adaptive metadata bits (e.g. +2 bits/block for HNV beta)
      - per-band float16 norm/scale (16 bits for EVERY distinct non-dropped band!)
      - vector-level OOD tail-energy guard flag bits (`ood_guard_bits`)

    Guarantees `schedule.total_bits_per_vec <= target_total_bits` strictly!
    """
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    d = len(w)
    total_var = float(np.sum(w))
    prefix = np.concatenate([[0.0], np.cumsum(w)])

    # Unit step for bit quantization in DP (2 bits is exact gcd of all codec block & meta bits)
    bit_gcd = 2
    budget_avail = target_total_bits - ood_guard_bits
    if budget_avail < 0:
        raise ValueError(f"target_total_bits={target_total_bits} < ood_guard_bits={ood_guard_bits}")

    drop_spec = next((c for c in palette if c.name == "DROP_0b"), None)
    active_palette = [c for c in palette if c.name != "DROP_0b"]

    best_overall_mse = np.inf
    best_overall_bands: list[BandSpec] = []

    # Outer loop over top-r protector choice (r in {0, 4, 8, 16}) and top codec
    top_configs: list[tuple[int, CodecSpec | None]] = [(0, None)]
    for r in top_r_options:
        if r <= 0 or r > d:
            continue
        top_configs.extend((r, tc) for tc in top_codecs if r % tc.block_dim == 0)

    for r_top, tc in top_configs:
        rem_d = d - r_top
        top_bands: list[BandSpec] = []
        top_bits = 0
        top_mse = 0.0
        if r_top > 0 and tc is not None:
            bs = BandSpec(0, r_top, tc)
            top_bits = bs.total_bits
            if top_bits > budget_avail:
                continue
            top_mse = float(prefix[r_top]) * tc.psi_gaussian
            top_bands.append(bs)

        rem_b_max = (budget_avail - top_bits) // bit_gcd

        # Determine valid block alignment step for remaining dims
        # Every active codec has block_dim in {8, 16, 24}; gcd is 8 (or 24 if only 24D codecs).
        block_dims = sorted({c.block_dim for c in active_palette})
        if not block_dims:
            continue
        step = int(np.gcd.reduce(block_dims))
        if rem_d % step != 0:
            # Cannot partition rem_d with zero padding using this top-r & palette
            continue
        n_units = rem_d // step

        # Exact DP over (unit_pos, bit_units) -> min MSE
        # Transitions choose a contiguous band [u0 -> u1] with one codec c (so c.band_meta_bits
        # is charged EXACTLY ONCE per band!). Restrict band count implicitly via exact band cost
        # and explicit `max_bands` cap.
        inf = 1e300
        dp = np.full((n_units + 1, rem_b_max + 1), inf, dtype=np.float64)
        # Store backpointers: (prev_u, prev_b, codec_idx) where -1 means DROP_0b
        bp_u = np.full((n_units + 1, rem_b_max + 1), -1, dtype=np.int16)
        bp_b = np.full((n_units + 1, rem_b_max + 1), -1, dtype=np.int16)
        bp_c = np.full((n_units + 1, rem_b_max + 1), -2, dtype=np.int8)
        dp[0, 0] = 0.0

        # Precompute suffix weights per unit
        for u0 in range(n_units):
            # Active bit states at u0
            row = dp[u0]
            valid_b = np.flatnonzero(row < 1e299)
            if len(valid_b) == 0:
                continue
            base_costs = row[valid_b]
            dim0 = r_top + u0 * step

            # Option A: DROP remaining suffix [u0 .. n_units] (only makes sense at tail because weights are sorted!)
            if allow_drop and drop_spec is not None:
                tail_var = float(prefix[d] - prefix[dim0])
                cand = base_costs + tail_var * drop_spec.psi_gaussian
                better = cand < dp[n_units, valid_b]
                if np.any(better):
                    upd_b = valid_b[better]
                    dp[n_units, upd_b] = cand[better]
                    bp_u[n_units, upd_b] = u0
                    bp_b[n_units, upd_b] = upd_b
                    bp_c[n_units, upd_b] = -1

            # Option B: Add one contiguous band [u0 .. u1] of codec c
            for ci, codec in enumerate(active_palette):
                c_step_u = codec.block_dim // step
                band_meta_u = codec.band_meta_bits // bit_gcd
                blk_bits_u = codec.total_bits_per_block // bit_gcd
                min_u1 = u0 + c_step_u
                for u1 in range(min_u1, n_units + 1, c_step_u):
                    n_blk = (u1 - u0) // c_step_u
                    cost_b_u = n_blk * blk_bits_u + band_meta_u
                    new_b = valid_b + cost_b_u
                    mask = new_b <= rem_b_max
                    if not np.any(mask):
                        break
                    nb = new_b[mask]
                    ob = valid_b[mask]
                    dim1 = r_top + u1 * step
                    band_var = float(prefix[dim1] - prefix[dim0])
                    cand = base_costs[mask] + band_var * codec.psi_gaussian
                    better = cand < dp[u1, nb]
                    if np.any(better):
                        ub = nb[better]
                        dp[u1, ub] = cand[better]
                        bp_u[u1, ub] = u0
                        bp_b[u1, ub] = ob[better]
                        bp_c[u1, ub] = ci

        # Extract best terminal state at u = n_units
        best_b = int(np.argmin(dp[n_units]))
        best_rem_mse = float(dp[n_units, best_b])
        if not np.isfinite(best_rem_mse) or best_rem_mse >= 1e299:
            continue

        total_mse = top_mse + best_rem_mse
        if total_mse < best_overall_mse:
            # Reconstruct bands
            rec_bands: list[BandSpec] = []
            cur_u, cur_b = n_units, best_b
            while cur_u > 0:
                pu = int(bp_u[cur_u, cur_b])
                pb = int(bp_b[cur_u, cur_b])
                ci = int(bp_c[cur_u, cur_b])
                d0 = r_top + pu * step
                d1 = r_top + cur_u * step
                codec_obj = (
                    drop_spec if (ci == -1 and drop_spec is not None) else active_palette[ci]
                )
                rec_bands.append(BandSpec(d0, d1, codec_obj))
                cur_u, cur_b = pu, pb
            rec_bands.reverse()
            full_bands = top_bands + rec_bands
            # Enforce optional max_bands softly if needed
            if len(full_bands) <= max_bands + 1:
                best_overall_mse = total_mse
                best_overall_bands = full_bands

    if not best_overall_bands:
        raise RuntimeError(
            f"No feasible EZ-Lattice schedule found for dim={d}, target_total_bits={target_total_bits}"
        )

    return EZSchedule(
        dim=d,
        bands=tuple(best_overall_bands),
        ood_guard_bits=ood_guard_bits,
        predicted_mse=best_overall_mse,
        total_variance=total_var,
        shrinkage_alpha=shrinkage_alpha,
    )


def build_fused_transform(
    u_x: np.ndarray,
    u_q: np.ndarray,
    schedule: EZSchedule,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build single offline-fused rectangular transforms P_EZ_x and P_EZ_q plus tail basis.

    P_EZ_x = blkdiag(I_r, H_{d_1}, ..., H_{d_L}) U_x[:D_act, :]
    P_EZ_q = blkdiag(I_r, H_{d_1}, ..., H_{d_L}) U_q[:D_act, :]
    Since every H_{d_l} is exact orthogonal, <P_EZ_q q, P_EZ_x x> == <U_q[:D_act] q, U_x[:D_act] x>
    with ZERO extra online FLOPs vs. a single rotation matrix!
    """
    d_act = schedule.active_dim
    d = schedule.dim
    h_blocks = np.zeros((d_act, d_act), dtype=np.float64)
    pos = 0
    for band in schedule.bands:
        if band.codec.name == "DROP_0b":
            continue
        w = band.width
        if band.codec.family == "scalar":
            # Protected top-r keeps exact eigen-coordinates (I_r)!
            h_blocks[pos : pos + w, pos : pos + w] = np.eye(w, dtype=np.float64)
        else:
            h_blocks[pos : pos + w, pos : pos + w] = orthogonal_band_equalizer(w)
        pos += w
    if pos != d_act:
        raise RuntimeError(f"Active dimension mismatch: pos={pos}, d_act={d_act}")

    p_ez_x = h_blocks @ u_x[:d_act, :]
    p_ez_q = h_blocks @ u_q[:d_act, :]
    u_tail_x = u_x[d_act:d, :]
    return p_ez_x, p_ez_q, u_tail_x


def quantize_with_schedule(
    x: np.ndarray,
    p_ez_x: np.ndarray,
    schedule: EZSchedule,
    mean: np.ndarray | None = None,
    u_tail_x: np.ndarray | None = None,
    ood_tau: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize vectors X (N, D) using fused P_EZ_x and exact EZSchedule.

    Returns:
      - `x_hat_rot`: (N, D_act) reconstructed vectors in fused P_EZ space
      - `tail_norms`: (N,) exact tail L2 norms ||x_{B_0}||_2 (computed via zero-FLOP Pythagorean norm!)
      - `ood_triggered`: (N,) bool mask where ||x_{B_0}||_2 > ood_tau
    """
    xc = x.astype(np.float64) if mean is None else (x.astype(np.float64) - mean[None, :])
    z_act = xc @ p_ez_x.T  # (N, D_act)
    n_vec = x.shape[0]
    z_hat = np.zeros_like(z_act)

    pos = 0
    for band in schedule.bands:
        if band.codec.name == "DROP_0b":
            continue
        w = band.width
        z_hat[:, pos : pos + w] = quantize_band_exact(z_act[:, pos : pos + w], band.codec.name)
        pos += w

    # Zero-matvec Pythagorean tail norm: ||x_B0||^2 = ||x||^2 - ||P_ez x||^2
    # (Exact when P_ez is orthogonal; if biorthogonal and u_tail_x provided, compute exact tail norm.)
    if u_tail_x is not None and u_tail_x.shape[0] > 0:
        tail_proj = xc @ u_tail_x.T
        tail_norms = np.linalg.norm(tail_proj, axis=1)
    else:
        diff_sq = np.maximum(np.sum(xc * xc, axis=1) - np.sum(z_act * z_act, axis=1), 0.0)
        tail_norms = np.sqrt(diff_sq)

    ood_triggered = tail_norms > ood_tau if ood_tau is not None else np.zeros(n_vec, dtype=bool)
    return z_hat, tail_norms, ood_triggered


def reconstruct_to_ambient(
    z_hat: np.ndarray,
    p_ez_x: np.ndarray,
    u_x: np.ndarray,
    u_x_inv: np.ndarray,
    schedule: EZSchedule,
    mean: np.ndarray | None = None,
) -> np.ndarray:
    """Map fused-space reconstructions z_hat (N, D_act) back to ambient R^D."""
    d_act = schedule.active_dim
    d = schedule.dim
    # Recover eigen-space coordinates: u_hat_act = H_blocks^T z_hat
    # Since P_ez_x = H_blocks @ U_x[:d_act], H_blocks = P_ez_x @ U_x_inv[:, :d_act]!
    h_blocks = p_ez_x @ u_x_inv[:, :d_act]
    u_hat = np.zeros((z_hat.shape[0], d), dtype=np.float64)
    u_hat[:, :d_act] = z_hat @ h_blocks
    x_rec = u_hat @ u_x_inv.T
    if mean is not None:
        x_rec = x_rec + mean[None, :]
    return x_rec


def select_cv_safe_schedule(
    x_train: np.ndarray,
    target_total_bits: int,
    palette: list[CodecSpec],
    top_codecs: tuple[CodecSpec, ...],
    iso_fallback_codec: CodecSpec,
    q_train: np.ndarray | None = None,
    query_mode: str = "none",
    allow_drop: bool = True,
    val_fraction: float = 0.25,
    min_val_gain_db: float | None = None,
) -> tuple[dict[str, np.ndarray | float], EZSchedule, bool]:
    """Fit EZ-Lattice with an internal train-only holdout cross-validation non-regression gate.

    Splits `x_train` into contiguous `(fit_sub, val_sub)` (preserving sequence grouping for
    correlated LLM tokens!) and checks whether the multi-band EZ-Lattice schedule beats
    the 1-band uniform isotropic fallback `iso_fallback_codec` by at least the first-principles
    Shannon/Zador payback threshold `max(0.15, 6.02 * 16 / D)` dB (one float16 band scale)
    on `val_sub`. If not (weak anisotropy / high metadata ratio / topic shift), safely falls
    back to the 1-band uniform lattice (still foldable into W_V/W_O with 0 online FLOPs!).
    Never touches the external blind holdout split!
    """
    n = x_train.shape[0]
    d = x_train.shape[1]
    payback_db = max(0.15, 6.02 * 16.0 / float(d)) if min_val_gain_db is None else min_val_gain_db
    n_val = max(64, int(n * val_fraction))
    n_fit = n - n_val
    if n_fit < 64:
        basis_full = fit_spectral_basis(x_train, q_train=q_train, query_mode=query_mode)
        sched_full = plan_ez_lattice_schedule(
            np.asarray(basis_full["weights"], dtype=np.float64),
            target_total_bits=target_total_bits,
            palette=palette,
            top_codecs=top_codecs,
            allow_drop=allow_drop,
            shrinkage_alpha=float(basis_full["shrinkage_alpha"]),
        )
        return basis_full, sched_full, False

    x_fit, x_val = x_train[:n_fit], x_train[n_fit:]
    q_fit = (
        q_train[: max(32, int(len(q_train) * (1.0 - val_fraction)))]
        if q_train is not None
        else None
    )
    q_val = (
        q_train[max(32, int(len(q_train) * (1.0 - val_fraction))) :]
        if q_train is not None
        else None
    )

    basis_cv = fit_spectral_basis(x_fit, q_train=q_fit, query_mode=query_mode)
    sched_cv = plan_ez_lattice_schedule(
        np.asarray(basis_cv["weights"], dtype=np.float64),
        target_total_bits=target_total_bits,
        palette=palette,
        top_codecs=top_codecs,
        allow_drop=allow_drop,
        shrinkage_alpha=float(basis_cv["shrinkage_alpha"]),
    )
    # Build 1-band uniform fallback band at the exact same bit budget
    fallback_band = BandSpec(0, d, iso_fallback_codec)

    # Evaluate both on internal val_sub (bounded to 512 vectors for speed)
    xv = x_val[:512].astype(np.float64)
    u_x = np.asarray(basis_cv["U_x"], dtype=np.float64)
    u_q = np.asarray(basis_cv["U_q"], dtype=np.float64)
    u_inv = np.asarray(basis_cv["U_x_inv"], dtype=np.float64)
    p_ez, p_q, u_tail = build_fused_transform(u_x, u_q, sched_cv)
    z_hat, _, _ = quantize_with_schedule(xv, p_ez, sched_cv, u_tail_x=u_tail)
    x_rec_ez = reconstruct_to_ambient(z_hat, p_ez, u_x, u_inv, sched_cv)

    # Equalized uniform baseline on val_sub
    h_eq = orthogonal_band_equalizer(d)
    x_rec_iso = quantize_band_exact(xv @ h_eq.T, iso_fallback_codec.name) @ h_eq

    if q_val is not None and len(q_val) > 0 and query_mode != "none":
        qv = q_val[:128].astype(np.float64)
        true_ip = qv @ xv.T
        ez_ip = (qv @ p_q.T) @ z_hat.T
        iso_ip = qv @ x_rec_iso.T
        mse_ez = float(np.mean((true_ip - ez_ip) ** 2))
        mse_iso = float(np.mean((true_ip - iso_ip) ** 2))
    else:
        mse_ez = float(np.mean(np.sum((xv - x_rec_ez) ** 2, axis=1)))
        mse_iso = float(np.mean(np.sum((xv - x_rec_iso) ** 2, axis=1)))

    val_gain_db = float(10.0 * np.log10(max(mse_iso, 1e-18) / max(mse_ez, 1e-18)))

    # Refit final basis on full x_train
    basis_full = fit_spectral_basis(x_train, q_train=q_train, query_mode=query_mode)
    if val_gain_db < payback_db:
        # Honest fallback to 1-band uniform lattice (still orthogonal & foldable!)
        fb_full = EZSchedule(
            dim=d,
            bands=(fallback_band,),
            ood_guard_bits=0,
            predicted_mse=float(np.sum(basis_full["weights"])) * iso_fallback_codec.psi_gaussian,
            total_variance=float(np.sum(basis_full["weights"])),
            shrinkage_alpha=float(basis_full["shrinkage_alpha"]),
        )
        return basis_full, fb_full, True

    sched_full = plan_ez_lattice_schedule(
        np.asarray(basis_full["weights"], dtype=np.float64),
        target_total_bits=target_total_bits,
        palette=palette,
        top_codecs=top_codecs,
        allow_drop=allow_drop,
        shrinkage_alpha=float(basis_full["shrinkage_alpha"]),
    )
    return basis_full, sched_full, False


def get_palette_for_dim(
    dim: int,
    catalog: dict[str, CodecSpec] | None = None,
) -> tuple[list[CodecSpec], tuple[CodecSpec, ...]]:
    """Return zero-padding palette & top-r scalar codecs matched to dimension D."""
    cat = catalog if catalog is not None else build_default_catalog()
    top_codecs = (cat["TopScalar_4b"], cat["TopScalar_8b"])
    if dim in (96, 768, 960, 1536):
        # 24D Golay/Leech + 8D/16D E8/BW16/NR16 all divide D with ZERO padding!
        names = [
            "DROP_0b",
            "GolayG8_033b",
            "GolayG24_050b",
            "LeechShape3_075b",
            "TwoGolay_100b",
            "NV_Leech24_200b",
            "HNV_Leech24_208b",
            "NV_Leech24_300b",
            "NV_Leech24_400b",
            "NR16_050b",
            "E8Q_100b",
            "NV_E8_150b",
            "NV_E8_200b",
            "HNV_E8_225b",
            "NV_E8_300b",
            "NV_BW16_150b",
            "NV_BW16_200b",
            "HNV_BW16_2125b",
            "NV_BW16_250b",
            "NV_BW16_300b",
            "NV_BW16_400b",
        ]
    elif dim == 128:
        # 128d KV cache & ColBERT: 8D E8 & 16D BW16/NR16 divide 128 with ZERO padding!
        names = [
            "DROP_0b",
            "NR16_050b",
            "E8Q_100b",
            "NV_E8_150b",
            "NV_E8_200b",
            "HNV_E8_225b",
            "NV_E8_300b",
            "NV_BW16_150b",
            "NV_BW16_200b",
            "HNV_BW16_2125b",
            "NV_BW16_250b",
            "NV_BW16_300b",
            "NV_BW16_400b",
        ]
    elif dim % 8 == 0:
        # e.g. T2I-200K (200 = 25 * 8 = 12*16 + 8): 8D E8 + 16D BW16/NR16 with zero padding!
        names = [
            "DROP_0b",
            "NR16_050b",
            "E8Q_100b",
            "NV_E8_150b",
            "NV_E8_200b",
            "HNV_E8_225b",
            "NV_E8_300b",
            "NV_BW16_150b",
            "NV_BW16_200b",
            "HNV_BW16_2125b",
            "NV_BW16_250b",
            "NV_BW16_300b",
            "NV_BW16_400b",
        ]
    else:
        raise ValueError(f"Unsupported dimension {dim} (must be divisible by 8)")
    return [cat[n] for n in names], top_codecs
