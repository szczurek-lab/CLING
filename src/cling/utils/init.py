"""Initialization strategies for latent factors and loadings."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import scipy

# Default RNG seed for the truncated-SVD solvers in ``pca_initialization``,
# used only when the caller passes ``seed=None`` (the ``ModelOptions.seed``
# default). ``None`` is coalesced to this value rather than forwarded to a
# solver, so the no-seed library path stays reproducible instead of drawing
# fresh entropy on every call.
#
# How much the seed actually matters depends on the ``solver`` (see
# ``pca_initialization``):
#
#   * ``solver="randomized"`` (default) -- :func:`_randomized_svd`, an in-house
#     NumPy implementation of the randomized SVD (Halko, Martinsson & Tropp,
#     2011). This is the same sketch-based algorithm that
#     ``sklearn.decomposition.PCA(svd_solver="auto")`` runs for matrices of
#     multi-omics shape (``max(N, D) > 500`` and ``K < 0.8 * min(N, D)``), i.e.
#     the routine MOFA's PCA initialisation uses. Its result depends on the
#     random projection, hence on the seed, so each seed yields a different
#     (but equally valid) PCA init.
#
#   * ``solver="arpack"`` -- exact truncated SVD (ARPACK, via
#     :func:`scipy.sparse.linalg.svds`). The seed only sets the Lanczos start
#     vector; the iteration then converges to the *true* top-K singular
#     subspace regardless, so this path is effectively seed-INVARIANT.
_SVDS_RANDOM_STATE = 0


def _scipy_version_at_least(major: int, minor: int) -> bool:
    """Return True iff ``scipy.__version__`` is at least ``major.minor``."""
    parts = scipy.__version__.split(".")
    try:
        sci_major = int(parts[0])
        sci_minor = int(parts[1])
    except (IndexError, ValueError):
        # Unknown / non-standard version string: behave like the modern API.
        return True
    return (sci_major, sci_minor) >= (major, minor)


# SciPy 1.14 renamed ``random_state`` to ``rng`` on every random-using API
# in ``scipy.sparse.linalg``. We pass ``rng=`` when available and fall back to
# ``random_state=`` only on the legacy API. (Used only by the ``arpack``
# solver path below.)
_SVDS_RNG_KW = "rng" if _scipy_version_at_least(1, 14) else "random_state"


def _randomized_svd(
    A: np.ndarray,
    n_components: int,
    seed: int,
    n_oversamples: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncated randomized SVD (Halko, Martinsson & Tropp, 2011).

    Returns the top-``n_components`` singular triples ``(U, S, Vt)`` of ``A`` in
    descending order. The Gaussian test matrix is drawn from a generator seeded
    by ``seed``, so the result is reproducible for a fixed seed yet genuinely
    varies across seeds. This is the same sketch-based algorithm that
    :func:`sklearn.utils.extmath.randomized_svd` runs (and that MOFA's
    ``PCA(svd_solver="auto")`` init dispatches to for data of this shape),
    reimplemented in NumPy so the library does not gain a scikit-learn
    dependency. Oversampling and the power-iteration count follow scikit-learn's
    defaults (``n_oversamples=10``; the ``"auto"`` rule for ``n_iter``) so the
    approximation quality matches.
    """
    rng = np.random.default_rng(seed)
    n, d = A.shape
    n_random = min(n_components + n_oversamples, n, d)
    # scikit-learn's "auto" power-iteration rule: more iterations when the
    # requested rank is a small fraction of the matrix (a flatter spectrum).
    n_iter = 7 if n_components < 0.1 * min(A.shape) else 4

    # Randomized range finder with QR-normalized power iterations (stable on a
    # slowly-decaying spectrum, the regime where the seed actually bites).
    Omega = rng.standard_normal(size=(d, n_random))
    Y = A @ Omega
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Y)
        Q2, _ = np.linalg.qr(A.T @ Q)
        Y = A @ Q2
    Q, _ = np.linalg.qr(Y)            # orthonormal basis for range(A): (n, n_random)

    B = Q.T @ A                       # (n_random, d)
    U_b, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ U_b

    # Truncate to the requested rank.
    U = U[:, :n_components]
    S = S[:n_components]
    Vt = Vt[:n_components, :]

    # Deterministic sign convention (svd_flip-style): make the largest-magnitude
    # entry of each left singular vector positive so a fixed seed gives a stable
    # sign. The model is sign-invariant regardless (a flip on a Z column is
    # matched on the corresponding W column at the next CAVI sweep).
    max_abs = np.argmax(np.abs(U), axis=0)
    signs = np.sign(U[max_abs, np.arange(U.shape[1])])
    signs[signs == 0] = 1.0
    U = U * signs
    Vt = Vt * signs[:, None]
    return U, S, Vt


def pca_initialization(
    views: List[np.ndarray],
    K: int,
    seed: Optional[int] = _SVDS_RANDOM_STATE,
    solver: str = "randomized",
) -> tuple[np.ndarray, List[np.ndarray]]:
    """PCA-based initial values for ``Z`` and view-specific ``W``.

    Concatenates centered views feature-wise and runs a truncated SVD to
    extract the top-``K`` components, returning CLING's native factorisation
    ``Z = U * S`` (PCA scores) and ``W = V`` (loadings), so ``Z @ W^T``
    reconstructs the centered data. ``NaN`` entries are replaced by zero for
    the decomposition only.

    ``solver`` selects the truncated-SVD engine (seed-dependence):

    * ``"randomized"`` (default) -- :func:`_randomized_svd`, seeded; the same
      approximate routine MOFA's ``PCA(svd_solver="auto")`` init uses, so each
      seed gives a different (but valid) init.
    * ``"arpack"`` -- :func:`scipy.sparse.linalg.svds` (exact); effectively
      seed-invariant.

    ``seed=None`` (the ``ModelOptions.seed`` default) is coalesced to
    ``_SVDS_RANDOM_STATE`` for both solvers. The full ``np.linalg.svd`` fallback
    (taken only when ``K`` saturates ``min(N, D_total)``) is seed-independent.

    SVD strategy
    ------------
    For ``K`` much smaller than ``min(N, D_total)`` a truncated solver is much
    faster than the full LAPACK SVD; we dispatch to a truncated solver whenever
    ``K < min(N, D_total) - 1`` and fall back to :func:`numpy.linalg.svd`
    otherwise.

    Notes
    -----
    All routines return singular values descending (the ``arpack`` path is
    re-sorted). Singular-vector signs are arbitrary and harmless (the model is
    sign-invariant). The ``rng``/``random_state`` keyword for ``svds`` switched
    names in SciPy 1.14; we dispatch on the installed version via
    :data:`_SVDS_RNG_KW`.
    """
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}.")
    if solver not in ("randomized", "arpack"):
        raise ValueError(
            f"Unknown solver {solver!r}; expected 'randomized' or 'arpack'."
        )

    N = views[0].shape[0]
    D = [v.shape[1] for v in views]

    centered_blocks = []
    for v in views:
        v_centered = v - np.nanmean(v, axis=0, keepdims=True)
        centered_blocks.append(np.nan_to_num(v_centered))

    Y_concat = np.hstack(centered_blocks)

    # Pick the best SVD routine for this shape.
    min_dim = min(Y_concat.shape)
    K_eff = min(K, min_dim)
    if K_eff < min_dim - 1:
        # Truncated SVD: large savings when K << min(N, D_total). ``seed``
        # pins the RNG; ``None`` coalesces to the fixed default so the no-seed
        # path stays reproducible. The solver determines seed-dependence.
        svd_seed = _SVDS_RANDOM_STATE if seed is None else seed
        if solver == "randomized":
            U_k, S_k, Vt_k = _randomized_svd(Y_concat, K_eff, svd_seed)
            # _randomized_svd already returns descending singular values.
        else:  # solver == "arpack"
            from scipy.sparse.linalg import svds

            U_k, S_k, Vt_k = svds(
                Y_concat, k=K_eff, **{_SVDS_RNG_KW: svd_seed}
            )
            order = np.argsort(-S_k)
            U_k = U_k[:, order]
            S_k = S_k[order]
            Vt_k = Vt_k[order, :]
    else:
        # Either K saturates min(N, D_total) or is one short. Seed-independent.
        U_full, S_full, Vt_full = np.linalg.svd(Y_concat, full_matrices=False)
        U_k = U_full[:, :K_eff]
        S_k = S_full[:K_eff]
        Vt_k = Vt_full[:K_eff, :]

    Z_init = np.zeros((N, K))
    Z_init[:, :K_eff] = U_k * S_k

    W_inits: List[np.ndarray] = []
    start = 0
    for d in D:
        Wm = np.zeros((d, K))
        Wm[:, :K_eff] = Vt_k[:, start : start + d].T
        W_inits.append(Wm)
        start += d

    return Z_init, W_inits


def random_initialization(
    rng: np.random.Generator,
    N: int,
    D: List[int],
    K: int,
    scale: float = 1.0,
) -> tuple[np.ndarray, List[np.ndarray]]:
    """Random Gaussian initial values for ``Z`` and view-specific ``W``."""
    Z_init = rng.normal(0.0, 0.1, size=(N, K))
    W_inits = [rng.normal(0.0, scale, size=(d, K)) for d in D]
    return Z_init, W_inits


__all__ = ["pca_initialization", "random_initialization"]
