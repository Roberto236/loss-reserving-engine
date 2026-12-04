"""Seeded synthetic triangles from a known data-generating process.

Incremental claims are drawn independently for every cell of a full
``n x n`` square with mean

    mu_{i,j} = ultimate_i * pattern_j,

where ``pattern`` is an incremental development pattern summing to one.
Two noise models are available:

``"odp"``
    Over-dispersed Poisson: ``X = phi * Poisson(mu / phi)``, so that
    ``E[X] = mu`` and ``Var[X] = phi * mu``.
``"lognormal"``
    ``X = mu * exp(sigma * Z - sigma^2 / 2)`` with ``Z ~ N(0, 1)``, so that
    ``E[X] = mu`` and the coefficient of variation is ``sqrt(exp(sigma^2) - 1)``.

The upper-left part becomes the observed :class:`Triangle`; the lower-right
part is kept as the true future, so that reserve estimates and predictive
intervals can be scored against what actually happened.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .triangle import Triangle

__all__ = ["SyntheticTriangle", "generate_triangle", "default_pattern"]


def default_pattern(n_dev: int, scale: float = 2.0) -> np.ndarray:
    """A smooth incremental pattern of length ``n_dev`` that sums to one.

    Proportional to ``j * exp(-j / scale)`` for ``j = 1 .. n_dev`` (a
    gamma-shaped curve peaking at development ``scale``), so most claims
    emerge early and the last period is small but non-zero.
    """
    if n_dev < 1:
        raise ValueError("n_dev must be at least 1")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    j = np.arange(1, n_dev + 1, dtype=float)
    w = j * np.exp(-j / scale)
    return w / w.sum()


@dataclass(frozen=True)
class SyntheticTriangle:
    """A simulated triangle together with its true future.

    Attributes
    ----------
    observed:
        The observed upper-left triangle (cumulative basis available via
        ``observed.cumulative``).
    full_incremental:
        The complete simulated ``n x n`` square of incremental claims.
    future_mask:
        Boolean array, ``True`` for cells that are in the (unobserved) future.
    pattern, ultimate_mean:
        The true incremental pattern and expected ultimates used.
    """

    observed: Triangle
    full_incremental: np.ndarray
    future_mask: np.ndarray
    pattern: np.ndarray
    ultimate_mean: np.ndarray

    @property
    def future_incremental(self) -> np.ndarray:
        """Incremental claims in the future cells, ``NaN`` elsewhere."""
        return np.where(self.future_mask, self.full_incremental, np.nan)

    @property
    def true_reserve(self) -> np.ndarray:
        """Realised outstanding claims per origin (sum of future cells)."""
        return np.where(self.future_mask, self.full_incremental, 0.0).sum(axis=1)

    @property
    def true_total_reserve(self) -> float:
        return float(self.true_reserve.sum())

    @property
    def expected_reserve(self) -> np.ndarray:
        """Expected outstanding claims per origin under the true process."""
        mu = np.outer(self.ultimate_mean, self.pattern)
        return np.where(self.future_mask, mu, 0.0).sum(axis=1)


def generate_triangle(
    n: int = 10,
    pattern: Optional[Sequence[float]] = None,
    ultimate: float | Sequence[float] = 1_000_000.0,
    process: str = "odp",
    phi: float = 1_000.0,
    sigma: float = 0.2,
    seed: Optional[int] = None,
) -> SyntheticTriangle:
    """Simulate an ``n x n`` claims square and split it into past and future.

    Parameters
    ----------
    n:
        Number of origin and development periods.
    pattern:
        Incremental development pattern of length ``n``; normalised to sum to
        one. Defaults to :func:`default_pattern`.
    ultimate:
        Expected ultimate claims, a scalar or one value per origin.
    process:
        ``"odp"`` (over-dispersed Poisson) or ``"lognormal"``.
    phi:
        ODP dispersion parameter (``Var = phi * mean``); used for ``"odp"``.
    sigma:
        Log-scale standard deviation; used for ``"lognormal"``.
    seed:
        Seed for ``numpy.random.default_rng``; equal seeds give equal output.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    p = default_pattern(n) if pattern is None else np.asarray(pattern, dtype=float)
    if p.shape != (n,):
        raise ValueError(f"pattern must have length {n}, got shape {p.shape}")
    if not np.all(np.isfinite(p)) or (p < 0).any() or not np.isfinite(p.sum()) or p.sum() <= 0:
        raise ValueError("pattern must be finite and non-negative with a positive finite sum")
    p = p / p.sum()
    ult = np.broadcast_to(np.asarray(ultimate, dtype=float), (n,)).copy()
    if not np.all(np.isfinite(ult)) or (ult <= 0).any():
        raise ValueError("expected ultimates must be positive and finite")

    rng = np.random.default_rng(seed)
    mu = np.outer(ult, p)
    if process == "odp":
        if not np.isfinite(phi) or phi <= 0:
            raise ValueError("phi must be positive and finite")
        full = phi * rng.poisson(mu / phi).astype(float)
    elif process == "lognormal":
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be non-negative and finite")
        z = rng.standard_normal(mu.shape)
        full = mu * np.exp(sigma * z - 0.5 * sigma**2)
    else:
        raise ValueError(f"unknown process {process!r}; use 'odp' or 'lognormal'")

    i, j = np.indices((n, n))
    future = i + j >= n
    observed = Triangle(np.where(future, np.nan, full), cumulative=False)
    return SyntheticTriangle(
        observed=observed,
        full_incremental=full,
        future_mask=future,
        pattern=p,
        ultimate_mean=ult,
    )
