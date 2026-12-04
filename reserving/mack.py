"""Mack (1993) distribution-free standard errors for the chain ladder.

Reference: T. Mack, "Distribution-free calculation of the standard error of
chain ladder reserve estimates", ASTIN Bulletin 23(2), 1993, 213-225.

Notation (0-based development index ``k``, ``a_i`` = latest observed
development index of origin ``i``, ``C_hat`` = chain ladder projection,
``S_k`` = sum of ``C_{j,k}`` over origins observed at ``k + 1``)::

    sigma_k^2 = 1/(n_k - 1) * sum_j C_{j,k} (C_{j,k+1}/C_{j,k} - f_k)^2

    mse(R_i) = C_hat_{i,U}^2 * sum_{k=a_i}^{U-1} sigma_k^2/f_k^2
                                 * (1/C_hat_{i,k} + 1/S_k)

    mse(R)   = sum_i [ mse(R_i)
                       + C_hat_{i,U} * (sum_{j>i} C_hat_{j,U})
                         * sum_{k=a_i}^{U-1} 2 sigma_k^2/f_k^2 / S_k ]

where ``U`` is the last development index. When only one link ratio is
available for a step (``n_k = 1``), ``sigma_k^2`` is extrapolated with
Mack's rule ``min(s_{k-1}^4 / s_{k-2}^2, min(s_{k-2}^2, s_{k-1}^2))``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chainladder import ChainLadderResult, chain_ladder
from .triangle import Triangle

__all__ = ["MackResult", "mack_sigma2", "mack"]


def mack_sigma2(triangle: Triangle, factors: np.ndarray) -> np.ndarray:
    """Mack's variance parameters ``sigma_k^2``, length ``n_dev - 1``.

    Steps with a single link ratio use Mack's extrapolation from the two
    preceding steps. Raises ``ValueError`` if that is impossible (fewer than
    two preceding steps) or if a cumulative value used as a weight is not
    strictly positive.
    """
    c = triangle.cumulative
    n_steps = triangle.n_dev - 1
    if np.any(c[triangle.observed_mask] <= 0):
        raise ValueError("Mack standard errors require strictly positive observed cumulative claims")
    factors = np.asarray(factors, dtype=float)
    if factors.shape != (n_steps,) or not np.all(np.isfinite(factors)) or np.any(factors <= 0):
        raise ValueError("Mack development factors must be positive and finite, one per step")
    sigma2 = np.full(n_steps, np.nan)
    for k in range(n_steps):
        rows = ~np.isnan(c[:, k + 1])
        n_k = int(rows.sum())
        if n_k >= 2:
            base = c[rows, k]
            if (base <= 0).any():
                raise ValueError(f"non-positive cumulative value at development index {k}")
            resid = c[rows, k + 1] - factors[k] * base
            sigma2[k] = np.sum(resid**2 / base) / (n_k - 1)
    for k in range(n_steps):
        if np.isnan(sigma2[k]):
            if k < 2:
                raise ValueError(
                    f"cannot extrapolate sigma^2 for step {k}: need two preceding steps"
                )
            s1, s2 = sigma2[k - 1], sigma2[k - 2]
            sigma2[k] = min(s1**2 / s2, s2, s1) if s2 > 0 else 0.0
    return sigma2


@dataclass(frozen=True)
class MackResult:
    """Output of :func:`mack`.

    Attributes
    ----------
    chain_ladder:
        The underlying deterministic chain ladder result.
    sigma2:
        Mack's ``sigma_k^2`` per development step.
    process_se, parameter_se, se:
        Per-origin process, parameter (estimation) and total standard errors
        of the reserve; ``se**2 == process_se**2 + parameter_se**2``.
    total_process_se, total_parameter_se, total_se:
        The same for the total reserve, including the covariance between
        origins that arises from the shared factor estimates.
    """

    chain_ladder: ChainLadderResult
    sigma2: np.ndarray
    process_se: np.ndarray
    parameter_se: np.ndarray
    se: np.ndarray
    total_process_se: float
    total_parameter_se: float
    total_se: float

    @property
    def reserve(self) -> np.ndarray:
        return self.chain_ladder.reserve

    @property
    def total_reserve(self) -> float:
        return self.chain_ladder.total_reserve

    @property
    def cv(self) -> np.ndarray:
        """Coefficient of variation per origin (``NaN`` where the reserve is zero)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.reserve != 0, self.se / self.reserve, np.nan)

    @property
    def total_cv(self) -> float:
        return self.total_se / self.total_reserve if self.total_reserve != 0 else float("nan")


def mack(triangle: Triangle) -> MackResult:
    """Chain ladder with Mack (1993) standard errors.

    A tail factor is not supported here: Mack's formula covers only the
    estimated development steps, and tail uncertainty needs a model of its
    own (see the roadmap). Observed cumulative claims must be strictly
    positive; negative incremental claims are allowed if this still holds.
    """
    cl = chain_ladder(triangle)
    f = cl.factors
    sigma2 = mack_sigma2(triangle, f)
    c = triangle.cumulative
    full = cl.full_cumulative
    n_origin, n_dev = triangle.shape

    # S_k: column sums over origins observed at k + 1 (the factor denominators).
    s = np.array([c[~np.isnan(c[:, k + 1]), k].sum() for k in range(n_dev - 1)])
    ratio = sigma2 / f**2

    ult = full[:, -1]
    start = triangle.latest_dev_index()
    proc_var = np.zeros(n_origin)
    param_var = np.zeros(n_origin)
    covar = 0.0
    for i in range(n_origin):
        ks = np.arange(start[i], n_dev - 1)
        if ks.size == 0:
            continue
        proc_var[i] = ult[i] ** 2 * np.sum(ratio[ks] / full[i, ks])
        param_var[i] = ult[i] ** 2 * np.sum(ratio[ks] / s[ks])
        # Origins younger than i share every factor that i still needs.
        covar += ult[i] * ult[i + 1 :].sum() * np.sum(2.0 * ratio[ks] / s[ks])

    total_proc = proc_var.sum()
    total_param = param_var.sum() + covar
    return MackResult(
        chain_ladder=cl,
        sigma2=sigma2,
        process_se=np.sqrt(proc_var),
        parameter_se=np.sqrt(param_var),
        se=np.sqrt(proc_var + param_var),
        total_process_se=float(np.sqrt(total_proc)),
        total_parameter_se=float(np.sqrt(total_param)),
        total_se=float(np.sqrt(total_proc + total_param)),
    )
