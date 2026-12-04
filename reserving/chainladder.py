"""Deterministic chain ladder.

Age-to-age factors are the volume-weighted averages

    f_j = sum_i C_{i,j+1} / sum_i C_{i,j},

taken over origins observed at both development ``j`` and ``j + 1``. The
lower triangle is projected by ``C_{i,j+1} = C_{i,j} * f_j``. An optional
tail factor (a plain number supplied by the user) multiplies the projected
value at the last development period to reach ultimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .triangle import Triangle

__all__ = ["ChainLadderResult", "chain_ladder", "age_to_age_factors", "link_ratios"]


def link_ratios(triangle: Triangle) -> np.ndarray:
    """Individual development factors ``C_{i,j+1} / C_{i,j}``.

    Shape ``(n_origin, n_dev - 1)``; ``NaN`` where either cell is unobserved
    or the denominator is zero.
    """
    c = triangle.cumulative
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = c[:, 1:] / c[:, :-1]
    ratios[~np.isfinite(ratios)] = np.nan
    return ratios


def age_to_age_factors(triangle: Triangle) -> np.ndarray:
    """Volume-weighted age-to-age factors ``f_0 .. f_{n_dev-2}``.

    Raises ``ValueError`` if a development step has no usable data or a zero
    denominator, since the chain ladder is then undefined.
    """
    c = triangle.cumulative
    factors = np.empty(triangle.n_dev - 1)
    for j in range(triangle.n_dev - 1):
        rows = ~np.isnan(c[:, j + 1])
        if not rows.any():
            raise ValueError(f"no origin is observed at development index {j + 1}")
        denom = c[rows, j].sum()
        if denom == 0:
            raise ValueError(f"zero cumulative volume at development index {j}")
        factors[j] = c[rows, j + 1].sum() / denom
    return factors


@dataclass(frozen=True)
class ChainLadderResult:
    """Output of :func:`chain_ladder`.

    Attributes
    ----------
    triangle:
        The input triangle.
    factors:
        Age-to-age factors, length ``n_dev - 1``.
    tail:
        Tail factor applied beyond the last development period.
    full_cumulative:
        Completed cumulative square (observed cells unchanged, tail excluded).
    latest:
        Latest observed cumulative value per origin.
    ultimate:
        Ultimate claims per origin (including the tail factor).
    reserve:
        Outstanding claims per origin, ``ultimate - latest``.
    """

    triangle: Triangle
    factors: np.ndarray
    tail: float
    full_cumulative: np.ndarray
    latest: np.ndarray
    ultimate: np.ndarray
    reserve: np.ndarray

    @property
    def cdf(self) -> np.ndarray:
        """Cumulative development factors to ultimate, one per development period."""
        to_last = np.append(np.cumprod(self.factors[::-1])[::-1], 1.0)
        return to_last * self.tail

    @property
    def total_reserve(self) -> float:
        return float(self.reserve.sum())

    @property
    def total_ultimate(self) -> float:
        return float(self.ultimate.sum())


def chain_ladder(triangle: Triangle, tail: float = 1.0) -> ChainLadderResult:
    """Run the deterministic chain ladder on ``triangle``.

    Parameters
    ----------
    triangle:
        Cumulative claims triangle.
    tail:
        Tail factor from the last development period to ultimate. Must be a
        positive number; ``1.0`` (the default) means no tail.
    """
    tail = float(tail)
    if not np.isfinite(tail) or tail <= 0:
        raise ValueError(f"tail factor must be a positive finite number, got {tail}")
    factors = age_to_age_factors(triangle)
    full = triangle.cumulative
    for j in range(triangle.n_dev - 1):
        missing = np.isnan(full[:, j + 1])
        full[missing, j + 1] = full[missing, j] * factors[j]
    latest = triangle.latest_diagonal()
    ultimate = full[:, -1] * tail
    return ChainLadderResult(
        triangle=triangle,
        factors=factors,
        tail=tail,
        full_cumulative=full,
        latest=latest,
        ultimate=ultimate,
        reserve=ultimate - latest,
    )
