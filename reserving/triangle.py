"""Loss development triangle data model.

A :class:`Triangle` holds claims indexed by origin period (rows) and
development period (columns). Observed cells form an "upper-left" shape:
every row is observed from development period 0 up to some last period,
with no gaps, and later origins never have more observed periods than
earlier ones. Unobserved cells are stored as ``NaN``.

Values are stored internally on a cumulative basis; the incremental view is
derived on demand. Both views return fresh copies, so callers can modify
them freely.
"""

from __future__ import annotations

import csv
from typing import List, Optional, Sequence

import numpy as np

__all__ = ["Triangle"]


def _validate_shape(values: np.ndarray) -> np.ndarray:
    """Check the upper-left shape and return the number of observed cells per row."""
    if values.ndim != 2:
        raise ValueError(f"triangle data must be 2-D, got {values.ndim}-D")
    n_origin, n_dev = values.shape
    if n_origin < 1 or n_dev < 1:
        raise ValueError("triangle must have at least one origin and one development period")
    observed = ~np.isnan(values)
    lengths = observed.sum(axis=1)
    for i in range(n_origin):
        k = lengths[i]
        if k == 0:
            raise ValueError(f"origin row {i} has no observed values")
        if not observed[i, :k].all():
            raise ValueError(
                f"origin row {i} has a gap: observed cells must be contiguous from development 0"
            )
        if i > 0 and k > lengths[i - 1]:
            raise ValueError(
                f"origin row {i} has more observed periods ({k}) than row {i - 1} "
                f"({lengths[i - 1]}); data must have an upper-left shape"
            )
    if np.isinf(values[observed]).any():
        raise ValueError("triangle contains infinite values")
    return lengths


class Triangle:
    """A loss development triangle (origin x development).

    Parameters
    ----------
    data:
        2-D array-like of shape ``(n_origin, n_dev)``. Unobserved cells must be
        ``NaN`` (or ``None``). Observed cells must form an upper-left shape.
    origins:
        Labels for the origin periods (e.g. accident years). Defaults to
        ``1 .. n_origin``.
    devs:
        Labels for the development periods. Defaults to ``1 .. n_dev``.
    cumulative:
        Whether ``data`` holds cumulative (default) or incremental values.
    """

    def __init__(
        self,
        data,
        origins: Optional[Sequence] = None,
        devs: Optional[Sequence] = None,
        cumulative: bool = True,
    ) -> None:
        values = np.array(data, dtype=float)
        self._lengths = _validate_shape(values)
        n_origin, n_dev = values.shape
        if not cumulative:
            values = np.where(np.isnan(values), np.nan, np.nancumsum(values, axis=1))
        self._cum = values
        self.origins: List = list(origins) if origins is not None else list(range(1, n_origin + 1))
        self.devs: List = list(devs) if devs is not None else list(range(1, n_dev + 1))
        if len(self.origins) != n_origin:
            raise ValueError(f"expected {n_origin} origin labels, got {len(self.origins)}")
        if len(self.devs) != n_dev:
            raise ValueError(f"expected {n_dev} development labels, got {len(self.devs)}")

    # ------------------------------------------------------------------ views
    @property
    def shape(self):
        """``(n_origin, n_dev)``."""
        return self._cum.shape

    @property
    def n_origin(self) -> int:
        return self._cum.shape[0]

    @property
    def n_dev(self) -> int:
        return self._cum.shape[1]

    @property
    def cumulative(self) -> np.ndarray:
        """Cumulative values, ``NaN`` where unobserved (copy)."""
        return self._cum.copy()

    @property
    def incremental(self) -> np.ndarray:
        """Incremental values, ``NaN`` where unobserved (copy)."""
        inc = self._cum.copy()
        inc[:, 1:] = self._cum[:, 1:] - self._cum[:, :-1]
        return inc

    @property
    def observed_mask(self) -> np.ndarray:
        """Boolean array, ``True`` where a cell is observed."""
        return ~np.isnan(self._cum)

    @property
    def n_observed(self) -> np.ndarray:
        """Number of observed development periods for each origin (copy)."""
        return self._lengths.copy()

    @property
    def is_full(self) -> bool:
        """True if every cell is observed (a completed square or rectangle)."""
        return bool(self.observed_mask.all())

    def latest_diagonal(self) -> np.ndarray:
        """Latest observed cumulative value for each origin."""
        rows = np.arange(self.n_origin)
        return self._cum[rows, self._lengths - 1]

    def latest_dev_index(self) -> np.ndarray:
        """Development index (0-based) of the latest observed cell per origin."""
        return self._lengths - 1

    def calendar_index(self) -> np.ndarray:
        """Calendar-period index ``i + j`` for every cell (0-based, integer array)."""
        i, j = np.indices(self.shape)
        return i + j

    def calendar_diagonal(self, k: int, cumulative: bool = False) -> np.ndarray:
        """Observed values on calendar diagonal ``k`` (cells with ``i + j == k``).

        Incremental values by default, since those are what a calendar period
        actually contributes. Returned in origin order, oldest first.
        """
        values = self._cum if cumulative else self.incremental
        cells = (self.calendar_index() == k) & self.observed_mask
        return values[cells]

    def calendar_totals(self) -> np.ndarray:
        """Sum of observed incremental values for each calendar diagonal."""
        cal = self.calendar_index()
        inc = self.incremental
        mask = self.observed_mask
        n_cal = int(cal[mask].max()) + 1
        return np.bincount(cal[mask], weights=inc[mask], minlength=n_cal)

    # ------------------------------------------------------------------ I/O
    def to_csv(self, path, cumulative: bool = True) -> None:
        """Write the triangle as a wide CSV: header ``origin,<dev labels>``.

        Unobserved cells are written as empty fields. Values are written with
        ``repr`` precision so that a load/save round trip is lossless.
        """
        values = self._cum if cumulative else self.incremental
        with open(path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["origin"] + [str(d) for d in self.devs])
            for label, row in zip(self.origins, values):
                writer.writerow([label] + ["" if np.isnan(v) else repr(float(v)) for v in row])

    @classmethod
    def from_csv(cls, path, cumulative: bool = True) -> "Triangle":
        """Read a wide CSV written by :meth:`to_csv` (or in the same layout).

        The first column holds origin labels and the header row holds
        development labels. Labels that look like integers are parsed as
        ``int``; empty cells are unobserved.
        """
        with open(path, newline="") as fh:
            rows = [r for r in csv.reader(fh) if any(field.strip() for field in r)]
        if len(rows) < 2:
            raise ValueError(f"{path}: expected a header row and at least one data row")
        header, body = rows[0], rows[1:]
        n_dev = len(header) - 1
        devs = [_parse_label(h) for h in header[1:]]
        origins, data = [], []
        for line_no, r in enumerate(body, start=2):
            if len(r) - 1 > n_dev:
                raise ValueError(f"{path}:{line_no}: more fields than header columns")
            r = r + [""] * (n_dev + 1 - len(r))
            origins.append(_parse_label(r[0]))
            data.append([float(x) if x.strip() else np.nan for x in r[1:]])
        return cls(data, origins=origins, devs=devs, cumulative=cumulative)

    # ------------------------------------------------------------- display
    def to_text(self, cumulative: bool = True, decimals: int = 0) -> str:
        """Render the triangle as a right-aligned text table."""
        values = self._cum if cumulative else self.incremental
        cells = [
            ["" if np.isnan(v) else f"{v:,.{decimals}f}" for v in row] for row in values
        ]
        header = ["origin"] + [str(d) for d in self.devs]
        body = [[str(o)] + c for o, c in zip(self.origins, cells)]
        widths = [max(len(r[c]) for r in [header] + body) for c in range(len(header))]
        lines = [
            "  ".join(s.rjust(w) for s, w in zip(r, widths)).rstrip()
            for r in [header] + body
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()

    def __repr__(self) -> str:
        return f"Triangle(n_origin={self.n_origin}, n_dev={self.n_dev})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Triangle):
            return NotImplemented
        return (
            self.shape == other.shape
            and self.origins == other.origins
            and self.devs == other.devs
            and np.array_equal(self._cum, other._cum, equal_nan=True)
        )

    __hash__ = None  # mutable-content class; equality is value-based


def _parse_label(text: str):
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        return text
