"""Command-line interface: ``python -m reserving``."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .datasets import (
    TAYLOR_ASHE_MACK_TOTAL_RESERVE,
    TAYLOR_ASHE_MACK_TOTAL_SE,
    taylor_ashe,
)
from .mack import MackResult, mack
from .triangle import Triangle


def format_mack_table(result: MackResult) -> str:
    """Render a Mack result as a per-origin text table with a total row."""
    cl = result.chain_ladder
    tri = cl.triangle
    header = ["origin", "latest", "dev to ult", "ultimate", "reserve", "mack s.e.", "cv"]
    rows = []
    cdf_at_latest = cl.cdf[tri.latest_dev_index()]
    for k, origin in enumerate(tri.origins):
        cv = result.cv[k]
        rows.append([
            str(origin),
            f"{cl.latest[k]:,.0f}",
            f"{cdf_at_latest[k]:.4f}",
            f"{cl.ultimate[k]:,.0f}",
            f"{cl.reserve[k]:,.0f}",
            f"{result.se[k]:,.0f}",
            "" if cv != cv else f"{cv:.1%}",  # cv != cv is NaN check
        ])
    rows.append([
        "total",
        f"{cl.latest.sum():,.0f}",
        "",
        f"{cl.total_ultimate:,.0f}",
        f"{cl.total_reserve:,.0f}",
        f"{result.total_se:,.0f}",
        f"{result.total_cv:.1%}",
    ])
    widths = [max(len(r[c]) for r in [header] + rows) for c in range(len(header))]
    lines = ["  ".join(s.rjust(w) for s, w in zip(r, widths)) for r in [header] + rows]
    lines.insert(1, "-" * len(lines[0]))
    lines.insert(len(lines) - 1, "-" * len(lines[0]))
    return "\n".join(lines)


def format_factors(result: MackResult) -> str:
    """Render age-to-age factors and sigma^2 as a small text table."""
    cl = result.chain_ladder
    devs = cl.triangle.devs
    lines = [f"{'step':>8}  {'factor':>8}  {'sigma^2':>12}"]
    for k, (f, s2) in enumerate(zip(cl.factors, result.sigma2)):
        lines.append(f"{f'{devs[k]}-{devs[k + 1]}':>8}  {f:8.4f}  {s2:12.2f}")
    return "\n".join(lines)


def reference_check() -> int:
    """Print the Taylor-Ashe Mack analysis and compare with Mack (1993).

    Returns 0 if both published totals are reproduced to within rounding
    (half a unit), 1 otherwise.
    """
    tri = taylor_ashe()
    result = mack(tri)
    print("Taylor-Ashe (1983) cumulative paid triangle")
    print(tri.to_text())
    print()
    print("Volume-weighted age-to-age factors and Mack sigma^2")
    print(format_factors(result))
    print()
    print("Chain ladder with Mack (1993) standard errors")
    print(format_mack_table(result))
    print()
    checks = [
        ("total reserve", result.total_reserve, TAYLOR_ASHE_MACK_TOTAL_RESERVE),
        ("total Mack s.e.", result.total_se, TAYLOR_ASHE_MACK_TOTAL_SE),
    ]
    ok = True
    for name, got, published in checks:
        passed = abs(got - published) <= 0.5
        ok &= passed
        print(f"{name:>16}: computed {got:,.2f}  published {published:,}  "
              f"[{'OK' if passed else 'MISMATCH'}]")
    return 0 if ok else 1


def analyse_csv(path: str, incremental: bool) -> int:
    """Run chain ladder and Mack on a triangle read from a CSV file."""
    tri = Triangle.from_csv(path, cumulative=not incremental)
    result = mack(tri)
    print(format_factors(result))
    print()
    print(format_mack_table(result))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m reserving",
        description="Offline stochastic claims-reserving engine.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--reference-check",
        action="store_true",
        help="reproduce Mack (1993) on the bundled Taylor-Ashe triangle",
    )
    group.add_argument("--csv", metavar="PATH", help="analyse a wide-format triangle CSV")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="with --csv: the file holds incremental rather than cumulative values",
    )
    args = parser.parse_args(argv)
    if args.reference_check:
        return reference_check()
    try:
        return analyse_csv(args.csv, args.incremental)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
