"""Bundled example triangles."""

from __future__ import annotations

import numpy as np

from .triangle import Triangle

__all__ = ["taylor_ashe", "TAYLOR_ASHE_MACK_TOTAL_RESERVE", "TAYLOR_ASHE_MACK_TOTAL_SE"]

_NA = np.nan

# Cumulative paid claims, Taylor & Ashe (1983); reproduced in
# Mack (1993) and as the "GenIns" dataset of the R ChainLadder package.
_TAYLOR_ASHE_CUMULATIVE = [
    [357848, 1124788, 1735330, 2218270, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463],
    [352118, 1236139, 2170033, 3353322, 3799067, 4120063, 4647867, 4914039, 5339085, _NA],
    [290507, 1292306, 2218525, 3235179, 3985995, 4132918, 4628910, 4909315, _NA, _NA],
    [310608, 1418858, 2195047, 3757447, 4029929, 4381982, 4588268, _NA, _NA, _NA],
    [443160, 1136350, 2128333, 2897821, 3402672, 3873311, _NA, _NA, _NA, _NA],
    [396132, 1333217, 2180715, 2985752, 3691712, _NA, _NA, _NA, _NA, _NA],
    [440832, 1288463, 2419861, 3483130, _NA, _NA, _NA, _NA, _NA, _NA],
    [359480, 1421128, 2864498, _NA, _NA, _NA, _NA, _NA, _NA, _NA],
    [376686, 1363294, _NA, _NA, _NA, _NA, _NA, _NA, _NA, _NA],
    [344014, _NA, _NA, _NA, _NA, _NA, _NA, _NA, _NA, _NA],
]

#: Total chain ladder reserve published in Mack (1993).
TAYLOR_ASHE_MACK_TOTAL_RESERVE = 18_680_856
#: Total Mack standard error published in Mack (1993).
TAYLOR_ASHE_MACK_TOTAL_SE = 2_447_095


def taylor_ashe() -> Triangle:
    """The Taylor-Ashe (1983) 10x10 cumulative paid triangle.

    Origins are labelled 1..10 and development periods 1..10, as in
    Mack (1993).
    """
    return Triangle(_TAYLOR_ASHE_CUMULATIVE)
