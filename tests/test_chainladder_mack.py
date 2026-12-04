import numpy as np
import pytest

from reserving import Triangle, chain_ladder, mack, taylor_ashe
from reserving.datasets import TAYLOR_ASHE_MACK_TOTAL_RESERVE, TAYLOR_ASHE_MACK_TOTAL_SE

# Per-origin reserves and Mack standard errors for Taylor-Ashe as tabulated in
# Mack (1993) (also the output of R's ChainLadder::MackChainLadder(GenIns)).
PUBLISHED_RESERVES = [0, 94634, 469511, 709638, 984889, 1419459, 2177641, 3920301, 4278972, 4625811]
PUBLISHED_SE = [0, 75535, 121699, 133549, 261406, 411010, 558317, 875328, 971258, 1363155]


def test_chain_ladder_total_reserve_matches_mack_1993():
    cl = chain_ladder(taylor_ashe())
    assert abs(cl.total_reserve - TAYLOR_ASHE_MACK_TOTAL_RESERVE) <= 0.5


def test_chain_ladder_per_origin_reserves():
    cl = chain_ladder(taylor_ashe())
    np.testing.assert_allclose(cl.reserve, PUBLISHED_RESERVES, atol=0.5)


def test_chain_ladder_factors_and_projection():
    cl = chain_ladder(taylor_ashe())
    assert cl.factors[0] == pytest.approx(3.4906, abs=5e-5)
    assert cl.factors[-1] == pytest.approx(1.0177, abs=5e-5)
    obs = cl.triangle.observed_mask
    np.testing.assert_array_equal(cl.full_cumulative[obs], cl.triangle.cumulative[obs])
    assert not np.isnan(cl.full_cumulative).any()
    np.testing.assert_allclose(cl.ultimate, cl.latest * cl.cdf[cl.triangle.latest_dev_index()])


def test_tail_factor_scales_ultimates():
    tri = taylor_ashe()
    base = chain_ladder(tri)
    tailed = chain_ladder(tri, tail=1.05)
    np.testing.assert_allclose(tailed.ultimate, base.ultimate * 1.05)
    assert tailed.reserve[0] == pytest.approx(0.05 * base.latest[0])
    with pytest.raises(ValueError):
        chain_ladder(tri, tail=0.0)


def test_mack_total_se_matches_mack_1993():
    result = mack(taylor_ashe())
    assert abs(result.total_se - TAYLOR_ASHE_MACK_TOTAL_SE) <= 0.5


def test_mack_per_origin_se():
    result = mack(taylor_ashe())
    assert result.se[0] == 0.0
    assert (result.se[1:] > 0).all()
    np.testing.assert_allclose(result.se, PUBLISHED_SE, atol=0.5)
    np.testing.assert_allclose(result.se**2, result.process_se**2 + result.parameter_se**2)


def test_mack_last_sigma_extrapolated():
    s2 = mack(taylor_ashe()).sigma2
    expected = min(s2[-2] ** 2 / s2[-3], s2[-3], s2[-2])
    assert s2[-1] == pytest.approx(expected)


def test_total_se_exceeds_root_sum_of_squares():
    # Shared factor estimates induce positive covariance between origins.
    result = mack(taylor_ashe())
    assert result.total_se > np.sqrt(np.sum(result.se**2))


def test_deterministic_triangle_has_zero_mack_se():
    pattern = np.array([1.0, 2.0, 2.5, 2.75])
    data = np.outer([100.0, 120.0, 90.0, 110.0], pattern)
    data[np.add.outer(np.arange(4), np.arange(4)) >= 4] = np.nan
    result = mack(Triangle(data))
    np.testing.assert_allclose(result.chain_ladder.factors, pattern[1:] / pattern[:-1])
    assert result.total_se == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_mack_rejects_nonpositive_cumulative_claims_in_youngest_origin(value):
    data = [[100, 150, 175, 190], [110, 170, 195, np.nan],
            [120, 180, np.nan, np.nan], [value, np.nan, np.nan, np.nan]]
    with pytest.raises(ValueError, match="strictly positive observed cumulative"):
        mack(Triangle(data))


def test_mack_allows_negative_increments_with_positive_cumulative_claims():
    data = [[100, 150, 140, 145], [110, 160, 155, np.nan],
            [120, 170, np.nan, np.nan], [130, np.nan, np.nan, np.nan]]
    result = mack(Triangle(data))
    assert np.all(np.isfinite(result.se))
    assert np.isfinite(result.total_se)


def test_total_cv_is_undefined_for_zero_total_reserve():
    result = mack(Triangle([[100, 150, 175], [110, 160, 180], [120, 170, 190]]))
    assert result.total_reserve == 0
    assert result.total_se == 0
    assert np.isnan(result.total_cv)
