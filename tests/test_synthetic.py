import numpy as np
import pytest

from reserving import chain_ladder, default_pattern, generate_triangle


@pytest.mark.parametrize("process", ["odp", "lognormal"])
def test_shapes_and_consistency(process):
    sim = generate_triangle(n=8, process=process, seed=1)
    assert sim.observed.shape == (8, 8)
    assert sim.full_incremental.shape == (8, 8)
    assert sim.future_mask.sum() == 8 * 7 // 2
    np.testing.assert_array_equal(sim.future_mask, ~sim.observed.observed_mask)
    obs = sim.observed.observed_mask
    np.testing.assert_allclose(sim.observed.incremental[obs], sim.full_incremental[obs])
    assert np.isnan(sim.future_incremental[obs]).all()
    assert sim.true_reserve.shape == (8,)
    assert sim.true_reserve[0] == 0.0
    # Latest observed plus true reserve equals the true ultimate.
    np.testing.assert_allclose(
        sim.observed.latest_diagonal() + sim.true_reserve, sim.full_incremental.sum(axis=1)
    )
    assert sim.true_total_reserve == pytest.approx(sim.true_reserve.sum())


def test_seed_reproducible():
    a = generate_triangle(seed=42)
    b = generate_triangle(seed=42)
    c = generate_triangle(seed=43)
    np.testing.assert_array_equal(a.full_incremental, b.full_incremental)
    assert not np.array_equal(a.full_incremental, c.full_incremental)


def test_odp_values_are_multiples_of_phi():
    sim = generate_triangle(process="odp", phi=500.0, seed=3)
    np.testing.assert_allclose(sim.full_incremental % 500.0, 0.0)


def test_pattern_normalised_and_validated():
    p = default_pattern(10)
    assert p.sum() == pytest.approx(1.0) and (p > 0).all()
    sim = generate_triangle(n=3, pattern=[2.0, 1.0, 1.0], seed=0)
    np.testing.assert_allclose(sim.pattern, [0.5, 0.25, 0.25])
    with pytest.raises(ValueError):
        generate_triangle(n=3, pattern=[1.0, 1.0])
    with pytest.raises(ValueError):
        generate_triangle(process="normal")


def test_chain_ladder_roughly_unbiased_on_low_noise_data():
    sim = generate_triangle(n=10, process="lognormal", sigma=0.01, seed=7)
    cl = chain_ladder(sim.observed)
    assert cl.total_reserve == pytest.approx(sim.expected_reserve.sum(), rel=0.02)


@pytest.mark.parametrize("options", [{"pattern": [np.nan] * 10}, {"ultimate": np.inf},
                                    {"phi": np.inf}, {"process": "lognormal", "sigma": np.nan}])
def test_nonfinite_generator_inputs_are_rejected(options):
    with pytest.raises(ValueError, match="finite"):
        generate_triangle(**options)
