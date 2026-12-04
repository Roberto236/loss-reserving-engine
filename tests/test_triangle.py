import numpy as np
import pytest

from reserving import Triangle, taylor_ashe


def small():
    return Triangle(
        [[100.0, 150.0, 175.0], [110.0, 170.0, np.nan], [120.0, np.nan, np.nan]],
        origins=[2020, 2021, 2022],
    )


def test_cumulative_incremental_round_trip():
    tri = taylor_ashe()
    rebuilt = Triangle(tri.incremental, cumulative=False)
    assert rebuilt == tri
    np.testing.assert_array_equal(np.nancumsum(tri.incremental, axis=1)[tri.observed_mask],
                                  tri.cumulative[tri.observed_mask])


def test_incremental_values():
    inc = small().incremental
    np.testing.assert_array_equal(inc[0], [100.0, 50.0, 25.0])
    np.testing.assert_array_equal(inc[1, :2], [110.0, 60.0])
    assert np.isnan(inc[1, 2]) and np.isnan(inc[2, 1])


def test_latest_and_calendar_diagonals():
    tri = small()
    np.testing.assert_array_equal(tri.latest_diagonal(), [175.0, 170.0, 120.0])
    np.testing.assert_array_equal(tri.latest_dev_index(), [2, 1, 0])
    np.testing.assert_array_equal(tri.calendar_diagonal(0), [100.0])
    np.testing.assert_array_equal(tri.calendar_diagonal(1), [50.0, 110.0])
    np.testing.assert_array_equal(tri.calendar_diagonal(2), [25.0, 60.0, 120.0])
    np.testing.assert_array_equal(tri.calendar_diagonal(2, cumulative=True), [175.0, 170.0, 120.0])
    np.testing.assert_array_equal(tri.calendar_totals(), [100.0, 160.0, 205.0])


def test_calendar_totals_sum_to_observed_total():
    tri = taylor_ashe()
    assert tri.calendar_totals().sum() == pytest.approx(tri.latest_diagonal().sum())


@pytest.mark.parametrize(
    "data",
    [
        [[1.0, np.nan, 3.0], [1.0, np.nan, np.nan]],  # gap within a row
        [[1.0, np.nan], [1.0, 2.0]],  # later row longer than earlier
        [[np.nan, np.nan], [np.nan, np.nan]],  # empty row
        [1.0, 2.0],  # not 2-D
    ],
)
def test_invalid_shapes_rejected(data):
    with pytest.raises(ValueError):
        Triangle(data)


def test_label_length_checked():
    with pytest.raises(ValueError):
        Triangle([[1.0, 2.0], [1.0, np.nan]], origins=[1, 2, 3])


def test_csv_round_trip(tmp_path):
    tri = small()
    path = tmp_path / "tri.csv"
    tri.to_csv(path)
    assert Triangle.from_csv(path) == tri
    tri.to_csv(path, cumulative=False)
    assert Triangle.from_csv(path, cumulative=False) == tri


def test_csv_round_trip_non_integer_values(tmp_path):
    tri = Triangle([[0.1, 0.30000000000000004], [1 / 3, np.nan]], origins=["a", "b"])
    path = tmp_path / "tri.csv"
    tri.to_csv(path)
    assert Triangle.from_csv(path) == tri


def test_text_rendering():
    text = small().to_text()
    lines = text.splitlines()
    assert len(lines) == 4
    assert "175" in lines[1] and lines[0].split()[0] == "origin"
    assert str(small()) == text
