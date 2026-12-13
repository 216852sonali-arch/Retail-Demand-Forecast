import numpy as np

from retail_forecast.models.sequences import COVARIATES, build_windows


def test_window_shapes_and_alignment(processed):
    w = build_windows(processed, 56, 7)
    assert w.x_past.shape == (len(w.origins), 56, 2 + len(COVARIATES))
    assert w.x_future.shape[1:] == (7, len(COVARIATES))
    assert not np.isnan(w.x_past).any() and not np.isnan(w.x_future).any()
    i = 200
    o = w.origins[i]
    assert w.target_dates[i][0] == processed["date"].to_numpy()[o + 1]
    expected = processed["sales"].to_numpy()[o + 1] / w.level[i] - 1
    if w.mask[i, 0]:
        assert np.isclose(w.y[i, 0], expected, atol=1e-5)


def test_inputs_do_not_see_targets(processed):
    a = build_windows(processed, 56, 7, np.array([300]))
    p2 = processed.copy()
    p2.loc[301:, ["sales", "sales_clean"]] *= 5
    b = build_windows(p2, 56, 7, np.array([300]))
    np.testing.assert_array_equal(a.x_past, b.x_past)
    np.testing.assert_array_equal(a.x_future, b.x_future)


def test_closed_days_masked(processed):
    w = build_windows(processed, 56, 7)
    closed_idx = np.flatnonzero(processed["is_closed"].to_numpy() == 1)[0]
    rows = np.flatnonzero((w.origins < closed_idx) & (w.origins + 7 >= closed_idx))
    assert (w.mask[rows[0], closed_idx - w.origins[rows[0]] - 1] == 0)
