import numpy as np

from vpop_calibration.pynlme.diagnostics import kaplan_meier


def test_kaplan_meier_with_censoring():
    durations = np.array([5.0, 5.0, 7.0, 9.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0])
    died = np.array([True, True, False, True] + [False] * 6)
    times, survival = kaplan_meier(durations, died)
    np.testing.assert_allclose(times, [0.0, 5.0, 9.0, 12.0])
    np.testing.assert_allclose(survival, [1.0, 0.8, 0.8 * 6 / 7, 0.8 * 6 / 7])


def test_kaplan_meier_with_event_at_time_zero():
    durations = np.array([0.0, 2.0, 4.0, 4.0, 6.0])
    died = np.array([True, True, False, True, False])
    times, survival = kaplan_meier(durations, died)
    np.testing.assert_allclose(times, [0.0, 0.0, 2.0, 4.0, 6.0])
    np.testing.assert_allclose(survival, [1.0, 0.8, 0.6, 0.4, 0.4])
