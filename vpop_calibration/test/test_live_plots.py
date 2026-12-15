"""Live plots must work without IPython, and be skipped without matplotlib."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

import vpop_calibration.compatibility as compatibility
import vpop_calibration.pynlme.conditional_distribution as conditional_distribution
import vpop_calibration.saem.plot as saem_plot
from vpop_calibration.compatibility import LiveFigure
from vpop_calibration.model.plot import LossPlot
from vpop_calibration.pynlme.conditional_distribution import (
    ConditionalDistributionSampler,
)
from vpop_calibration.saem.plot import OptimizerPlot


class FakeHandle:
    def __init__(self):
        self.updates = 0

    def update(self, fig):
        self.updates += 1


@pytest.fixture
def live_mode(monkeypatch):
    """Run the live plots as outside the test suite."""
    monkeypatch.setattr(compatibility, "smoke_test", False)
    monkeypatch.setattr(saem_plot, "smoke_test", False)


@pytest.fixture
def without_ipython(live_mode, monkeypatch):
    monkeypatch.setattr(compatibility, "display", None)


@pytest.fixture
def with_ipython(live_mode, monkeypatch):
    handle = FakeHandle()
    monkeypatch.setattr(compatibility, "display", lambda fig, display_id: handle)
    return handle


def history(nb_iter: int) -> dict[str, list]:
    return {
        "iteration": list(range(nb_iter)),
        "loss": list(np.linspace(1.0, 0.0, nb_iter)),
        "beta": list(np.ones(nb_iter)),
    }


def sampler_with_history(nb_patients: int = 2) -> ConditionalDistributionSampler:
    sampler = ConditionalDistributionSampler.__new__(ConditionalDistributionSampler)
    sampler.model = SimpleNamespace(nb_patients=nb_patients)
    sampler.live_plot = True
    sampler.nb_improved_history = [1, 0, 2]
    sampler.indiv_log_prob = np.zeros((3, nb_patients))
    return sampler


def test_live_figure_updates_the_ipython_handle(with_ipython):
    fig, _ = plt.subplots()
    live = LiveFigure(fig)
    live.refresh()
    assert with_ipython.updates == 1


def test_live_figure_redraws_through_matplotlib_without_ipython(
    without_ipython, monkeypatch
):
    fig, _ = plt.subplots()
    draws = []
    monkeypatch.setattr(fig.canvas, "draw_idle", lambda: draws.append(1))
    live = LiveFigure(fig)
    live.refresh()
    assert draws == [1]


def test_optimizer_plot_updates_without_ipython(without_ipython):
    plot = OptimizerPlot(history(2), nb_tot_iter=10, facet_size=(2.0, 1.2))
    plot.update(history(5))
    assert list(plot.traces["loss"].get_xdata()) == list(range(5))
    plot.close()


def test_optimizer_plot_updates_the_ipython_handle(with_ipython):
    plot = OptimizerPlot(history(2), nb_tot_iter=10, facet_size=(2.0, 1.2))
    plot.update(history(5))
    assert with_ipython.updates == 1
    plot.close()


def test_optimizer_plot_is_skipped_without_matplotlib(live_mode, monkeypatch):
    monkeypatch.setattr(saem_plot, "plt", None)
    plot = OptimizerPlot(history(2), nb_tot_iter=10, facet_size=(2.0, 1.2))
    plot.update(history(5))
    plot.close()


def test_loss_plot_updates_without_ipython(without_ipython):
    plot = LossPlot()
    plot.update_plot(np.arange(3), np.ones(3), np.ones(3))
    assert list(plot.traces["training"].get_xdata()) == [0, 1, 2]


def test_convergence_plot_updates_without_ipython(without_ipython):
    sampler = sampler_with_history()
    sampler.build_convergence_plot()
    sampler.update_convergence_plot()
    assert len(sampler.traces["num_improved"].get_xdata()) == 3


def test_convergence_plot_is_skipped_without_matplotlib(live_mode, monkeypatch):
    monkeypatch.setattr(conditional_distribution, "plt", None)
    sampler = sampler_with_history()
    sampler.build_convergence_plot()
    assert sampler.live_plot is False
