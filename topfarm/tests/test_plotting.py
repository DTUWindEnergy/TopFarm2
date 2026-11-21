import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from topfarm import TopFarmProblem
from topfarm.constraint_components.boundary import XYBoundaryConstraint
from topfarm.cost_models.cost_model_wrappers import CostModelComponent
from topfarm.plotting import XYPlotComp

matplotlib.use("Agg")

BOUNDARY = np.array([(0, 0), (1, 1), (3, 0), (3, 2), (0, 2)])


@pytest.fixture(autouse=True)
def no_figures(monkeypatch):
    monkeypatch.setattr(plt, "pause", lambda *args, **kwargs: None)
    plt.close("all")
    yield
    plt.close("all")


def get_problem(plot_comp):
    return TopFarmProblem(
        design_vars={'x': [0.5, 1.5], 'y': [0.5, 1.5]},
        cost_comp=CostModelComponent(input_keys=[], n_wt=2, cost_function=lambda: 1),
        constraints=[XYBoundaryConstraint(BOUNDARY, 'polygon')],
        plot_comp=plot_comp)


def test_no_figure_before_compute():
    get_problem(XYPlotComp())
    assert plt.get_fignums() == []


def test_plot_constraints_draws_into_current_axes():
    tf = get_problem(XYPlotComp())
    fig = plt.figure()
    tf.plot_comp.plot_constraints()
    assert plt.get_fignums() == [fig.number]
    assert len(fig.axes[0].lines) == 1  # the boundary


def test_compute_draws_into_own_figure():
    tf = get_problem(XYPlotComp())
    tf.evaluate()
    tf.evaluate()
    assert len(plt.get_fignums()) == 1
    own_ax = plt.gcf().axes[0]
    assert len(own_ax.lines) > 0

    # outside compute, the plotting methods draw into the current axes, not the component's own
    fig = plt.figure()
    tf.plot_comp.plot_constraints()
    assert len(fig.axes[0].lines) == 1
    assert own_ax not in fig.axes


def test_user_axes():
    fig, ax = plt.subplots()
    tf = get_problem(XYPlotComp(ax=ax))
    tf.evaluate()
    assert plt.get_fignums() == [fig.number]
    assert len(ax.lines) > 0
    plt.figure()
    n_lines = len(ax.lines)
    tf.plot_comp.plot_constraints()
    assert len(ax.lines) == n_lines + 1
