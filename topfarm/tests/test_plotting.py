import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from topfarm import TopFarmProblem
from topfarm.constraint_components.boundary import XYBoundaryConstraint
from topfarm.cost_models.cost_model_wrappers import CostModelComponent
from topfarm.plotting import XYPlotComp
from topfarm.tests import npt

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


TARGET = np.array([[1., 1.], [3., 0.]])


def get_optimization_problem(plot_comp, maxiter=20, **design_vars):
    from topfarm.cost_models.dummy import DummyCost
    from topfarm.easy_drivers import EasyScipyOptimizeDriver
    return TopFarmProblem(
        design_vars={'x': ([0., 2.], -5, 5), 'y': ([0., 1.], -5, 5), **design_vars},
        cost_comp=DummyCost(TARGET, ['x', 'y']),
        driver=EasyScipyOptimizeDriver(disp=False, maxiter=maxiter),
        plot_comp=plot_comp)


def test_plot_improvements_only():
    tf = get_optimization_problem(XYPlotComp(plot_improvements_only=True))
    tf.optimize()
    n_plots = tf.plot_comp.counter
    assert n_plots == tf.recorder.num_cases

    # a layout worse than the best recorded cost isn't drawn
    tf.evaluate({'x': [-4., 4.], 'y': [-4., 4.]})
    assert tf.plot_comp.counter == n_plots
    # the optimum is
    tf.evaluate({'x': TARGET[:, 0], 'y': TARGET[:, 1]})
    assert tf.plot_comp.counter == n_plots + 1


def test_callback_and_save_plot_per_iteration(tmp_path):
    callback_axes = []
    folder = tmp_path / 'figs'
    tf = get_problem(XYPlotComp(callback=callback_axes.append, save_plot_per_iteration=True,
                                folder_name=str(folder), file_prefix='it'))
    tf.evaluate()
    tf.evaluate()
    own_ax = plt.gcf().axes[0]
    assert callback_axes == [own_ax, own_ax]
    assert sorted(p.name for p in folder.iterdir()) == ['it_1.png', 'it_2.png']


def test_notebook_display(monkeypatch):
    """In a notebook, the figure is shown once with display() and then replaced in place with
    update_display(); a new optimization run gets a new display."""
    import IPython.display

    import topfarm.plotting

    calls = []
    monkeypatch.setattr(topfarm.plotting, 'in_notebook', lambda: True)
    monkeypatch.setattr(topfarm.plotting, 'display',
                        lambda fig, display_id: calls.append(('display', fig, display_id)))
    monkeypatch.setattr(IPython.display, 'update_display',
                        lambda fig, display_id: calls.append(('update', fig, display_id)))
    plot_comp = XYPlotComp()
    tf = get_optimization_problem(plot_comp, maxiter=3)

    tf.optimize()
    first_run = calls[:]
    assert [c[0] for c in first_run] == ['display'] + ['update'] * (len(first_run) - 1)
    assert len(first_run) == plot_comp.counter > 1
    assert {(c[1], c[2]) for c in first_run} == {(plot_comp._fig, first_run[0][2])}
    # the inline backend doesn't show the figure a second time when the cell finishes
    assert plt.get_fignums() == []

    tf.optimize()
    second_run = calls[len(first_run):]
    assert second_run[0][0] == 'display'
    assert second_run[0][2] != first_run[0][2]
    assert {c[2] for c in second_run} == {second_run[0][2]}


def test_turbine_type_plot():
    from topfarm.plotting import TurbineTypePlotComponent

    tf = get_optimization_problem(TurbineTypePlotComponent(['small', 'large']), maxiter=5,
                                  type=([0, 1], 0, 1))
    tf.optimize()
    ax = plt.gcf().axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['small', 'large', 'Initial position']

    # each turbine is drawn in its type's color, and its current position with its type's marker
    colors = list(TurbineTypePlotComponent.colors[[0, 1]])
    markers = list(TurbineTypePlotComponent.markers[[0, 1]])
    unlabelled = [line for line in ax.lines if line.get_label().startswith('_')]
    initial = [line for line in unlabelled if line.get_marker() == '>']
    assert [line.get_markerfacecolor() for line in initial] == colors
    npt.assert_array_equal([line.get_xdata()[0] for line in initial], [0., 2.])
    history = [line for line in unlabelled if line.get_linestyle() == '--']
    assert [line.get_color() for line in history] == colors
    npt.assert_array_equal([line.get_xdata()[0] for line in history], [0., 2.])
    current = [line for line in unlabelled if line.get_marker() in markers]
    assert [line.get_marker() for line in current] == markers
    assert [line.get_markeredgecolor() for line in current] == colors
    npt.assert_array_almost_equal([line.get_xdata()[0] for line in current], tf.state['x'])
