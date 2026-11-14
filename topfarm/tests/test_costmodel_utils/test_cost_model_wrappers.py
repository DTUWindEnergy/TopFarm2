import types
import pytest
import numpy as np
from topfarm.cost_models import cost_model_wrappers
from topfarm.cost_models.cost_model_wrappers import CostModelComponent, \
    AEPCostModelComponent, AEPMaxLoadCostModelComponent
from topfarm.constraint_components.spacing import SpacingConstraint
from topfarm.constraint_components.boundary import XYBoundaryConstraint, CircleBoundaryComp, CircleBoundaryConstraint
from topfarm import TopFarmProblem
from topfarm.easy_drivers import EasyScipyOptimizeDriver, EasySimpleGADriver
from topfarm.plotting import NoPlot, XYPlotComp
from topfarm.tests import npt
from topfarm.tests.test_files import xy3tb
from topfarm.constants import CONSTRAINT_PENALTY


boundary = [(0, 0), (6, 0), (6, -10), (0, -10)]  # turbine boundaries
initial = np.array([[6, 0], [6, -8], [1, 1], [-1, -8]])  # initial turbine layouts
optimal_with_constraints = np.array([[2.5, -3], [6, -7], [4.5, -3], [3, -7]])  # optimal turbine layout
min_spacing = 2  # min distance between turbines
optimal = np.array([[3, -3], [7, -7], [4, -3], [3, -7]])  # desired turbine layouts


def get_tf(cost_comp, plot_comp=NoPlot()):
    return TopFarmProblem(
        dict(zip('xy', initial.T)),
        cost_comp=cost_comp,
        plot_comp=plot_comp,
        constraints=[SpacingConstraint(min_spacing), XYBoundaryConstraint(boundary)],
        driver=EasyScipyOptimizeDriver(disp=False),
        expected_cost=1e-1)


def cost(x, y):
    opt_x, opt_y = optimal.T
    return np.sum((x - opt_x)**2 + (y - opt_y)**2)


def aep_cost(x, y):
    opt_x, opt_y = optimal.T
    return -np.sum((x - opt_x)**2 + (y - opt_y)**2)


def gradients(x, y):
    return (2 * x - 2 * optimal[:, 0]), (2 * y - 2 * optimal[:, 1])


def aep_gradients(x, y):
    return -(2 * x - 2 * optimal[:, 0]), -(2 * y - 2 * optimal[:, 1])


def test_CostModelComponent():
    tf = get_tf(CostModelComponent(['x', 'y'], 4, cost, gradients))
    tf.optimize()
    np.testing.assert_array_almost_equal(tf.turbine_positions[:, :2], optimal_with_constraints, 5)


def test_cost_model_component_no_gradients():
    tf = get_tf(CostModelComponent(['x', 'y'], 4, cost, None))
    tf.optimize()
    np.testing.assert_array_almost_equal(tf.turbine_positions[:, :2], optimal_with_constraints, 4)


def test_aep_cost_model_component():
    tf = get_tf(AEPCostModelComponent(['x', 'y'], 4, aep_cost, aep_gradients))
    tf.optimize()
    np.testing.assert_array_almost_equal(tf.turbine_positions[:, :2], optimal_with_constraints, 5)


def test_maxiter_CostModelComponent(monkeypatch):
    # The max_eval budget counts each gradient evaluation as (mean gradient time / mean function time)
    # function evaluations, measured with time.time(). A fake clock where a function evaluation takes 1
    # time unit and a gradient evaluation 2 makes the count deterministic.
    clock = [0.0]
    monkeypatch.setattr(cost_model_wrappers, 'time', types.SimpleNamespace(time=lambda: clock[0]))

    def timed(func, duration):
        def wrapper(x, y):
            clock[0] += duration
            return func(x, y)
        return wrapper

    max_eval = 10
    tf = get_tf(AEPCostModelComponent(['x', 'y'], 4, timed(aep_cost, 1), timed(aep_gradients, 2),
                                      max_eval=max_eval))
    _, _, recorder = tf.optimize()
    cost_comp = tf.cost_comp
    assert cost_comp.counter == cost_comp.n_func_eval + 2 * cost_comp.n_grad_eval
    # evaluation stops once the budget is spent; a gradient evaluation (2 units) may overshoot it by 1
    assert max_eval <= cost_comp.counter <= max_eval + 1
    # the optimizer kept going, but the cost stayed at its value from the last real evaluation
    assert recorder.num_cases > cost_comp.n_func_eval
    npt.assert_array_equal(recorder['AEP'][cost_comp.n_func_eval:], recorder['AEP'][cost_comp.n_func_eval - 1])


def test_cost_model_component_diff_shape_input():
    def aep_cost(x, y, h):
        opt_x, opt_y = optimal.T
        return -np.sum((x - opt_x)**2 + (y - opt_y)**2) + h, {'add_out': sum(x)}
    cost_comp = AEPCostModelComponent(['x', 'y', ('h', 0)], 4, aep_cost, additional_output=[('add_out', 0)])
    tf = TopFarmProblem(
        dict(zip('xy', initial.T)),
        cost_comp=cost_comp,
        constraints=[SpacingConstraint(min_spacing), XYBoundaryConstraint(boundary)],
        driver=EasyScipyOptimizeDriver(disp=False),
        ext_vars={'h': 0})
    cost0, _, _ = tf.optimize(state={'h': 0})
    cost10, _, _ = tf.optimize(state={'h': 10})
    npt.assert_almost_equal(cost10, cost0 - 10)


def test_cost_model_component_additional_output():
    def aep_cost(x, y):
        opt_x, opt_y = optimal.T
        return -np.sum((x - opt_x)**2 + (y - opt_y)**2), {'add_out': sum(x)}
    tf = get_tf(AEPCostModelComponent(['x', 'y'], 4, aep_cost, aep_gradients, additional_output=[('add_out', 0)]))
    _, state, _ = tf.optimize()
    npt.assert_array_almost_equal(tf.turbine_positions[:, :2], optimal_with_constraints, 5)
    npt.assert_equal(sum(state['x']), state['add_out'])


def test_AEPMaxLoadCostModelComponent_as_penalty():
    tf = xy3tb.get_tf(
        design_vars={'x': ([0]), 'y': ([0])},
        cost_comp=AEPMaxLoadCostModelComponent(
            input_keys='xy', n_wt=1,
            aep_load_function=lambda x, y: (-np.sin(np.hypot(x, y)), np.hypot(x, y)),
            max_loads=3),
        constraints=[],
        driver=EasySimpleGADriver(),
        plot_comp=None)

    # check normal result that satisfies the penalty
    assert tf.evaluate({'x': np.pi / 2})[0] == pytest.approx(1)
    # check penalized result if capacity constraint is not satisfied
    for x, y in [(4, 0), (0, 4)]:
        assert tf.evaluate({'x': x, 'y': y})[0] == CONSTRAINT_PENALTY + 1


def test_AEPMaxLoadCostModelComponent_as_penalty_multi_wt():
    tf = xy3tb.get_tf(
        design_vars={'x': ([0, 1]), 'y': ([0, 0])},
        cost_comp=AEPMaxLoadCostModelComponent(
            input_keys='xy', n_wt=2,
            output_keys=["AEP", ('loads', [3, 3])],
            aep_load_function=lambda x, y: (-np.sin(np.hypot(x, y)).sum(), np.hypot(x, y)),
            max_loads=[3, 3]),
        constraints=[],
        driver=EasySimpleGADriver(),
        plot_comp=None)

    # check normal result that satisfies the penalty
    assert tf.evaluate({'x': [np.pi / 2, -np.pi / 2]})[0] == pytest.approx(2)
    # check penalized result if capacity constraint is not satisfied
    for x, y in [([4, 0], [0, 0]), ([0, 0], [4, 0]), ([4, 4], [0, 0])]:
        assert tf.evaluate({'x': x, 'y': y})[0] == CONSTRAINT_PENALTY + 1


def test_AEPMaxLoadCostModelComponent_constraint():

    tf = TopFarmProblem(
        design_vars={'x': ([1]), 'y': (.1, 0, 2.5)},
        # design_vars={'x': ([2.9], [1], [3])},
        cost_comp=AEPMaxLoadCostModelComponent(
            input_keys='xy', n_wt=1,
            aep_load_function=lambda x, y: (np.hypot(x, y), x),
            max_loads=3),
        constraints=[CircleBoundaryConstraint((0, 0), 7)],
    )

    tf.evaluate()
    cost, state, recorder = tf.optimize()
    npt.assert_allclose(state['x'], 3)  # constrained by max_loads
    npt.assert_allclose(state['y'], 2.5)  # constrained by design var lim
