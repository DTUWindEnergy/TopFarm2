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


def test_constraint_tuple_with_scalar_ref_before_array_bound_as_penalty():
    # the penalty input must take the shape of the bound, not of the first key in the dict
    tf = xy3tb.get_tf(
        design_vars={'x': ([0, 1]), 'y': ([0, 0])},
        cost_comp=CostModelComponent(
            input_keys='xy', n_wt=2,
            output_keys=["AEP", ('loads', [3, 3])],
            cost_function=lambda x, y: [np.sin(np.hypot(x, y)).sum(), np.hypot(x, y)],
            objective=True, maximize=True),
        constraints=[('loads', {'ref': 3., 'upper': np.array([3, 3])})],
        driver=EasySimpleGADriver(),
        plot_comp=None)

    assert tf.evaluate({'x': [np.pi / 2, -np.pi / 2]})[0] == pytest.approx(-2)
    assert tf.evaluate({'x': [4, 0], 'y': [0, 0]})[0] == CONSTRAINT_PENALTY + 1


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


@pytest.mark.parametrize('input_keys', [['x'], ['x', 'y']])
def test_AEPMaxLoadCostModelComponent_gradient(input_keys):
    x0, y0 = np.array([.3, 1.2, -.7]), np.array([.5, -.4, .9])

    def aep_load(x, y=y0):
        return np.sum(np.sin(x) * np.cos(y)), np.array([x**2 * y, x + y**3])

    def aep_load_gradient(x, y=y0):
        # loads has two rows of n_wt values, so its derivatives have 2 * n_wt rows
        d_x = np.cos(x) * np.cos(y), np.vstack([np.diag(2 * x * y), np.eye(len(x))])
        d_y = -np.sin(x) * np.sin(y), np.vstack([np.diag(x**2), np.diag(3 * y**2)])
        # one (d_aep, d_load) pair per input key; a single key may return the pair alone
        return [d_x, d_y] if len(input_keys) > 1 else d_x

    cost_comp = AEPMaxLoadCostModelComponent(
        input_keys=input_keys, n_wt=3, aep_load_function=aep_load, aep_load_gradient=aep_load_gradient,
        max_loads=np.full((2, 3), 10.), output_keys=['AEP', ('loads', np.zeros((2, 3)))])
    tf = TopFarmProblem({k: {'x': x0, 'y': y0}[k] for k in input_keys}, cost_comp=cost_comp,
                        driver=EasyScipyOptimizeDriver(disp=False), plot_comp=NoPlot())
    tf.evaluate()
    check = tf.check_partials(includes=[cost_comp.pathname], method='fd', form='central', step=1e-6,
                              out_stream=None)[cost_comp.pathname]
    checked = set()
    for (of, wrt), data in check.items():
        if of in ('cost', 'AEP', 'loads') and wrt in input_keys:
            npt.assert_allclose(data['J_fwd'], data['J_fd'], atol=1e-6)
            assert np.any(data['J_fwd'] != 0)
            checked.add((of, wrt))
    assert checked == {(of, wrt) for of in ('cost', 'AEP', 'loads') for wrt in input_keys}


@pytest.mark.parametrize('n_wt', [2, 3])
def test_AEPMaxLoadCostModelComponent_gradient_needs_a_pair_per_input_key(n_wt):
    # with two turbines, a single (d_aep, d_load) pair could unpack as two pairs, so it is checked explicitly
    x0, y0 = np.arange(n_wt, dtype=float), np.ones(n_wt)

    def aep_load(x, y):
        return np.sum(x * y), x

    def single_pair(x, y):
        return y, np.eye(n_wt)

    cost_comp = AEPMaxLoadCostModelComponent(
        input_keys=['x', 'y'], n_wt=n_wt, aep_load_function=aep_load, aep_load_gradient=single_pair,
        max_loads=np.full(n_wt, 10.), output_keys=['AEP', ('loads', np.zeros(n_wt))])
    tf = TopFarmProblem({'x': x0, 'y': y0}, cost_comp=cost_comp,
                        driver=EasyScipyOptimizeDriver(disp=False), plot_comp=NoPlot())
    tf.evaluate()
    with pytest.raises(ValueError, match=r'one \(d_aep, d_load\) tuple or list per input key \(x, y\)'):
        tf.compute_totals(['cost'], wrt=['x', 'y'])
