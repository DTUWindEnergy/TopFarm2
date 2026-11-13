import numpy as np
import openmdao.api as om
import pytest
from openmdao.core.driver import Driver

from topfarm.drivers._openmdao_utils import constraint_bounds, desvar_bounds, set_design_vars
from topfarm.drivers.genetic_algorithm_driver import SimpleGADriver
from topfarm.drivers.random_search_driver import RandomSearchDriver


def _problem(driver, desvar_kwargs, con_kwargs=None):
    prob = om.Problem()
    prob.model.add_subsystem('ivc', om.IndepVarComp('x', np.array([100., 300.])), promotes=['*'])
    prob.model.add_subsystem('obj', om.ExecComp('f = sum((x - 300.)**2)', x=np.zeros(2)), promotes=['*'])
    prob.model.add_subsystem('con', om.ExecComp('g = sum(x)', x=np.zeros(2)), promotes=['*'])
    prob.model.add_design_var('x', **desvar_kwargs)
    prob.model.add_objective('f')
    if con_kwargs is not None:
        prob.model.add_constraint('g', **con_kwargs)
    prob.driver = driver
    prob.setup()
    prob.final_setup()
    return prob


@pytest.mark.parametrize('scaling', [{}, {'ref0': 0., 'ref': 1000.}, {'scaler': 2., 'adder': 5.}])
def test_set_design_vars_round_trip(scaling):
    # Writing back the driver-scaled values a driver reads must leave the model unchanged
    prob = _problem(Driver(), dict(lower=0., upper=1000., **scaling))
    before = prob.get_val('x').copy()
    x = prob.driver.get_design_var_values()['x']
    set_design_vars(prob.driver, x, {'x': (0, 2)})
    np.testing.assert_allclose(prob.get_val('x'), before)


def test_set_design_vars_unscales():
    prob = _problem(Driver(), dict(lower=0., upper=1000., ref0=0., ref=1000.))
    set_design_vars(prob.driver, np.array([0.25, 0.5]), {'x': (0, 2)})
    np.testing.assert_allclose(prob.get_val('x'), [250., 500.])


def test_desvar_bounds_are_driver_scaled():
    prob = _problem(Driver(), dict(lower=100., upper=900., ref0=0., ref=1000.))
    lower, upper = desvar_bounds(prob.driver, 'x')
    np.testing.assert_allclose(lower, 0.1)
    np.testing.assert_allclose(upper, 0.9)


def test_desvar_bounds_unbounded():
    prob = _problem(Driver(), {})
    lower, upper = desvar_bounds(prob.driver, 'x')
    assert np.all(lower == -1e30) and np.all(upper == 1e30)


def test_constraint_bounds_are_driver_scaled():
    prob = _problem(Driver(), dict(lower=0., upper=1000.), dict(upper=500., ref=1000.))
    lower, upper, equals = constraint_bounds(prob.driver, 'g')
    assert lower is None and equals is None
    np.testing.assert_allclose(upper, 0.5)


def test_simple_ga_with_scaled_design_vars():
    # The GA works in driver-scaled space; with ref0/ref the optimum must still land on x=300
    driver = SimpleGADriver(max_gen=40, pop_size=40, bits={'x': 10})
    driver._randomstate = 1
    prob = _problem(driver, dict(lower=0., upper=1000., ref0=0., ref=1000.))
    np.random.seed(1)
    prob.run_driver()
    x = prob.get_val('x')
    assert np.all((0. <= x) & (x <= 1000.))
    np.testing.assert_allclose(x, [300., 300.], atol=10.)


def test_random_search_with_scaled_design_vars():
    # Values and bounds handed to randomize_func must share the driver-scaled space, and
    # writing back an unchanged design must leave the model unchanged
    seen = []

    def keep(desvar_dict):
        values, lbound, ubound = desvar_dict['x']
        seen.append((values.copy(), np.copy(lbound), np.copy(ubound)))
        return desvar_dict

    driver = RandomSearchDriver(keep, max_iter=3, max_time=10, disp=False)
    prob = _problem(driver, dict(lower=100., upper=900., ref0=0., ref=1000.))
    prob.run_driver()
    values, lbound, ubound = seen[0]
    np.testing.assert_allclose(values, [0.1, 0.3])
    np.testing.assert_allclose(lbound, 0.1)
    np.testing.assert_allclose(ubound, 0.9)
    np.testing.assert_allclose(prob.get_val('x'), [100., 300.])


class _DiscreteObjective(om.ExplicitComponent):
    def initialize(self):
        self.options.declare('vector', default=False)
        self.options.declare('mixed', default=False)

    def setup(self):
        self.add_discrete_input('n', val=np.array([1, 2]) if self.options['vector'] else 1)
        if self.options['mixed']:
            self.add_input('z', val=0.)
        self.add_output('f', val=0.)

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        outputs['f'] = np.sum((np.asarray(discrete_inputs['n']) - 3)**2)
        if self.options['mixed']:
            outputs['f'] += (inputs['z'] - 1.)**2


@pytest.mark.parametrize('kind', ['ga', 'random'])
@pytest.mark.parametrize('vector,mixed', [(False, False), (True, True)])
def test_discrete_design_vars(kind, vector, mixed):
    def choose_optimum(variables):
        variables['n'][0][:] = 3
        if mixed:
            variables['z'][0][:] = variables['z'][2]
        return variables

    if kind == 'ga':
        driver = SimpleGADriver(max_gen=10, pop_size=20, bits={'z': 3} if mixed else {})
        driver._randomstate = 1
    else:
        driver = RandomSearchDriver(choose_optimum, max_iter=2, disp=False)
    prob = om.Problem(driver=driver)
    ivc = om.IndepVarComp()
    ivc.add_discrete_output('n', val=np.array([1, 2]) if vector else 1)
    if mixed:
        ivc.add_output('z', val=0.)
    prob.model.add_subsystem('ivc', ivc, promotes=['*'])
    prob.model.add_subsystem('obj', _DiscreteObjective(vector=vector, mixed=mixed), promotes=['*'])
    prob.model.add_design_var('n', lower=0, upper=3)
    if mixed:
        prob.model.add_design_var('z', lower=0., upper=1., ref=2., ref0=-1.)
    prob.model.add_objective('f')
    prob.setup()
    np.random.seed(1)
    prob.run_driver()
    np.testing.assert_array_equal(prob.get_val('n'), np.full(2, 3) if vector else 3)
    assert np.asarray(prob.get_val('n')).dtype.kind in 'iu'
    if mixed:
        np.testing.assert_allclose(prob.get_val('z'), 1.)


@pytest.mark.parametrize('kwargs,expected_lower,expected_upper', [
    ({'lower': 0., 'upper': 1000., 'scaler': -1.}, [-1000., -1000.], [0., 0.]),
    ({'lower': 100., 'upper': 900., 'ref0': 1000., 'ref': 0.}, [0.1, 0.1], [0.9, 0.9]),
    ({'lower': 100., 'scaler': np.array([-2., 1.]), 'adder': 5.}, [-1e30, 105.], [-210., 1e30]),
    ({'upper': 900., 'scaler': np.array([-2., 1.]), 'adder': 5.}, [-1810., -1e30], [1e30, 905.]),
    ({'lower': np.array([-np.inf, 100.]), 'upper': np.array([900., np.inf]),
      'scaler': np.array([-2., -1.])}, [-1800., -1e30], [1e30, -100.]),
])
def test_desvar_bounds_with_negative_scaling(kwargs, expected_lower, expected_upper):
    prob = _problem(Driver(), kwargs)
    lower, upper = desvar_bounds(prob.driver, 'x')
    np.testing.assert_allclose(lower, expected_lower)
    np.testing.assert_allclose(upper, expected_upper)


def test_simple_ga_with_negative_scaling_and_default_bits():
    driver = SimpleGADriver(max_gen=10, pop_size=20)
    driver._randomstate = 1
    prob = _problem(driver, {'lower': 0., 'upper': 1000., 'scaler': -1.})
    np.random.seed(1)
    prob.run_driver()
    np.testing.assert_allclose(prob.get_val('x'), [300., 300.], atol=50.)


@pytest.mark.parametrize('con_kwargs,x,expected_penalty', [
    ({'upper': np.array([1., np.inf])}, [2., 2.], 10.),
    ({'lower': np.array([-np.inf, 1.])}, [2., 0.], 10.),
    ({'upper': 1., 'scaler': np.array([1., -2.])}, [2., 2.], 30.),
    ({'lower': 1., 'scaler': np.array([1., -2.])}, [0., 0.], 30.),
    ({'upper': np.array([1., np.inf]), 'scaler': np.array([-1., 2.])}, [2., 2.], 10.),
    ({'lower': 0., 'scaler': -1.}, [1., 1.], 0.),
    ({'lower': 0., 'scaler': -1.}, [-1., -1.], 20.),
    ({'equals': np.array([1., 2.]), 'scaler': np.array([-1., 2.])}, [2., 3.], 30.),
])
@pytest.mark.parametrize('preceding_constraint', [False, True])
def test_ga_penalty_for_vector_constraints(con_kwargs, x, expected_penalty, preceding_constraint):
    driver = SimpleGADriver()
    prob = om.Problem(driver=driver)
    prob.model.add_subsystem('ivc', om.IndepVarComp('x', val=np.asarray(x)), promotes=['*'])
    prob.model.add_subsystem('obj', om.ExecComp('f=sum(x*x)', x=np.zeros(2)), promotes=['*'])
    prob.model.add_subsystem('con', om.ExecComp(['g=x', 'h=x'], x=np.zeros(2),
                                                g=np.zeros(2), h=np.zeros(2)), promotes=['*'])
    prob.model.add_design_var('x', lower=-10., upper=10.)
    prob.model.add_objective('f')
    if preceding_constraint:
        prob.model.add_constraint('h', upper=10.)
    prob.model.add_constraint('g', **con_kwargs)
    prob.setup()
    prob.final_setup()
    driver._desvar_idx = {'x': (0, 2)}
    fitness, success, _ = driver.objective_callback(np.asarray(x), 0)
    assert success
    assert fitness == pytest.approx(np.sum(np.square(x)) + expected_penalty)
