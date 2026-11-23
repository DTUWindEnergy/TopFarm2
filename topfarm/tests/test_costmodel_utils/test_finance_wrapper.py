import numpy as np
import numpy.testing as npt
import openmdao.api as om
from py_wake.examples.data.hornsrev1 import V80

from topfarm.cost_models.economic_models.finance_wrapper import (
    OffshoreWindPlantFinanceWrapper,
)


def npv_problem(n_wt=4):
    comp = OffshoreWindPlantFinanceWrapper(V80(), n_wt, el_price=6, LIFETIME=25)
    prob = om.Problem()
    prob.model.add_subsystem('npv_comp', comp, promotes=['*'])
    prob.setup()
    prob['aep'] = 50000.
    prob['water_depth'] = np.linspace(20, 35, n_wt)
    prob.run_model()
    return prob


def test_npv_partials():
    prob = npv_problem()
    data = prob.check_partials(method='fd', form='central', step=1e-3, out_stream=None)['npv_comp']
    for wrt in ['aep', 'water_depth']:
        J = data['npv', wrt]
        assert np.all(J['J_fwd'] != 0)
        npt.assert_allclose(J['J_fwd'], J['J_fd'], rtol=1e-6)


def test_npv_trends():
    prob = npv_problem()
    npv = prob['npv'][0]
    # more energy sold earns more
    prob['aep'] = 60000.
    prob.run_model()
    assert prob['npv'][0] > npv
    # deeper water costs more
    prob['aep'] = 50000.
    prob['water_depth'] += 10
    prob.run_model()
    assert prob['npv'][0] < npv
