import numpy as np
import pytest

from topfarm import TopFarmProblem
from topfarm.constraint_components.boundary import XYBoundaryConstraint
from topfarm.constraint_components.spacing import SpacingConstraint
from topfarm.cost_models.py_wake_wrapper import (
    PyWakeAEPCostModelComponentAdditionalTurbines,
    PyWakeAEPCostModelComponent,
)
from topfarm.easy_drivers import EasyScipyOptimizeDriver
from topfarm.plotting import NoPlot
from topfarm.tests import npt

from py_wake.literature.gaussian_models import Bastankhah_PorteAgel_2014
from py_wake.utils.gradients import autograd
from py_wake.validation.lillgrund import wt_x, wt_y, LillgrundSite, SWT2p3_93_65


def test_PyWakeAEPCostModelComponentAdditionalTurbines():
    x2 = np.array([363089.20620581, 362841.19815026])
    y2 = np.array([6154000, 6153854.5244973])
    wind_turbines = SWT2p3_93_65()
    x = wt_x[:4]
    y = wt_y[:4]
    n_wt = len(x)
    site = LillgrundSite()
    wf_model = Bastankhah_PorteAgel_2014(site, wind_turbines, k=0.0324555)
    constraint_comp = XYBoundaryConstraint(np.asarray([x, y]).T)
    cost_comp = PyWakeAEPCostModelComponentAdditionalTurbines(
        windFarmModel=wf_model,
        n_wt=n_wt,
        add_wt_x=x2,
        add_wt_y=y2,
        grad_method=autograd,
    )
    plot_comp = NoPlot()
    problem = TopFarmProblem(
        design_vars={"x": x, "y": y},
        constraints=[
            constraint_comp,
            SpacingConstraint(min_spacing=wind_turbines.diameter() * 2),
        ],
        cost_comp=cost_comp,
        driver=EasyScipyOptimizeDriver(optimizer="SLSQP", maxiter=5),
        plot_comp=plot_comp,
    )

    cost, _, _ = problem.optimize(disp=True)
    npt.assert_almost_equal(cost, -3681.6965308038966, decimal=1)


def _chunk_test_component(additional_turbines, windFarmModel=None, **chunks):
    """Small AEP component (4 turbines, 12 wind directions, 3 wind speeds) for the wd_chunks tests"""
    windFarmModel = windFarmModel or Bastankhah_PorteAgel_2014(LillgrundSite(), SWT2p3_93_65(), k=0.0324555)
    kwargs = dict(windFarmModel=windFarmModel, n_wt=4,
                  wd=np.arange(0, 360, 30), ws=[6, 9, 12], **chunks)
    if additional_turbines:
        return PyWakeAEPCostModelComponentAdditionalTurbines(
            add_wt_x=[363089.20620581, 362841.19815026], add_wt_y=[6154000, 6153854.5244973], **kwargs)
    return PyWakeAEPCostModelComponent(**kwargs)


_chunk_test_inputs = {'x': np.asarray(wt_x[:4]), 'y': np.asarray(wt_y[:4])}


@pytest.mark.parametrize('additional_turbines', [False, True])
@pytest.mark.parametrize('wd_chunks', [None, 5])
def test_wd_chunks_reach_pywake(additional_turbines, wd_chunks, monkeypatch):
    # The AEP goes through calc_wt_interaction and the gradient through aep_gradients. Record
    # the wd_chunks of the first call to each, which is the one made by the component.
    wfm = Bastankhah_PorteAgel_2014(LillgrundSite(), SWT2p3_93_65(), k=0.0324555)
    received = {}
    for name in ['calc_wt_interaction', 'aep_gradients']:
        def record(*args, _name=name, _method=getattr(wfm, name), **kwargs):
            received.setdefault(_name, kwargs.get('wd_chunks'))
            return _method(*args, **kwargs)
        monkeypatch.setattr(wfm, name, record)

    comp = _chunk_test_component(additional_turbines, wfm, wd_chunks=wd_chunks)
    comp.cost_function(**_chunk_test_inputs)
    comp.cost_gradient_function(**_chunk_test_inputs)
    assert received == {'calc_wt_interaction': wd_chunks, 'aep_gradients': wd_chunks}


@pytest.mark.parametrize('additional_turbines', [False, True])
@pytest.mark.parametrize('wd_chunks', [5, 12])
def test_chunked_aep_and_gradients_match_unchunked(additional_turbines, wd_chunks):
    # 12 wind directions in 5 chunks are uneven, in 12 chunks one direction each, where
    # PyWake must keep the probability weights of the full wind rose. Bastankhah_PorteAgel_2014
    # is a PropagateDownwind model, which evaluates each flow case in a single pass, so
    # the AEP must be identical; iterative models would only agree within their tolerance.
    baseline = _chunk_test_component(additional_turbines)
    chunked = _chunk_test_component(additional_turbines, wd_chunks=wd_chunks)
    np.testing.assert_equal(chunked.cost_function(**_chunk_test_inputs), baseline.cost_function(**_chunk_test_inputs))
    np.testing.assert_allclose(
        chunked.cost_gradient_function(**_chunk_test_inputs), baseline.cost_gradient_function(**_chunk_test_inputs),
        rtol=1e-12, atol=1e-12,
    )


design_vars = {
    "x": np.array([0, 1]),
    "y": np.array([0, 1]),
    "z": np.array([10, 10]),
    "type": np.array([0, 0]),
}
UNHANDLED_PYWAKE_ERROR_MSG = "Unhandeled PyWake error"


class DummyWindTurbines:
    def hub_height(self):
        return 10


class DummyWindFarmModel:
    def __init__(self, mode="normal"):
        # mode: "normal", "raise_same", "raise_other"
        self.mode = mode
        self.windTurbines = DummyWindTurbines()

    def aep(self, x, y, h, type, wd, ws, n_cpu):
        if self.mode == "raise_same":
            raise ValueError("Error: turbines are at the same position")
        elif self.mode == "raise_other":
            raise ValueError(UNHANDLED_PYWAKE_ERROR_MSG)
        else:
            return 100

    # Minimal dummy implementations for gradients, not used in these tests
    def aep_gradients(self, gradient_method, wrt_arg, n_cpu, **kwargs):
        return np.array([[1, 1]])

    def __call__(self, *args, **kwargs):
        return self.aep(*args, **kwargs)


def test_aep_returns_correct_value():
    dummy_model = DummyWindFarmModel(mode="normal")
    comp = PyWakeAEPCostModelComponent(
        windFarmModel=dummy_model, n_wt=2, wd=[0], ws=[10]
    )
    # Call the cost_function defined internally
    result = comp.cost_function(**design_vars)
    assert result == 100


def test_aep_handles_same_position_error():
    dummy_model = DummyWindFarmModel(mode="raise_same")
    comp = PyWakeAEPCostModelComponent(
        windFarmModel=dummy_model, n_wt=2, wd=[0], ws=[10]
    )
    result = comp.cost_function(**design_vars)
    assert result == 0


def test_py_wake_wrapper_brings_up_failed_pywake_aep_call():
    dummy_model = DummyWindFarmModel(mode="raise_other")
    comp = PyWakeAEPCostModelComponent(
        windFarmModel=dummy_model, n_wt=2, wd=[0], ws=[10]
    )
    with pytest.raises(ValueError) as excinfo:
        comp.cost_function(**design_vars)
    # Verify that the exception message is augmented with the specific error string
    assert UNHANDLED_PYWAKE_ERROR_MSG in str(excinfo.value)


def test_additional_turbines_aep_handles_same_position_error():
    dummy_model = DummyWindFarmModel(mode="raise_same")
    comp = PyWakeAEPCostModelComponentAdditionalTurbines(
        windFarmModel=dummy_model,
        n_wt=2,
        add_wt_x=[0],
        add_wt_y=[0],
        grad_method=autograd,
    )
    result = comp.cost_function(**design_vars)
    assert result == 0


def test_additional_turbines_py_wake_wrapper_brings_up_failed_pywake_aep_call():
    dummy_model = DummyWindFarmModel(mode="raise_other")
    comp = PyWakeAEPCostModelComponentAdditionalTurbines(
        windFarmModel=dummy_model,
        n_wt=2,
        add_wt_x=[0],
        add_wt_y=[0],
        grad_method=autograd,
    )
    with pytest.raises(ValueError) as excinfo:
        comp.cost_function(**design_vars)
    assert UNHANDLED_PYWAKE_ERROR_MSG in str(excinfo.value)


def test_aep4smart_start_map_is_for_the_type_to_place(monkeypatch):
    """Each AEP map that guides smart start is computed for the type of the turbine to place, at its hub height"""
    from py_wake.deficit_models.noj import NOJ
    from py_wake.site._site import UniformSite
    from py_wake.wind_farm_models.wind_farm_model import SimulationResult
    from py_wake.wind_turbines import WindTurbines
    from py_wake.wind_turbines.power_ct_functions import CubePowerSimpleCt

    wts = WindTurbines(names=['T1', 'T2', 'T3'], diameters=[60, 80, 100], hub_heights=[110, 130, 150],
                       powerCtFunctions=[CubePowerSimpleCt(power_rated=200 * d ** 2, power_unit='W') for d in (60, 80, 100)])
    wfm = NOJ(UniformSite([1], .1), wts)
    maps = []
    aep_map = SimulationResult.aep_map

    def recording_aep_map(self, grid=None, type=0, **kwargs):
        maps.append((int(np.atleast_1d(type)[0]), float(np.unique(grid.h)[0])))
        return aep_map(self, grid, type=type, **kwargs)
    monkeypatch.setattr(SimulationResult, 'aep_map', recording_aep_map)
    X, Y = np.array([0., 500.]), np.array([0., 0.])

    # predefined types, one per turbine in placement order
    types = [2, 2, 1, 0]
    aep4smart_start = PyWakeAEPCostModelComponent(wfm, n_wt=4).get_aep4smart_start(type=types, wd=[270], ws=[10])
    for i in range(len(types)):
        aep4smart_start(X, Y, 1000. * np.arange(1, i + 1), np.zeros(i))
    assert maps == [(t, wts.hub_height(t)) for t in types]

    # smart start choosing the type: a map for each candidate type
    maps.clear()
    aep4smart_start = PyWakeAEPCostModelComponent(wfm, n_wt=4).get_aep4smart_start(wd=[270], ws=[10])
    for t in range(3):
        aep4smart_start(X, Y, [], [], t, [])
    assert maps == [(t, wts.hub_height(t)) for t in range(3)]
