"""The project API must give exactly what the same problem built by hand with legacy TopFarm gives."""

import numpy as np
import numpy.testing as npt

from topfarm import TopFarmProblem
from topfarm.constraint_components.boundary import CircleBoundaryConstraint, XYBoundaryConstraint
from topfarm.constraint_components.spacing import SpacingConstraint
from topfarm.cost_models.cost_model_wrappers import CostModelComponent
from topfarm.cost_models.dummy import DummyCost
from topfarm.easy_drivers import EasyScipyOptimizeDriver
from topfarm.project import TopFarmProject
from topfarm.project.presets import load_preset


def test_quadratic_preset_matches_a_hand_built_problem():
    config = load_preset("quadratic_basic")
    design = config["design_variables"]
    legacy = TopFarmProblem(
        design_vars={"x": np.array(design["x"]["initial"]), "y": np.array(design["y"]["initial"])},
        cost_comp=DummyCost(np.array(config["model"]["optimal_state"])),
        constraints=[SpacingConstraint(50.0),
                     XYBoundaryConstraint(np.array(config["constraints"]["xy_boundary"]["vertices"]))],
        driver=EasyScipyOptimizeDriver(maxiter=200, disp=False),
    )
    cost, state, _ = legacy.optimize()
    result = TopFarmProject(config).optimize()
    assert result.value == cost
    npt.assert_array_equal(result.state["x"], state["x"])
    npt.assert_array_equal(result.state["y"], state["y"])


def test_aep_preset_matches_a_hand_built_problem():
    from py_wake.deficit_models import IEA37SimpleBastankhahGaussianDeficit
    from py_wake.examples.data.iea37 import IEA37_WindTurbines, IEA37Site
    from py_wake.wind_farm_models import PropagateDownwind

    config = load_preset("aep_layout_basic")
    config["optimizer"] = {"name": "SLSQP", "options": {"maxiter": 5}}
    config["model"]["gradients"] = "finite_difference"  # as the hand-built component below
    wd = np.array(config["model"]["wd"])
    wfm = PropagateDownwind(IEA37Site(9), IEA37_WindTurbines(), IEA37SimpleBastankhahGaussianDeficit())
    legacy = TopFarmProblem(
        design_vars={"x": np.array(config["design_variables"]["x"]["initial"]),
                     "y": np.array(config["design_variables"]["y"]["initial"])},
        cost_comp=CostModelComponent(["x", "y"], 9, lambda x, y: float(wfm(x, y, wd=wd).aep().sum()),
                                     output_keys=[("AEP", 0.0)], maximize=True),
        constraints=[CircleBoundaryConstraint([0.0, 0.0], 900.0), SpacingConstraint(260.0)],
        driver=EasyScipyOptimizeDriver(maxiter=5, disp=False),
    )
    cost, state, _ = legacy.optimize()
    result = TopFarmProject(config).optimize()
    assert result.value == -cost
    npt.assert_array_equal(result.state["x"], state["x"])
