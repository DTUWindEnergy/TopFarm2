"""Build the legacy TopFarmProblem from a canonical config (see validation.validate_config)."""

import threading

import numpy as np

from .constraints import build_constraints
from .models import build_cost_component
from .optimizers import OPTIMIZERS, build_driver

# TopFarmProblem.setup() turns warnings into errors inside warnings.catch_warnings(), which
# changes process-wide state. Two threads building at once could leave that switch on.
SETUP_LOCK = threading.Lock()


def design_vars_for_topfarm(design):
    """TopFarm's form: a plain array, or (initial, lower, upper) when bounded."""
    result = {}
    for name, spec in design.items():
        initial = np.asarray(spec["initial"], dtype=float)
        if spec["lower"] is None:
            result[name] = initial
        else:
            lower = np.full(initial.shape, spec["lower"], dtype=float)
            upper = np.full(initial.shape, spec["upper"], dtype=float)
            result[name] = (initial, lower, upper)
    return result


def build_problem(config):
    from topfarm import TopFarmProblem
    from topfarm.plotting import NoPlot

    design = config["design_variables"]
    n_wt = len(design["x"]["initial"])
    optimizer = config["optimizer"]
    aggregate = OPTIMIZERS[optimizer["name"]].constraints == "aggregated"
    with SETUP_LOCK:
        return TopFarmProblem(
            design_vars=design_vars_for_topfarm(design),
            cost_comp=build_cost_component(config["objective"], config["model"], design, n_wt),
            constraints=build_constraints(config["constraints"], n_wt, aggregate),
            driver=build_driver(optimizer, config["seed"]),
            n_wt=n_wt,
            plot_comp=NoPlot(),
            expected_cost=config["problem"]["expected_cost"],
        )
