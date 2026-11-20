"""The objective table: each objective name maps to the one model that computes it."""

from dataclasses import dataclass
from typing import Callable

from . import basic, network, pywake

ALL_DESIGN_VARIABLES = ("x", "y", "z", "type", "yaw")


@dataclass(frozen=True)
class Objective:
    help: str
    fields: tuple                # the model keys this objective reads
    build: Callable              # build(model, design, n_wt) -> TopFarm cost component
    direction: object            # "maximize", "minimize", or a function of the model config
    reads: tuple = ("x", "y")    # design variables the model uses
    check: Callable = None       # extra rules: check(model, design) -> list of Issue


OBJECTIVES = {
    "aep": Objective("Annual energy production in GWh, from a PyWake wind-farm model.",
                     pywake.WIND_FIELDS, pywake.build_aep, "maximize", ALL_DESIGN_VARIABLES,
                     pywake.check_wind_inputs),
    "npv": Objective("Net present value of the AEP income minus capex and discounted opex.",
                     pywake.NPV_FIELDS, pywake.build_npv, "maximize", ALL_DESIGN_VARIABLES,
                     pywake.check_finance_inputs),
    "irr": Objective("Internal rate of return of the AEP income against capex and opex.",
                     pywake.IRR_FIELDS, pywake.build_irr, "maximize", ALL_DESIGN_VARIABLES,
                     pywake.check_finance_inputs),
    "network_cost": Objective("Cost of the cable network that connects the turbines (OptiWindNet).",
                              network.NETWORK_FIELDS, network.build_network_cost, "minimize",
                              check=network.check_buffer),
    "aep_load": Objective("AEP from your function, with each load kept under its limit.",
                          basic.AEP_LOAD_FIELDS, basic.build_aep_load, "maximize", ALL_DESIGN_VARIABLES,
                          basic.check_aep_load),
    "custom": Objective("Your own Python function or ready-made cost component.",
                        basic.CUSTOM_FIELDS, basic.build_custom, basic.custom_direction, ALL_DESIGN_VARIABLES,
                        basic.check_custom),
    "quadratic": Objective("Test problem: squared distance of each turbine from its optimal_state.",
                           basic.QUADRATIC_FIELDS, basic.build_quadratic, "minimize",
                           check=basic.check_quadratic),
}
METHODS = ("weighted_sum", "epsilon_constraint")


def terms(objective):
    """The objective's terms as a list of dicts with at least 'name'."""
    return [{"name": objective}] if isinstance(objective, str) else objective["terms"]


def term_direction(name, model):
    direction = OBJECTIVES[name].direction
    return direction if isinstance(direction, str) else direction(model)


def objective_direction(objective, model):
    """A weighted sum is maximized only when all its terms are; epsilon follows its first term."""
    directions = [term_direction(term["name"], model) for term in terms(objective)]
    if isinstance(objective, dict) and objective["method"] == "weighted_sum":
        return "maximize" if all(d == "maximize" for d in directions) else "minimize"
    return directions[0]


def build_cost_component(objective, model, design, n_wt):
    """Return the component (or group) whose `cost` output TopFarm minimizes."""
    from .multi_objective import EpsilonConstraintGroup, WeightedSumGroup  # imports openmdao, so only here

    if isinstance(objective, str):
        return OBJECTIVES[objective].build(model, design, n_wt)
    components = {term["name"]: OBJECTIVES[term["name"]].build(model, design, n_wt)
                  for term in objective["terms"]}
    if objective["method"] == "weighted_sum":
        weights = [term["weight"] for term in objective["terms"]]
        # A missing scale is 1 here; with normalize, project.py fills it in after the build.
        scales = [term["scale"] or 1.0 for term in objective["terms"]]
        return WeightedSumGroup(components, weights, scales)
    epsilons = {term["name"]: term.get("epsilon") for term in objective["terms"]}
    directions = {name: term_direction(name, model) for name in components}
    return EpsilonConstraintGroup(components, epsilons, directions)
