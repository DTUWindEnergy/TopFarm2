"""Objectives that need no wind model: quadratic test problem, custom Python models, AEP with loads."""

import copy

import numpy as np

from ..schema import Field, Issue, as_points

INPUT_KEYS = Field("input_keys", "list", "Design variables passed to the function. Default: all of them.")

QUADRATIC_FIELDS = (
    Field("optimal_state", "points", "The target [x, y] of each turbine; the cost is the squared distance.",
          required=True),
)
CUSTOM_FIELDS = (
    Field("cost_function", "callable", "f(x, y, ...) -> objective value, called with the input_keys. If it "
          "draws random numbers, use its own np.random.default_rng(), so other runs stay reproducible."),
    Field("gradient_function", "callable", "Optional: returns the derivative for each input key, in order."),
    Field("component", "object", "A ready TopFarm/OpenMDAO cost component, instead of cost_function."),
    INPUT_KEYS,
    Field("maximize", "boolean", "Maximize instead of minimize. A ready component's own setting is used "
          "when this is not given."),
)
AEP_LOAD_FIELDS = (
    Field("aep_load_function", "callable", "f(x, y, ...) -> (aep, loads), called with the input_keys.",
          required=True),
    Field("max_loads", "list", "Upper limit for each value in loads.", required=True),
    Field("aep_load_gradient", "callable", "Optional: returns (d_aep, d_loads) with respect to the one "
          "variable in input_keys."),
    INPUT_KEYS,
)


def check_quadratic(model, design):
    points = as_points(model["optimal_state"])
    n_wt = len(design["x"]["initial"]) if "x" in design else None
    if points is not None and n_wt is not None and len(points) != n_wt:
        return [Issue("model.optimal_state", f"has {len(points)} points for {n_wt} turbines.",
                      "Give one [x, y] per turbine.")]
    return []


def _check_input_keys(model, design):
    keys = model["input_keys"]
    if keys is None:
        return []
    return [Issue("model.input_keys", f"'{key}' is not a design variable.", f"Use some of: {', '.join(design)}.")
            for key in keys if key not in design]


def check_custom(model, design):
    has_function = model["cost_function"] is not None
    has_component = model["component"] is not None
    if has_function == has_component:
        return [Issue("model", "needs exactly one of cost_function and component.",
                      "Pass a Python function as cost_function, or a ready component.")]
    issues = _check_input_keys(model, design)
    if has_component:
        for key in ("gradient_function", "input_keys"):
            if model[key] is not None:
                issues.append(Issue(f"model.{key}", "only applies to cost_function.", "Remove it."))
        factor = getattr(model["component"], "cost_factor", None)
        if factor is not None and model["maximize"] is not None and (factor < 0) != model["maximize"]:
            issues.append(Issue("model.maximize", "disagrees with the component's own maximize setting.",
                                "Remove model.maximize."))
    return issues


def check_aep_load(model, design):
    issues = _check_input_keys(model, design)
    keys = model["input_keys"] or list(design)
    if model["aep_load_gradient"] is not None and len(keys) != 1:
        # AEPMaxLoadCostModelComponent passes the gradient on for its first input key only.
        issues.append(Issue("model.aep_load_gradient", f"works with one input key, but there are {len(keys)}.",
                            "Set model.input_keys to the one variable the gradient is for, or remove it."))
    return issues


def custom_direction(model):
    factor = getattr(model["component"], "cost_factor", None)
    if model["maximize"] is None and factor is not None:
        return "maximize" if factor < 0 else "minimize"
    return "maximize" if model["maximize"] else "minimize"


def full_evaluations(component):
    """Make a CostModelComponent compute every layout.

    By default it skips layouts whose constraint violation is above 1e5 and keeps its previous
    outputs, so a strongly infeasible layout would be reported with another layout's objective.
    """
    if hasattr(component, "use_constraint_violation"):
        component.use_constraint_violation = False
    return component


def build_quadratic(model, design, n_wt):
    from topfarm.cost_models.dummy import DummyCost

    return full_evaluations(DummyCost(np.asarray(model["optimal_state"], dtype=float)))


def build_custom(model, design, n_wt):
    from topfarm.cost_models.cost_model_wrappers import CostModelComponent

    if model["component"] is not None:
        # A component can live in one problem only, so each project gets its own copy.
        return full_evaluations(copy.deepcopy(model["component"]))
    return full_evaluations(CostModelComponent(
        input_keys=list(model["input_keys"] or design),
        n_wt=n_wt,
        cost_function=model["cost_function"],
        cost_gradient_function=model["gradient_function"],
        output_keys=[("value", 0.0)],
        maximize=bool(model["maximize"]),
    ))


def build_aep_load(model, design, n_wt):
    from topfarm.cost_models.cost_model_wrappers import AEPMaxLoadCostModelComponent

    return full_evaluations(AEPMaxLoadCostModelComponent(
        input_keys=list(model["input_keys"] or design),
        n_wt=n_wt,
        aep_load_function=model["aep_load_function"],
        max_loads=np.asarray(model["max_loads"], dtype=float),
        aep_load_gradient=model["aep_load_gradient"],
        output_keys=[("AEP", 0.0), ("loads", np.zeros(np.shape(model["max_loads"])))],
    ))
