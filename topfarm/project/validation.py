"""validate_config: one pass over a config that finds every problem and fills in every default."""

import numpy as np

from .constraints import BOUNDARIES, CONSTRAINTS, check_constraint_rules, check_constraint_values
from .models import ALL_DESIGN_VARIABLES, METHODS, OBJECTIVES, terms
from .optimizers import DEFAULT_OPTIMIZER, OPTIMIZERS, available
from .schema import Field, Issue, as_numbers, check_section, check_value, suggest

SECTIONS = ("design_variables", "objective", "model", "constraints", "optimizer", "problem", "seed")

DESIGN_VARIABLES = {
    "x": "Turbine x positions in metres.",
    "y": "Turbine y positions in metres.",
    "z": "Hub heights in metres.",
    "type": "Turbine type of each turbine, as an index into the wind turbines.",
    "yaw": "Yaw misalignment of each turbine in degrees.",
}
DESIGN_VARIABLE_FIELDS = (
    Field("initial", "numbers", "Starting value of each turbine.", required=True),
    Field("lower", "number_or_numbers", "Lower bound: one number, or one per turbine."),
    Field("upper", "number_or_numbers", "Upper bound: one number, or one per turbine."),
)
TERM_NAME = Field("name", "choice", "Objective name.", required=True, choices=tuple(OBJECTIVES))
TERM_FIELDS = {
    "weighted_sum": (TERM_NAME, Field("weight", "positive", "Weight of this term in the sum.", default=1.0),
                     Field("scale", "positive", "Divide this term by scale before weighting. With normalize, "
                           "a missing scale becomes the term's size at the initial layout.")),
    "epsilon_constraint": (TERM_NAME, Field(
        "epsilon", "number", "The bound this term must meet: a minimum when it is maximized, a maximum "
        "when it is minimized. Leave it out of the first term, which is the one optimized.")),
}
METHOD = Field("method", "choice", "How the terms are combined.", required=True, choices=METHODS)
TERMS = Field("terms", "list", "The objectives, as dicts with a 'name'.", required=True)
OBJECTIVE_FIELDS = {
    "weighted_sum": (METHOD, TERMS, Field("normalize", "boolean", "Give each term without a scale the scale of "
                                          "its size at the initial layout, so terms of different size weigh "
                                          "alike. The scales are then stored in the config.", default=False)),
    "epsilon_constraint": (METHOD, TERMS),
}
OPTIMIZER_FIELDS = (
    Field("name", "choice", "Optimizer name.", default=DEFAULT_OPTIMIZER, choices=tuple(OPTIMIZERS)),
    Field("options", "dict", "Options of that optimizer.", default={}),
)
PROBLEM_FIELDS = (
    Field("expected_cost", "positive", "Scales the objective: the optimizer works with the objective divided by "
          "it. If a run stops while the layout still looks improvable, try a smaller value.", default=1.0),
)
SEED = Field("seed", "integer", "Random seed below 2**32, for optimizers and studies that draw random numbers.")
SEED_LIMIT = 2**32


def validate_config(config):
    """Check a config in one pass.

    Returns (issues, canonical). `issues` lists every error and warning, each with a fix.
    `canonical` is the config with all seven sections and every default filled in; it is
    only meaningful when no issue is an error.
    """
    if not isinstance(config, dict):
        return [Issue("", f"The config must be a dict, got {type(config).__name__}.")], {}
    issues = [Issue(key, "unknown section.", suggest(key, SECTIONS)) for key in config if key not in SECTIONS]
    design_issues, design = check_design_variables(config.get("design_variables"))
    objective_issues, objective = check_objective(config.get("objective"))
    model_issues, model = check_model(config.get("model"), objective, None if design_issues else design)
    constraint_issues, constraints = check_constraints(config.get("constraints"))
    optimizer_issues, optimizer = check_optimizer(config.get("optimizer"))
    problem_issues, problem = check_section(PROBLEM_FIELDS, config.get("problem"), "problem")
    seed = config.get("seed")
    seed_problem = None if seed is None else check_value(SEED, seed)
    if seed is not None and not seed_problem and seed >= SEED_LIMIT:
        seed_problem = (f"must be below 2**32, got {seed}.", "Use a smaller seed.")
    issues += design_issues + objective_issues + model_issues + constraint_issues + optimizer_issues
    issues += problem_issues + ([Issue("seed", *seed_problem)] if seed_problem else [])
    canonical = {"design_variables": design, "objective": objective, "model": model,
                 "constraints": constraints, "optimizer": optimizer, "problem": problem, "seed": seed}
    if not errors(issues):
        issues += check_combination(canonical)
    if not errors(issues):
        issues += check_warnings(canonical)
    return issues, canonical


def errors(issues):
    return [issue for issue in issues if issue.level == "error"]


def check_design_variables(values):
    path = "design_variables"
    if not isinstance(values, dict):
        return [Issue(path, "is required, as a dict with x and y.",
                      "e.g. {'x': {'initial': [0, 500]}, 'y': {'initial': [0, 0]}}")], {}
    issues = [Issue(f"{path}.{name}", "unknown design variable.", suggest(name, DESIGN_VARIABLES))
              for name in values if name not in DESIGN_VARIABLES]
    issues += [Issue(f"{path}.{name}", "is required.", "Give {'initial': [...]} with one value per turbine.")
               for name in ("x", "y") if name not in values]
    design = {}
    for name in ALL_DESIGN_VARIABLES:
        if name in values:
            section_issues, design[name] = check_section(DESIGN_VARIABLE_FIELDS, values[name], f"{path}.{name}")
            issues += section_issues
    if not issues:
        issues += _check_design_values(design)
    return issues, design


def _check_design_values(design):
    issues = []
    n_wt = len(design["x"]["initial"])
    for name, spec in design.items():
        path = f"design_variables.{name}"
        initial = np.asarray(spec["initial"], dtype=float)
        if len(initial) != n_wt:
            issues.append(Issue(f"{path}.initial", f"has {len(initial)} values but x has {n_wt}.",
                                "Give one value per turbine."))
            continue
        if name == "type" and not np.all(initial == np.round(initial)):
            issues.append(Issue(f"{path}.initial", "must be whole numbers.", "Use turbine type indices."))
        if spec["lower"] is None and spec["upper"] is None:
            if name == "type":
                issues.append(Issue(path, "needs lower and upper: the range of turbine type indices.",
                                    "e.g. 'lower': 0, 'upper': 1"))
            continue
        if spec["lower"] is None or spec["upper"] is None:
            issues.append(Issue(path, "has only one bound.", "Give both lower and upper, or neither."))
            continue
        wrong_length = [key for key in ("lower", "upper")
                        if as_numbers(spec[key]) is not None and len(spec[key]) != n_wt]
        for key in wrong_length:
            issues.append(Issue(f"{path}.{key}", f"has {len(spec[key])} values for {n_wt} turbines.",
                                "Give one number, or one per turbine."))
        if wrong_length:
            continue
        lower, upper = np.asarray(spec["lower"], dtype=float), np.asarray(spec["upper"], dtype=float)
        if np.any(lower >= upper):
            issues.append(Issue(path, "has lower >= upper.", "Make lower smaller than upper."))
        elif np.any(initial < lower) or np.any(initial > upper):
            issues.append(Issue(f"{path}.initial", "is outside the bounds.", "Move it between lower and upper."))
    return issues


def check_objective(value):
    """Returns (issues, objective); the objective is None when it has errors."""
    if isinstance(value, str):
        if value not in OBJECTIVES:
            return [Issue("objective", f"'{value}' is not an objective.", suggest(value, OBJECTIVES))], None
        return [], value
    if not isinstance(value, dict):
        return [Issue("objective", "is required: an objective name, or a dict with method and terms.",
                      f"Use one of: {', '.join(OBJECTIVES)}.")], None
    method = value.get("method")
    if method not in METHODS:
        return [Issue("objective.method", f"must be one of {', '.join(METHODS)}.")], None
    issues, objective = check_section(OBJECTIVE_FIELDS[method], value, "objective")
    raw_terms = objective["terms"] if isinstance(objective["terms"], (list, tuple)) else []
    objective["terms"] = []
    for index, term in enumerate(raw_terms):
        term_issues, canonical_term = check_section(TERM_FIELDS[method], term, f"objective.terms[{index}]")
        issues += term_issues
        objective["terms"].append(canonical_term)
    if not issues:
        issues += _check_terms(method, objective["terms"])
    return issues, None if issues else objective


def _check_terms(method, objective_terms):
    issues = []
    names = [term["name"] for term in objective_terms]
    if len(names) < 2:
        issues.append(Issue("objective.terms", "needs at least two terms.", "For one objective give its name."))
    if len(set(names)) != len(names):
        issues.append(Issue("objective.terms", "names an objective twice.", "Give each objective once."))
    if "aep_load" in names:
        issues.append(Issue("objective.terms", "cannot include aep_load: its load limits only work alone.",
                            "Use 'aep_load' as the whole objective."))
    if method == "epsilon_constraint":
        for index, term in enumerate(objective_terms):
            if index == 0 and term["epsilon"] is not None:
                issues.append(Issue("objective.terms[0].epsilon", "is not used: the first term is optimized.",
                                    "Remove it."))
            if index > 0 and term["epsilon"] is None:
                issues.append(Issue(f"objective.terms[{index}].epsilon", "is required.",
                                    "Give the bound this term must meet."))
    return issues


def check_model(value, objective, design):
    """The model keys are the ones the objective's models read. design is None when it has errors."""
    if objective is None:
        return [], dict(value) if isinstance(value, dict) else {}
    names = [term["name"] for term in terms(objective)]
    fields = {}
    for name in names:
        for field in OBJECTIVES[name].fields:
            fields.setdefault(field.name, field)
    issues, model = check_section(tuple(fields.values()), value, "model")
    if issues or design is None:
        return issues, model
    for name in names:
        if OBJECTIVES[name].check:
            issues += OBJECTIVES[name].check(model, design)
    for variable in design:
        if not any(variable in OBJECTIVES[name].reads for name in names):
            issues.append(Issue(f"design_variables.{variable}", f"is not used by objective {' / '.join(names)}.",
                                "Remove it."))
    return issues, model


def check_constraints(value):
    if value is None:
        return [], {}
    if not isinstance(value, dict):
        return [Issue("constraints", "must be a dict of constraint name -> settings.")], {}
    issues, constraints = [], {}
    for name, settings in value.items():
        if name not in CONSTRAINTS:
            issues.append(Issue(f"constraints.{name}", "unknown constraint.", suggest(name, CONSTRAINTS)))
            continue
        section_issues, constraints[name] = check_section(CONSTRAINTS[name].fields, settings, f"constraints.{name}")
        issues += section_issues
    if not issues:
        issues += check_constraint_values(constraints)
    return issues, constraints


def check_optimizer(value):
    issues, optimizer = check_section(OPTIMIZER_FIELDS, value, "optimizer")
    if issues:
        return issues, optimizer
    name = optimizer["name"]
    issues, optimizer["options"] = check_section(OPTIMIZERS[name].fields, optimizer["options"], "optimizer.options")
    if not available(name):
        issues.append(Issue("optimizer.name", f"{name} needs pyoptsparse, which is not installed.",
                            "Install pyoptsparse or use SLSQP."))
    return issues, optimizer


def check_combination(config):
    """Rules that span sections; they run only on an otherwise valid config."""
    design, objective, constraints = config["design_variables"], config["objective"], config["constraints"]
    name = config["optimizer"]["name"]
    optimizer = OPTIMIZERS[name]
    issues = check_constraint_rules(constraints, design)
    method = objective["method"] if isinstance(objective, dict) else None
    has_constraints = bool(constraints) or method == "epsilon_constraint" or objective == "aep_load"
    if optimizer.constraints == "none" and has_constraints:
        issues.append(Issue("optimizer.name", f"{name} ignores constraints.",
                            "Use SLSQP or COBYLA, or remove the constraints."))
    if method == "epsilon_constraint" and optimizer.constraints != "native":
        issues.append(Issue("optimizer.name", f"{name} cannot keep the epsilon bounds.",
                            "Use SLSQP, COBYLA, ipopt or snopt."))
    if optimizer.constraints == "aggregated":
        boundaries = [key for key in constraints if key in BOUNDARIES]
        spacing = constraints.get("spacing")
        if (not spacing or len(boundaries) != 1 or len(constraints) != 2 or
                as_numbers(spacing["min_spacing"]) is not None):
            issues.append(Issue("constraints", "sgd needs exactly a spacing (one number) and one boundary.",
                                "Set constraints to spacing plus one of " + ", ".join(BOUNDARIES) + "."))
        if constraints.get("xy_boundary", {}).get("exclusion_zones"):
            issues.append(Issue("constraints.xy_boundary.exclusion_zones", "cannot be used with sgd.", "Use SLSQP."))
        # The SGD driver never applies design-variable bounds, and it only follows its first constraint.
        for variable, spec in design.items():
            if variable not in ("x", "y"):
                issues.append(Issue(f"design_variables.{variable}", "sgd can only move x and y.",
                                    "Remove it, or use SLSQP."))
            elif spec["lower"] is not None:
                issues.append(Issue(f"design_variables.{variable}", "sgd ignores lower and upper.",
                                    "Remove the bounds; the boundary constraint keeps the turbines inside."))
        if objective == "aep_load":
            issues.append(Issue("optimizer.name", "sgd cannot keep the aep_load limits.", "Use SLSQP."))
    if objective == "aep_load" and optimizer.constraints == "penalty" and np.ndim(config["model"]["max_loads"]) > 1:
        issues.append(Issue("model.max_loads", f"is a matrix, which the {name} penalty cannot compare.",
                            "Use SLSQP, COBYLA, ipopt or snopt, or a flat list of load limits."))
    if "type" in design and not optimizer.integers:
        issues.append(Issue("design_variables.type", f"{name} cannot optimize integer turbine types.",
                            "Use ga or random_search."))
    if name == "ga":
        for variable in config["optimizer"]["options"]["bits"]:
            if variable == "type":
                issues.append(Issue("optimizer.options.bits.type", "would make the turbine type continuous.",
                                    "Remove it: ga keeps variables without bits as integers."))
            elif variable not in design:
                issues.append(Issue(f"optimizer.options.bits.{variable}", "is not a design variable.",
                                    suggest(variable, design)))
    if name == "random_search":
        for variable in design:
            if variable in ("z", "yaw"):
                issues.append(Issue(f"design_variables.{variable}", "random_search only moves x, y and type.",
                                    "Remove it, or use ga."))
        changes_types = config["optimizer"]["options"]["randomizer"] == "type_and_position"
        if changes_types != ("type" in design):
            issues.append(Issue("optimizer.options.randomizer",
                                "'type_and_position' goes together with a type design variable.",
                                "Use it exactly when design_variables has type."))
    if optimizer.needs_bounds:
        # xy_boundary and circle_boundary also set the x and y bounds; multi_wf_boundary does not.
        bounded_by_boundary = "xy_boundary" in constraints or "circle_boundary" in constraints
        for variable, spec in design.items():
            if spec["lower"] is None and not (variable in ("x", "y") and bounded_by_boundary):
                issues.append(Issue(f"design_variables.{variable}", f"needs lower and upper for {name}, "
                                    "which searches between the bounds.",
                                    "Add bounds, or an xy_boundary or circle_boundary constraint."))
    return issues


# Above this many layouts a full-factorial DOE run is unlikely to finish.
FULL_FACTORIAL_WARNING = 100_000


def check_warnings(config):
    """Settings that are valid but probably not what was meant."""
    design, constraints, optimizer = config["design_variables"], config["constraints"], config["optimizer"]
    names = [term["name"] for term in terms(config["objective"])]
    issues = []
    if config["seed"] is not None and not OPTIMIZERS[optimizer["name"]].random:
        random_names = ", ".join(name for name, spec in OPTIMIZERS.items() if spec.random)
        issues.append(Issue("seed", f"has no effect on {optimizer['name']}, which draws no random numbers.",
                            f"Remove it, or use one of {random_names}.", level="warning"))
    unbounded = design["x"]["lower"] is None or design["y"]["lower"] is None
    if unbounded and not any(key in BOUNDARIES for key in constraints) and set(names) & {"aep", "npv", "irr"}:
        issues.append(Issue("constraints", "has no boundary and x or y has no bounds, so the turbines can move "
                            "apart without limit to escape each other's wakes.",
                            "Add a boundary constraint, or bounds on x and y.", level="warning"))
    if optimizer["name"] == "doe_full_factorial":
        layouts = optimizer["options"]["levels"] ** sum(len(spec["initial"]) for spec in design.values())
        if layouts > FULL_FACTORIAL_WARNING:
            issues.append(Issue("optimizer.options.levels", f"makes a grid of {layouts:,} layouts.",
                                "Use fewer levels, or doe_lhs.", level="warning"))
    return issues
