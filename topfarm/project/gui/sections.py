"""The seven Setup sections. Each builder reads the field tables and returns the section's widgets."""

from functools import partial

import panel as pn

from ..constraints import CONSTRAINTS
from ..models import METHODS, OBJECTIVES
from ..optimizers import DEFAULT_OPTIMIZER, OPTIMIZERS, available
from ..validation import (DESIGN_VARIABLE_FIELDS, DESIGN_VARIABLES, OBJECTIVE_FIELDS, PROBLEM_FIELDS, SEED,
                          TERM_FIELDS)
from .forms import HELP_STYLE, INNER_STYLE, box, text_pane

PYTHON_ONLY_OBJECTIVES = ("custom", "aep_load")  # their models are Python functions
PYTHON_ONLY_OPTIMIZERS = ("openmdao_driver",)  # its driver is a Python object
ONE_OBJECTIVE = "one objective"


def section_dict(config, key):
    """config[key] as a dict, replacing a value of the wrong type (validation reported it)."""
    if not isinstance(config.get(key), dict):
        config[key] = {}
    return config[key]


def design_variables(form):
    design = section_dict(form.config, "design_variables")
    for name in ("x", "y"):  # required, so always shown and never switched off; a file without them gets empty boxes
        design.setdefault(name, {})
    optional = [name for name in DESIGN_VARIABLES if name not in ("x", "y")]
    chooser = form.editor(pn.widgets.CheckButtonGroup(options=optional,
                                                      value=[name for name in optional if name in design]))

    def chosen(event):
        for name in set(event.old) - set(event.new):
            design.pop(name, None)
        for name in set(event.new) - set(event.old):
            design[name] = {}
        form.on_rebuild()

    chooser.param.watch(chosen, "value")
    parts = [text_pane("The values the optimizer changes, one per turbine. x and y are always included; "
                       "add hub height (z), turbine type or yaw with these buttons.", HELP_STYLE), chooser]
    for name in design:
        if name in DESIGN_VARIABLES:
            parts.append(box(pn.pane.HTML(f"<b>{name}</b>"), text_pane(DESIGN_VARIABLES[name], HELP_STYLE),
                             *form.fields(DESIGN_VARIABLE_FIELDS, ("design_variables", name))))
        else:
            parts.append(form.unknown_key(("design_variables",), name))
    return parts


def objective_names(objective):
    """The names of the objective's terms, as far as they are names."""
    if isinstance(objective, dict):
        terms = objective.get("terms") if isinstance(objective.get("terms"), list) else []
        return [term.get("name") for term in terms if isinstance(term, dict) and isinstance(term.get("name"), str)]
    return [objective] if isinstance(objective, str) else []


def objective(form):
    config = form.config
    current = config.get("objective")
    method = current.get("method") if isinstance(current, dict) else ONE_OBJECTIVE
    mode = form.editor(pn.widgets.RadioButtonGroup(options=[ONE_OBJECTIVE, *METHODS],
                                                   value=method if method in METHODS else ONE_OBJECTIVE))

    def switch(event):
        names = objective_names(config.get("objective")) or ["aep"]
        if event.new == ONE_OBJECTIVE:
            config["objective"] = names[0]
        else:  # keep the objectives, combined the new way
            config["objective"] = {"method": event.new, "terms": [{"name": name} for name in names]}
        form.on_rebuild()

    mode.param.watch(switch, "value")
    if method not in METHODS:
        return [mode, *single_objective(form, current)]
    return [mode, *combined_objectives(form, current, method)]


def single_objective(form, current):
    current = current if isinstance(current, str) else ""  # not set, e.g. after a misspelled method
    options = list(OBJECTIVES) if current in OBJECTIVES else [current, *OBJECTIVES]
    select = form.editor(pn.widgets.Select(label="objective", options=options, sizing_mode="stretch_width",
                                           value=current,
                                           disabled_options=list(PYTHON_ONLY_OBJECTIVES)))

    def picked(event):
        form.config["objective"] = event.new
        form.on_rebuild()

    select.param.watch(picked, "value")
    help_text = OBJECTIVES[current].help if current in OBJECTIVES else "Choose an objective."
    if current in PYTHON_ONLY_OBJECTIVES:
        help_text += " Its functions can only be set from Python."
    return [select, text_pane(help_text, HELP_STYLE),
            text_pane(f"Python-only objectives: {', '.join(PYTHON_ONLY_OBJECTIVES)}.", HELP_STYLE)]


def combined_objectives(form, current, method):
    terms = current.get("terms")
    if not isinstance(terms, list):
        terms = current["terms"] = []
    parts = []
    for index, term in enumerate(terms):
        if not isinstance(term, dict):
            parts.append(text_pane(f"Term {index + 1} must be a dict with a name.", HELP_STYLE))
            continue
        cells = [form.field(field, ("objective", "terms", index, field.name), show_help=False)
                 for field in TERM_FIELDS[method]]
        parts.append(pn.Row(*cells, form.button("Remove", partial(terms.pop, index)),
                            sizing_mode="stretch_width", styles=INNER_STYLE))

    def add_term():
        used = objective_names(current)
        unused = [name for name in OBJECTIVES if name not in PYTHON_ONLY_OBJECTIVES and name not in used]
        terms.append({"name": unused[0] if unused else "aep"})

    parts.append(form.button("Add term", add_term))
    parts += [text_pane(f"{field.name}: {field.help}", HELP_STYLE) for field in TERM_FIELDS[method]]
    extra = [field for field in OBJECTIVE_FIELDS[method] if field.name not in ("method", "terms")]
    parts += form.fields(extra, ("objective",), also_known=("method", "terms"))
    return parts


def model(form):
    names = [name for name in objective_names(form.config.get("objective")) if name in OBJECTIVES]
    if not names:
        return [text_pane("Choose an objective first: the model settings depend on it.", HELP_STYLE)]
    fields = {}
    for name in names:
        for field in OBJECTIVES[name].fields:
            fields.setdefault(field.name, field)
    return [text_pane(f"The settings that {' and '.join(names)} read.", HELP_STYLE),
            *form.fields(tuple(fields.values()), ("model",))]


def constraints(form):
    chosen = section_dict(form.config, "constraints")
    parts = []
    for name, constraint in CONSTRAINTS.items():
        toggle = form.editor(pn.widgets.Checkbox(label=f"{name}: {constraint.help}", value=name in chosen))
        toggle.param.watch(partial(_toggle, form, chosen, name), "value")
        fields = form.fields(constraint.fields, ("constraints", name)) if name in chosen else []
        parts.append(box(toggle, *fields))
    parts += [form.unknown_key(("constraints",), name) for name in chosen if name not in CONSTRAINTS]
    return parts


def _toggle(form, chosen, name, event):
    if event.new:
        chosen[name] = {}
    else:
        chosen.pop(name, None)
    form.on_rebuild()


def optimizer(form):
    settings = section_dict(form.config, "optimizer")
    name = str(settings.get("name", DEFAULT_OPTIMIZER))  # a list or number is shown, and replaced, as text
    options = list(OPTIMIZERS) + ([name] if name not in OPTIMIZERS else [])
    select = form.editor(pn.widgets.Select(label="name", options=options, value=name, sizing_mode="stretch_width",
                                           disabled_options=[n for n in OPTIMIZERS if not available(n)] +
                                           list(PYTHON_ONLY_OPTIMIZERS)))

    def picked(event):
        form.config["optimizer"] = {"name": event.new}  # one optimizer's options do not fit another
        form.on_rebuild()

    select.param.watch(picked, "value")
    if name not in OPTIMIZERS:
        return [select, text_pane(f"'{name}' is not an optimizer.", HELP_STYLE)]
    parts = [select, text_pane(OPTIMIZERS[name].help, HELP_STYLE),
             box(pn.pane.HTML("<b>options</b>"), *form.fields(OPTIMIZERS[name].fields, ("optimizer", "options")))]
    parts += [form.unknown_key(("optimizer",), key) for key in settings if key not in ("name", "options")]
    return parts


def problem(form):
    return form.fields(PROBLEM_FIELDS, ("problem",))


def seed(form):
    return [form.field(SEED, ("seed",))]


SECTION_FORMS = {
    "design_variables": ("Design variables", design_variables),
    "objective": ("Objective", objective),
    "model": ("Model", model),
    "constraints": ("Constraints", constraints),
    "optimizer": ("Optimizer", optimizer),
    "problem": ("Problem", problem),
    "seed": ("Seed", seed),
}
SECTION_HINTS = {
    "design_variables": "What the optimizer may change: turbine positions, and optionally hub heights, types or yaw.",
    "objective": "What to optimize, such as AEP, NPV or cable cost, or several of them together.",
    "model": "The inputs for the objective's model, such as the site, the wind turbines and the wake model.",
    "constraints": "Rules the layout must follow, such as a minimum spacing between turbines and a boundary.",
    "optimizer": "The optimization method and its options, such as the maximum number of iterations.",
    "problem": "Scales the objective for the optimizer (expected_cost). Try a smaller value if a run stops too early.",
    "seed": "A random seed, so runs that use random numbers give the same result every time.",
}
