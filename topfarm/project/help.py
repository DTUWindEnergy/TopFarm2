"""show_help(topic): help text generated from the same tables that validation reads."""

from .constraints import CONSTRAINTS
from .models import METHODS, OBJECTIVES
from .models.pywake import SITES, TURBULENCE_MODELS, WAKE_MODELS, WIND_TURBINES
from .optimizers import OPTIMIZERS, available
from .presets import PRESETS
from .schema import KIND_TEXT, suggest
from .validation import (DESIGN_VARIABLE_FIELDS, DESIGN_VARIABLES, OBJECTIVE_FIELDS, PROBLEM_FIELDS, SECTIONS,
                         TERM_FIELDS)

NAME_LISTS = {"sites": SITES, "wind_turbines": WIND_TURBINES, "wake_models": WAKE_MODELS,
              "turbulence_models": TURBULENCE_MODELS}
TOPICS = {"Config sections": ["design_variables", "objective", "problem"], "Objectives": list(OBJECTIVES),
          "Constraints": list(CONSTRAINTS), "Optimizers": list(OPTIMIZERS), "Presets": list(PRESETS),
          "Model names": list(NAME_LISTS)}  # every name help_text explains, grouped as the GUI's Help list


def field_lines(fields):
    lines = []
    for field in fields:
        need = "required" if field.required else ("optional" if field.default is None else f"default {field.default!r}")
        lines.append(f"  {field.name}: {KIND_TEXT[field.kind]}, {need}. {field.help}")
        if field.choices:
            lines.append(f"      choices: {', '.join(map(str, field.choices))}")
    return lines


def overview():
    return "\n".join([
        "A config is a dict with these sections: " + ", ".join(SECTIONS) + ".",
        "  objective:   " + ", ".join(OBJECTIVES) + "; or a dict with method " + " or ".join(METHODS) + ".",
        "  constraints: " + ", ".join(CONSTRAINTS) + ".",
        "  optimizer:   " + ", ".join(OPTIMIZERS) + ".",
        "  presets:     " + ", ".join(PRESETS) + ".",
        "",
        "show_help(name) explains any of these names, and also: design_variables, objective, problem, " +
        ", ".join(NAME_LISTS) + ".",
    ])


def help_text(topic=None, check_install=True):
    if topic is None:
        return overview()
    if topic in OBJECTIVES:
        return "\n".join([f"Objective '{topic}': {OBJECTIVES[topic].help}", "Model keys:"] +
                         field_lines(OBJECTIVES[topic].fields))
    if topic in CONSTRAINTS:
        return "\n".join([f"Constraint '{topic}': {CONSTRAINTS[topic].help}", "Keys:"] +
                         field_lines(CONSTRAINTS[topic].fields))
    if topic in OPTIMIZERS:
        optimizer = OPTIMIZERS[topic]
        note = "" if not check_install or available(topic) else " (not installed)"  # the check imports pyoptsparse
        return "\n".join([f"Optimizer '{topic}' ({optimizer.library}){note}: {optimizer.help}", "Options:"] +
                         field_lines(optimizer.fields))
    if topic in PRESETS:
        return f"Preset '{topic}': {PRESETS[topic]}\nUse TopFarmProject.from_preset({topic!r})."
    if topic in NAME_LISTS:
        return f"{topic}: " + ", ".join(NAME_LISTS[topic]) + ". A Python object works as well."
    if topic == "design_variables":
        lines = ["Design variables, each {'initial': [...], 'lower': ..., 'upper': ...}; x and y are required:"]
        lines += [f"  {name}: {text}" for name, text in DESIGN_VARIABLES.items()]
        return "\n".join(lines + ["Keys:"] + field_lines(DESIGN_VARIABLE_FIELDS))
    if topic == "objective":
        lines = ["The objective is a name, or a dict combining several objectives:"]
        for method in METHODS:
            lines += [f"method '{method}':"] + field_lines(OBJECTIVE_FIELDS[method])
            lines += ["  each term:"] + ["  " + line for line in field_lines(TERM_FIELDS[method])]
        return "\n".join(lines)
    if topic == "problem":
        return "\n".join(["Options of the classic TopFarm API's TopFarmProblem:"] + field_lines(PROBLEM_FIELDS))
    return f"No help on {topic!r}. {suggest(topic, [name for group in TOPICS.values() for name in group])}"


def show_help(topic=None):
    print(help_text(topic))
