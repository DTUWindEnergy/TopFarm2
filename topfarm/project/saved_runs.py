"""Save a run to a folder, and load it back: config.json, state.json and result.json.

TopFarmProject.optimize(save_dir=...) also draws layout.png into the folder.
"""

import json
import re
from pathlib import Path

import numpy as np

OBJECT_MARK = "<python object: "


def json_safe(value):
    """Plain JSON data. Python objects such as functions or PyWake sites become a marker string."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"{OBJECT_MARK}{getattr(value, '__name__', type(value).__name__)}>"


def to_json(data):
    """JSON text, with lists of numbers kept on one line."""
    text = json.dumps(json_safe(data), indent=2)
    number_list = re.compile(r"\[[\s\d.,\-\[\]eE+]*\]")
    return number_list.sub(lambda match: re.sub(r"\s+", "", match.group(0)).replace(",", ", "), text) + "\n"


def save_run(folder, config, result):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"value": result.value, "objectives": result.objectives,
               "constraint_violation": result.constraint_violation, "not_met": result.not_met,
               "seconds": result.seconds, "cancelled": result.cancelled, "timed_out": result.timed_out,
               "history": result.history or []}
    (folder / "config.json").write_text(to_json(config), encoding="utf-8")
    (folder / "state.json").write_text(to_json(result.state), encoding="utf-8")
    (folder / "result.json").write_text(to_json(summary), encoding="utf-8")
    return folder


def object_paths(value, path=""):
    """Where the saved config holds a marker for a Python object that was not saved."""
    if isinstance(value, dict):
        return [found for key, item in value.items() for found in object_paths(item, f"{path}.{key}".strip("."))]
    if isinstance(value, list):
        return [found for index, item in enumerate(value) for found in object_paths(item, f"{path}[{index}]")]
    return [path] if isinstance(value, str) and value.startswith(OBJECT_MARK) else []


def load_saved_config(folder, warm_start=True):
    """The saved config; with warm_start, its initial layout is the saved final state."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    missing = object_paths(config)
    if missing:
        raise ValueError(f"{folder} held Python objects that JSON cannot store: {', '.join(missing)}. "
                         "Load config.json yourself, set those again, and pass it to TopFarmProject.")
    if warm_start:
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        for name, values in state.items():
            config["design_variables"][name]["initial"] = values
    return config
