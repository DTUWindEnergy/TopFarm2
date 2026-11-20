"""Field tables and the one checker that validation, help and the GUI forms all read."""

import copy
import difflib
from dataclasses import dataclass
from typing import Any

import numpy as np

KIND_TEXT = {
    "number": "a number",
    "positive": "a number above 0",
    "count": "a whole number above 0",
    "integer": "a whole number, 0 or more",
    "boolean": "true or false",
    "text": "a string",
    "choice": "one of the listed choices",
    "numbers": "a list of numbers",
    "number_or_numbers": "a number or a list of numbers",
    "point": "an [x, y] pair",
    "points": "a list of [x, y] points",
    "list": "a list",
    "dict": "a dict",
    "callable": "a Python function",
    "object": "a Python object",
    "name_or_object": "a name from the list or a Python object",
}


@dataclass(frozen=True)
class Field:
    """One config key. `kind` is a key of KIND_TEXT; `choices` lists the allowed names."""

    name: str
    kind: str
    help: str
    required: bool = False
    default: Any = None
    choices: tuple = ()


@dataclass(frozen=True)
class Issue:
    path: str
    message: str
    fix: str = ""
    level: str = "error"

    def __str__(self):
        text = f"{self.path}: {self.message}" if self.path else self.message
        return f"{text} Fix: {self.fix}" if self.fix else text


class ConfigError(ValueError):
    """Raised with every issue that validation found."""

    def __init__(self, issues):
        self.issues = list(issues)
        lines = "\n".join(f"- {issue}" for issue in self.issues)
        super().__init__(f"The config has {len(self.issues)} problem(s):\n{lines}")


def is_number(value):
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating)) and bool(np.isfinite(value))


def as_numbers(value):
    """Return value as a 1-D float array, or None if it is not a list of finite numbers."""
    if isinstance(value, (str, bytes, dict)):
        return None
    try:
        array = np.asarray(value, dtype=float)  # raises for ragged lists and non-numbers
    except (TypeError, ValueError):
        return None
    return array if array.ndim == 1 and np.all(np.isfinite(array)) else None


def as_points(value):
    """Return value as an (n, 2) float array, or None if it is not a list of [x, y] points."""
    if isinstance(value, (str, bytes, dict)):
        return None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or array.shape[1] != 2 or not np.all(np.isfinite(array)):
        return None
    return array


def suggest(name, candidates):
    """Return ' Did you mean ...?' for a close match, else the list of candidates."""
    candidates = [str(c) for c in candidates]
    by_lower = {candidate.lower(): candidate for candidate in candidates}
    close = difflib.get_close_matches(str(name).lower(), by_lower, n=1)
    if close:
        return f"Did you mean '{by_lower[close[0]]}'?"
    return f"Use one of: {', '.join(candidates)}." if candidates else ""


def check_value(field, value):
    """Return an Issue-ready (message, fix) pair if value does not fit field, else None."""
    kind = field.kind
    if kind in ("choice", "name_or_object") and isinstance(value, str):
        if value in field.choices:
            return None
        return f"'{value}' is not a known name.", suggest(value, field.choices)
    if kind == "choice":
        return f"must be one of {', '.join(map(str, field.choices))}; got {short_repr(value)}.", ""
    if kind == "number":
        ok = is_number(value)
    elif kind == "positive":
        ok = is_number(value) and value > 0
    elif kind in ("count", "integer"):
        minimum = 1 if kind == "count" else 0
        ok = isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= minimum
    elif kind == "boolean":
        ok = isinstance(value, (bool, np.bool_))
    elif kind == "text":
        ok = isinstance(value, str)
    elif kind == "numbers":
        ok = as_numbers(value) is not None
    elif kind == "number_or_numbers":
        ok = is_number(value) or as_numbers(value) is not None
    elif kind == "point":
        array = as_numbers(value)
        ok = array is not None and array.shape == (2,)
    elif kind == "points":
        ok = as_points(value) is not None
    elif kind == "list":
        ok = isinstance(value, (list, tuple, np.ndarray))
    elif kind == "dict":
        ok = isinstance(value, dict)
    elif kind == "callable":
        ok = callable(value)
    elif kind in ("object", "name_or_object"):
        ok = True
    else:
        raise ValueError(f"Field '{field.name}' has unknown kind '{kind}'.")
    if ok:
        return None
    return f"must be {KIND_TEXT[kind]}, got {short_repr(value)}.", ""


def short_repr(value):
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def check_section(fields, values, path):
    """Check a dict against its field table.

    Returns (issues, canonical) where canonical holds every field: the given value,
    else the default (None when the field has none).
    """
    if values is None:
        values = {}
    if not isinstance(values, dict):
        return [Issue(path, f"must be a dict, got {short_repr(values)}.")], {}
    by_name = {field.name: field for field in fields}
    issues = [
        Issue(f"{path}.{key}", "unknown key.", suggest(key, by_name))
        for key in values
        if key not in by_name
    ]
    canonical = {}
    for field in fields:
        value = values.get(field.name)
        if value is None:
            if field.required:
                issues.append(Issue(f"{path}.{field.name}", "is required.", field.help))
            canonical[field.name] = copy.deepcopy(field.default)
            continue
        problem = check_value(field, value)
        if problem:
            issues.append(Issue(f"{path}.{field.name}", *problem))
        canonical[field.name] = value
    return issues, canonical
