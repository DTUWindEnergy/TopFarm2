"""Ready-made configs, stored as JSON files next to this module."""

import json
from pathlib import Path

PRESETS = {
    "aep_layout_basic": "IEA Task 37 case: AEP of 9 turbines inside a circle, Gaussian wake.",
    "quadratic_basic": "Test problem: 3 turbines move towards target points inside a square.",
    "npv_layout_finance": "NPV of 3 Horns Rev V80 turbines inside a square.",
    "irr_layout_finance": "IRR of 3 Horns Rev V80 turbines inside a square.",
    "aep_npv_multiobjective": "Normalized weighted sum of AEP (0.7) and NPV (0.3).",
}


def load_preset(name):
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(PRESETS)}.")
    path = Path(__file__).with_name(f"{name}.json")
    return json.loads(path.read_text(encoding="utf-8"))
