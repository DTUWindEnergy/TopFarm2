"""Studies: optimize one config many times, each case changing a few settings.

A case is {"label": "...", "changes": {"constraints.spacing.min_spacing": 300.0, ...}}: each
key is a dotted path into the config and each value replaces what is there.
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .constraints import xy_boundary_outline
from .saved_runs import to_json


def apply_changes(config, changes):
    """A copy of config with each dotted path set to its value. Values are not copied."""
    result = _copy_dicts(config)
    for path, value in changes.items():
        *parents, last = path.split(".")
        target = result
        for key in parents:
            if not isinstance(target.get(key), dict):
                target[key] = {}
            target = target[key]
        target[last] = value
    return result


def _copy_dicts(value):
    if isinstance(value, dict):
        return {key: _copy_dicts(item) for key, item in value.items()}
    return value


def run_case(config, case, folder=None, cancel_event=None):
    """Optimize one case. The row's ok is False when the case could not run; cancelled says the
    run was stopped early, and then value is from its last finished evaluation."""
    from .project import TopFarmProject

    start = time.perf_counter()
    row = {"label": case["label"], "ok": False, "cancelled": False, "value": None, "objectives": None,
           "state": None, "seconds": 0.0, "error": None, "folder": None}
    if cancel_event is not None and cancel_event.is_set():
        row.update(cancelled=True, error="cancelled before it started")
        return row
    try:
        project = TopFarmProject(apply_changes(config, case["changes"]))
        result = project.optimize(save_dir=folder, cancel_event=cancel_event)
        row.update(ok=True, cancelled=result.cancelled, value=result.value, objectives=result.objectives,
                   state=result.state, folder=None if folder is None else str(folder))
    except Exception as exc:  # one failing case must not stop the study
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["seconds"] = time.perf_counter() - start
    return row


def run_study(config, cases, save_dir=None, workers=1, progress=None, cancel_event=None):
    """Optimize once per case and return one row per case, in case order.

    workers > 1 runs cases in threads; runs that draw random numbers, and PyWake calls, still take
    turns (run.SEED_LOCK, models.pywake.PYWAKE_LOCK). So a cost function or progress callback must
    not itself start a study with workers > 1: its threads would wait for those locks forever.
    progress(dict) is called after each case. Setting cancel_event stops the running cases
    and skips the rest. save_dir gets one run folder per case and a study.json table.
    """
    cases = list(cases)
    config = with_normalize_scales(config)
    folders = [None] * len(cases)
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        folders = [Path(save_dir) / f"{index + 1:03d}_{_slug(case['label'])}" for index, case in enumerate(cases)]

    def run_one(index):
        row = run_case(config, cases[index], folders[index], cancel_event)
        if progress:
            progress({"case": index + 1, "cases": len(cases), "label": row["label"], "ok": row["ok"]})
        return row

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(run_one, range(len(cases))))
    if save_dir is not None:
        table = [{key: value for key, value in row.items() if key != "state"} for row in rows]
        (Path(save_dir) / "study.json").write_text(to_json(table), encoding="utf-8")
    return rows


def with_normalize_scales(config):
    """config with the missing normalize scales measured once, at its own start layout.

    Otherwise each case would measure them at its start, and the cases' values would not be comparable.
    """
    objective = config.get("objective")
    terms = objective.get("terms") if isinstance(objective, dict) and objective.get("normalize") else None
    if not isinstance(terms, list) or all(isinstance(term, dict) and term.get("scale") is not None for term in terms):
        return config
    from .project import TopFarmProject
    try:
        return TopFarmProject(config).config
    except Exception:  # each case then reports the problem itself
        return config


def best_row(rows, direction):
    """The successful row with the best value, or None."""
    done = [row for row in rows if row["ok"]]
    if not done:
        return None
    best = max if direction == "maximize" else min
    return best(done, key=lambda row: row["value"])


def _slug(text):
    return re.sub(r"[^0-9a-zA-Z]+", "-", str(text)).strip("-").lower() or "case"


def compare_optimizers(optimizers):
    """Cases from optimizer names or {"name": ..., "options": {...}} dicts."""
    cases = []
    for optimizer in optimizers:
        optimizer = {"name": optimizer} if isinstance(optimizer, str) else optimizer
        cases.append({"label": optimizer["name"], "changes": {"optimizer": optimizer}})
    return cases


def parameter_sweep(path, values):
    return [{"label": f"{path.split('.')[-1]}={value}", "changes": {path: value}} for value in values]


def seed_repeats(seeds):
    return [{"label": f"seed={seed}", "changes": {"seed": seed}} for seed in seeds]


def multi_start(config, n, seed=None):
    """n cases, each starting from random turbine positions inside the boundary and the x/y bounds."""
    rng = np.random.default_rng(seed)
    cases = []
    for index in range(n):
        x, y = random_layout(config, rng)
        cases.append({"label": f"start {index + 1}",
                      "changes": {"design_variables.x.initial": x.tolist(), "design_variables.y.initial": y.tolist()}})
    return cases


def random_layout(config, rng, tries=1000):
    """Random x and y for every turbine, inside the boundary and inside that turbine's x/y bounds."""
    design = config["design_variables"]
    n_wt = len(design["x"]["initial"])
    inside, box_low, box_high = boundary_region(config["constraints"])
    low, high = np.tile(box_low, (n_wt, 1)), np.tile(box_high, (n_wt, 1))
    for column, name in enumerate(("x", "y")):
        if design[name]["lower"] is not None:
            low[:, column] = np.maximum(low[:, column], design[name]["lower"])
            high[:, column] = np.minimum(high[:, column], design[name]["upper"])
    if not np.all(np.isfinite(low) & np.isfinite(high)):
        raise ValueError("multi_start draws start layouts inside a circle_boundary or an xy_boundary, or inside "
                         "the x/y bounds; the config has none of them.")
    points = np.empty((n_wt, 2))
    for turbine in range(n_wt):
        for _ in range(tries):
            point = rng.uniform(low[turbine], high[turbine])
            if inside(point):
                points[turbine] = point
                break
        else:
            raise ValueError(f"multi_start found no start position for turbine {turbine} that is inside both "
                             "the boundary and its bounds.")
    return points[:, 0], points[:, 1]


def smart_start(problem, config, resolution=50, seed=None):
    """The best points of a wake-aware AEP map inside the boundary, spaced as the spacing constraint
    asks, for each turbine in turn (legacy TopFarmProblem.smart_start). The map counts only these
    turbines, all of the first type at its hub height and without yaw."""
    from topfarm.cost_models.py_wake_wrapper import PyWakeAEPCostModelComponent

    from .models import terms
    from .models.pywake import PYWAKE_LOCK, wind_farm_model
    from .optimizers import OPTIMIZERS
    from .run import random_numbers

    if not {term["name"] for term in terms(config["objective"])} & {"aep", "npv", "irr"}:
        raise ValueError("smart_start needs an aep, npv or irr objective: it places turbines by their AEP.")
    _, low, high = boundary_region(config["constraints"])
    if not np.all(np.isfinite([low, high])):
        raise ValueError("smart_start needs a circle_boundary or an xy_boundary to place the turbines in.")
    design = config["design_variables"]
    if OPTIMIZERS[config["optimizer"]["name"]].constraints == "aggregated" or any(
            design[name]["lower"] is not None for name in ("x", "y")):
        raise ValueError("smart_start cannot keep x/y bounds or see sgd's combined constraint: remove the "
                         "bounds, or make the smart start with another optimizer and then choose sgd.")
    model, n_wt = config["model"], len(design["x"]["initial"])
    xx, yy = np.meshgrid(np.linspace(low[0], high[0], resolution), np.linspace(low[1], high[1], resolution))
    aep_component = PyWakeAEPCostModelComponent(wind_farm_model(model), n_wt)
    aep_map = aep_component.get_aep4smart_start(ws=model["ws"], wd=model["wd"])
    seed = int(np.random.default_rng(seed).integers(2**31))  # legacy reseeds numpy; random_numbers restores it
    with random_numbers(seed, True), PYWAKE_LOCK:
        x, y = problem.smart_start(xx, yy, aep_map, seed=seed, show_progress=False)[:2]
    return {"x": np.asarray(x).tolist(), "y": np.asarray(y).tolist()}


def boundary_region(constraints):
    """A test for points inside the boundary, and the boundary's bounding box (infinite without one)."""
    if "circle_boundary" in constraints:
        centre = np.asarray(constraints["circle_boundary"]["center"], dtype=float)
        radius = constraints["circle_boundary"]["radius"]

        def inside_circle(point):
            return np.hypot(*(point - centre)) <= radius

        return inside_circle, centre - radius, centre + radius
    if "xy_boundary" in constraints:
        from matplotlib.path import Path as Polygon

        outline = xy_boundary_outline(constraints["xy_boundary"])
        area, zones = Polygon(outline), [Polygon(zone) for zone in constraints["xy_boundary"]["exclusion_zones"]]

        def inside_area(point):
            return area.contains_point(point) and not any(zone.contains_point(point) for zone in zones)

        return inside_area, outline.min(axis=0), outline.max(axis=0)

    def anywhere(point):
        return True

    return anywhere, np.full(2, -np.inf), np.full(2, np.inf)


def load_study(save_dir):
    return json.loads((Path(save_dir) / "study.json").read_text(encoding="utf-8"))
