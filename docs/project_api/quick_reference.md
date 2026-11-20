# TopFarm Project API Quick Reference

Every public name of `topfarm.project` on one page. To learn it in order, read the
[user guide](user_guide.md); for how it works inside,
[`topfarm/project/ARCHITECTURE.md`](../../topfarm/project/ARCHITECTURE.md). For the keys of any
objective, constraint or optimizer, `show_help(name)` prints the current list from the code.

## Imports

```python
from topfarm.project import TopFarmProject, validate_config, show_help, ConfigError
from topfarm.project.study import apply_changes, best_row, load_study   # study helpers
from topfarm.project.presets import PRESETS, load_preset                  # preset configs
```

## TopFarmProject

| Call | Returns / does |
|---|---|
| `TopFarmProject(config)` or `TopFarmProject(design_variables=..., objective=..., ...)` | validates, then builds; raises `ConfigError` with every problem; warns for warnings |
| `TopFarmProject.from_preset(name, **sections)` | a preset, with any section replaced |
| `TopFarmProject.from_saved(folder, warm_start=True)` | a saved run's project; `warm_start` starts from its final layout |
| `project.config` | the canonical config: all seven sections, every default filled in |
| `project.direction` | `"maximize"` or `"minimize"` |
| `project.problem` | the legacy `TopFarmProblem` (its maximized costs are negative) |
| `project.result` | the last `optimize()` result, or `None` |
| `project.evaluate(state=None)` | `Result` at the current layout, or at `state` such as `{"x": [...], "y": [...]}` |
| `project.evaluate_gradients()` | `{"x": array, "y": array}`: d(objective)/d(x, y), natural sign |
| `project.optimize(save_dir=None, progress=None, cancel_event=None, timeout=None)` | `Result`; always starts from the config's initial layout |
| `project.summary()` | a short text summary |
| `project.plot(ax=None, save=None)` | matplotlib figure: boundary, start, paths, result |
| `project.animate(save, frames=60, milliseconds=100)` | writes a GIF of the last run |
| `project.run_study(cases, save_dir=None, workers=1, progress=None, cancel_event=None)` | one row per case |
| `project.compare_optimizers(names_or_dicts, **study_options)` | rows, one per optimizer |
| `project.parameter_sweep(path, values, **study_options)` | rows, one per value of a dotted path |
| `project.seed_repeats(seeds, **study_options)` | rows, one per seed |
| `project.multi_start(n, seed=None, **study_options)` | rows, one per random start layout |
| `project.smart_start(resolution=50, seed=None)` | moves the config's start layout to the best spots of a wake-aware AEP map in the boundary (aep, npv, irr) |

`progress(event)` gets one dict per model evaluation: `evaluation` (its number), `value` and
`state`. Setting `cancel_event` (a `threading.Event`) or passing `timeout` (seconds) stops at
the next evaluation; the result is the last finished evaluation.

## Result

| Field | Meaning |
|---|---|
| `value` | the objective in natural sign (AEP, NPV, IRR positive); for a combined objective, the combined value; NaN if no evaluation finished |
| `objectives` | `{term name: value}` |
| `state` | `{design variable: array, one value per turbine}` |
| `constraint_violation` | 0 when spacing, boundary, capacity, load limits and epsilon bounds all hold (up to rounding) |
| `not_met` | one sentence per constraint, load limit or epsilon bound that does not hold; `optimize()` also warns with them |
| `history` | `optimize()` only: one dict per evaluation with `value`, `objectives`, `constraint_violation`, `state` |
| `seconds`, `cancelled`, `timed_out` | how the run went |

## Checks and help

| Call | Returns / does |
|---|---|
| `validate_config(config)` | `(issues, canonical)`, without building |
| `Issue` | `path`, `message`, `fix`, `level` (`"error"` or `"warning"`); `str(issue)` reads as one line |
| `ConfigError` | `ValueError` with `.issues`, the errors |
| `show_help()` | the sections and every name |
| `show_help(name)` | one objective, constraint, optimizer or preset with its keys; also `design_variables`, `objective`, `problem`, `sites`, `wind_turbines`, `wake_models`, `turbulence_models` |

## The config

| Section | Form |
|---|---|
| `design_variables` | `{name: {"initial": [...], "lower": ..., "upper": ...}}`; names `x`, `y` (required), `z`, `type`, `yaw`; bounds are one number or one per turbine |
| `objective` | a name, or `{"method": "weighted_sum", "terms": [{"name", "weight", "scale"}], "normalize": bool}`, or `{"method": "epsilon_constraint", "terms": [{"name"}, {"name", "epsilon"}, ...]}` |
| `model` | the keys of the objective(s): `show_help("aep")` |
| `constraints` | `{name: settings}` |
| `optimizer` | `{"name": ..., "options": {...}}`; default SLSQP |
| `problem` | `{"expected_cost": ...}`: scales the objective; the optimizer works with the objective divided by it |
| `seed` | a whole number below 2**32, for optimizers that draw random numbers |

| Kind | Names |
|---|---|
| Objectives | `aep`, `npv`, `irr` (PyWake); `network_cost` (OptiWindNet); `quadratic` (test problem); `custom`, `aep_load` (your Python functions) |
| Constraints | `spacing`, `xy_boundary`, `circle_boundary`, `multi_wf_boundary`, `capacity` |
| Optimizers | `SLSQP`, `COBYLA`, `shgo`, `L-BFGS-B`, `Nelder-Mead`; `doe_lhs`, `doe_uniform`, `doe_full_factorial`, `doe_list`; `ga`; `random_search`; `sgd`; `ipopt`, `snopt` (pyoptsparse); `openmdao_driver` (your own OpenMDAO driver object) |
| Presets | `aep_layout_basic`, `quadratic_basic`, `npv_layout_finance`, `irr_layout_finance`, `aep_npv_multiobjective` |

## Studies

A case is `{"label": str, "changes": {"dotted.path": value, ...}}`. A row is `label`, `ok`,
`cancelled`, `value`, `objectives`, `state`, `seconds`, `error` and `folder`.
`best_row(rows, project.direction)` picks the best successful row; `apply_changes(config,
changes)` returns the changed copy of a config; `load_study(save_dir)` reads a saved study's
`study.json`.

## Saved runs

`optimize(save_dir=folder)` writes `config.json`, `state.json`, `result.json` (values and
history) and `layout.png`. A study with `save_dir` writes one such folder per case and
`study.json`.

## Command line and GUI

```text
python -m topfarm.project validate config.json
python -m topfarm.project run config.json [--save-dir DIR] [--timeout SECONDS]
python -m topfarm.project.gui [--port 5006] [--no-browser] [--shortcut]
```
