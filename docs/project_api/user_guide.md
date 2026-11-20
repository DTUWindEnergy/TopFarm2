# TopFarm Project — User Guide

How to *use* `topfarm.project` to optimize a wind farm, in the order you actually do it: run
something, write a config, check it, run it, save it, then scale up to studies. Every `python`
block runs against this repository, top to bottom (later blocks reuse earlier names); blocks
marked `(no-run)` are shell commands. The notebooks in
[`notebooks/project_api/`](../notebooks/project_api/) go through the same topics with plots.
Contributors start at
[`topfarm/project/CONTRIBUTOR_START_HERE.md`](../../topfarm/project/CONTRIBUTOR_START_HERE.md).

## 1. Your first optimization

```python
from topfarm.project import TopFarmProject

project = TopFarmProject.from_preset("quadratic_basic")
result = project.optimize()
print(result.value, result.state["x"], result.state["y"])
```

`quadratic_basic` is a test problem: three turbines move towards target points inside a square.
`aep_layout_basic` is the IEA Task 37 case, nine turbines in a circle maximizing their annual
energy production (AEP, in GWh); it runs in about ten seconds. The help lists every preset and
every name a config can use, generated from the same tables that check your config:

```python
from topfarm.project import show_help

show_help()           # the sections, and every objective, constraint, optimizer and preset
show_help("spacing")  # one name: what it does and every key it takes
```

## 2. The config: seven sections

A project is one config, a plain dict that can be saved as JSON. Its sections answer one
question each:

| Section | Question | Example |
|---|---|---|
| `design_variables` | what the optimizer changes | `{"x": {"initial": [...]}, "y": {...}}` |
| `objective` | what is optimized | `"aep"` |
| `model` | the settings that objective reads | `{"site": "hornsrev1", ...}` |
| `constraints` | what must hold | `{"spacing": {"min_spacing": 160.0}}` |
| `optimizer` | how it searches | `{"name": "SLSQP"}` (the default) |
| `problem` | how the optimizer sees the objective | `{"expected_cost": 1.0}` |
| `seed` | random numbers for GA, DOE and random search | `0` |

### design_variables

One entry per variable, each with one initial value per turbine. `x` and `y` are required;
`z` (hub height), `type` (turbine type) and `yaw` are optional. `lower` and `upper` bound a
variable, with one number or one per turbine:

```python
design_variables = {
    "x": {"initial": [100.0, 500.0, 900.0]},
    "y": {"initial": [0.0, 0.0, 0.0], "lower": -500.0, "upper": 1000.0},
}
```

### objective and model

The objective names what is optimized: `aep`, `npv`, `irr`, `network_cost`, `quadratic`,
`custom` or `aep_load`. The model section holds the settings that objective reads; for AEP
that is a PyWake site, turbines and wake model, by name:

```python
model = {"site": "hornsrev1", "wind_turbines": "v80", "wake_model": "noj"}
```

`show_help("wake_models")`, `show_help("sites")` and `show_help("wind_turbines")` list the
names; a PyWake object works as well. The AEP model also takes `wd` and `ws` (wind directions
and speeds), `gradients` (`"exact"`, the default, or `"finite_difference"`),
`fixed_turbines` (a neighbouring farm whose wakes count but whose AEP does not) and `n_cpu`.
With a `yaw` design variable, set `deflection_model` (e.g. `"jimenez"`) so that yaw steers the
wakes; with `z`, set `shear_exponent` (and `shear_height`) so that higher hubs meet faster wind.
`types` holds each turbine's type fixed when `type` is not a design variable.
`npv` and `irr` add the finance keys (`show_help("npv")`).

Values come back in their **natural sign**: AEP, NPV and IRR are maximized and reported
positive; costs such as `network_cost` are minimized.

### constraints

```python
constraints = {
    "spacing": {"min_spacing": 160.0},
    "xy_boundary": {"vertices": [[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]]},
}
```

The constraints are `spacing`, `xy_boundary`, `circle_boundary`, `multi_wf_boundary` (one area
per group of turbines) and `capacity` (with a `type` design variable). An `xy_boundary` or
`circle_boundary` also gives the optimizer bounds for `x` and `y`. An `xy_boundary` takes
`exclusion_zones`, a list of polygons inside it that the turbines must stay out of.

### optimizer, problem and seed

```python
optimizer = {"name": "SLSQP", "options": {"maxiter": 100}}
problem = {"expected_cost": 0.01}
```

Leave the optimizer out for SLSQP. The others are COBYLA, shgo, L-BFGS-B and Nelder-Mead (from
scipy), the design-of-experiments drivers `doe_lhs`, `doe_uniform`, `doe_full_factorial` and
`doe_list`, `ga`, `random_search`, `sgd`, and, with pyoptsparse installed, `ipopt` and `snopt`.
`show_help("ga")` lists one optimizer's options. From Python, `openmdao_driver` runs any
OpenMDAO driver object you pass as its `driver` option, e.g. pymoo's.

`expected_cost` scales the objective: the optimizer works with the objective divided by it.
Gradient-based optimizers such as SLSQP choose their step sizes, and when to stop, from the size
of the numbers they see, so if SLSQP stops while the layout still looks improvable, a smaller
value often helps: on this three-turbine farm, 0.01 lets it reach 27.8 GWh instead of stopping
at 27.4. The notebook `Project_API_Optimizers_And_Scaling.ipynb` shows this and the other
remedies.

All sections together, as keywords or as one dict:

```python
aep_project = TopFarmProject(design_variables=design_variables, objective="aep", model=model,
                             constraints=constraints, optimizer=optimizer, problem=problem)
print(aep_project.summary())
```

## 3. Checks: every problem at once, each with a fix

`TopFarmProject(...)` checks the whole config before it builds anything. Unknown keys are
errors, so a typo never goes unnoticed. To check without building, use `validate_config`:

```python
from topfarm.project import ConfigError, validate_config

draft = {"design_variables": design_variables, "objective": "aep",
         "model": {"site": "hornsrev1", "wind_turbin": "v80"}}
issues, canonical = validate_config(draft)
for issue in issues:
    print(issue)
```

This prints `model.wind_turbin: unknown key. Fix: Did you mean 'wind_turbines'?`. Each issue
has a `path`, a `message`, a `fix` and a `level`. Building the project raises the same list:

```python
try:
    TopFarmProject(draft)
except ConfigError as error:
    print(error)
```

Settings that are valid but probably not what you meant come back with `level == "warning"`;
the project is built and warns, for example when a `seed` is given to an optimizer that draws
no random numbers. `canonical` is the config with every default filled in, and
`project.config` holds the same.

## 4. Evaluating and optimizing

`evaluate()` computes the objective at the current layout (the initial one until a run
moves it), or at a layout you pass;
`optimize()` runs the optimizer from the initial layout. Both return a `Result`:

```python
start = aep_project.evaluate()
result = aep_project.optimize()
print(start.value, result.value)                        # AEP in GWh, before and after
print(result.constraint_violation, len(result.history), result.seconds)
```

| `Result` field | Meaning |
|---|---|
| `value` | the objective, in natural sign (for a combined objective, the combined value) |
| `objectives` | the value of each objective term |
| `state` | the layout: design variable name to one value per turbine |
| `constraint_violation` | 0 when every constraint holds (up to rounding, such as 1e-17) |
| `not_met` | one sentence per constraint, load limit or epsilon bound that does not hold; `optimize()` also warns with them |
| `history` | one row per evaluation: `value`, `objectives`, `constraint_violation`, `state` |
| `seconds`, `cancelled`, `timed_out` | how the run went |

Every `optimize()` starts from the config's initial layout, so running twice gives the same
result. `evaluate_gradients()` returns the derivative of the objective with respect to `x` and
`y`. Plots are drawn off-screen and returned as matplotlib figures:

```python
figure = aep_project.plot()       # the boundary, the start, each turbine's path and the result
figure.savefig("layout.png")
aep_project.animate("run.gif")    # the layout after each evaluation
```

## 5. Saving and starting again

```python
import tempfile

save_dir = tempfile.mkdtemp(prefix="topfarm_run_")
result = aep_project.optimize(save_dir=save_dir)

resumed = TopFarmProject.from_saved(save_dir)                   # starts from the saved result
fresh = TopFarmProject.from_saved(save_dir, warm_start=False)   # starts where the saved run did
print(resumed.evaluate().value == result.value)
```

The folder holds `config.json` (the canonical config), `state.json` (the final layout),
`result.json` (the values and the history) and `layout.png`. A config that holds Python
objects, such as a function or a PyWake site object, is saved with a marker in their place,
and `from_saved` refuses it and names the entries to set again.

## 6. Several objectives

A **weighted sum** adds the terms, each multiplied by its `weight` and divided by its `scale`.
With `normalize`, each term without a scale gets its size at the initial layout, so terms of
very different size weigh alike; the scales are stored in the config, so saved runs and studies
divide by the same numbers:

```python
finance = {"energy_price": 60000.0, "capex": 15e6, "opex_per_year": 400000.0, "lifetime": 25,
           "discount_rate": 0.05}   # EUR per GWh (60 EUR/MWh), EUR to build, EUR a year
weighted = TopFarmProject(
    design_variables=design_variables, model={**model, **finance}, constraints=constraints,
    objective={"method": "weighted_sum", "normalize": True,
               "terms": [{"name": "aep", "weight": 0.7}, {"name": "npv", "weight": 0.3}]},
    problem={"expected_cost": 1e-4})
print(weighted.config["objective"]["terms"])      # the scales normalize filled in
print(weighted.optimize().objectives)              # {'aep': ..., 'npv': ...}
```

An **epsilon constraint** optimizes the first term and keeps each other term at its `epsilon`
or better: at least epsilon for a maximized term, at most for a minimized one. Here, the most
energy whose NPV stays at least 2.7 million euros:

```python
bounded = TopFarmProject(
    design_variables=design_variables, model={**model, **finance}, constraints=constraints,
    objective={"method": "epsilon_constraint",
               "terms": [{"name": "aep"}, {"name": "npv", "epsilon": 2.7e6}]})
print(bounded.optimize().objectives)
```

A weighted sum is maximized when all its terms are; an epsilon constraint follows its first
term. Epsilon needs an optimizer that keeps constraints: SLSQP, COBYLA, ipopt or snopt. When a
result misses an epsilon or another limit, `result.not_met` says which, and `optimize()` warns.

In this model, AEP and NPV point the same way: the income is the AEP times the energy price, and
the costs do not depend on the layout. Combining objectives matters when they pull apart, such
as energy against cable length; see `Project_API_MultiObjective_Examples.ipynb`.

## 7. Studies

A study optimizes the same config once per case. Each case changes a few settings by their
dotted path, and the result is one row per case:

```python
quad = TopFarmProject.from_preset("quadratic_basic")

rows = quad.compare_optimizers(["SLSQP", "COBYLA"])
for row in rows:
    print(row["label"], row["ok"], row["value"], round(row["seconds"], 2))

rows = quad.parameter_sweep("constraints.spacing.min_spacing", [40.0, 80.0])
rows = quad.multi_start(3, seed=0)          # random start layouts inside the boundary
```

For `aep`, `npv` and `irr`, `project.smart_start()` makes a good start layout instead: it puts
each turbine in turn on the best spot of an AEP map that includes the wakes of the turbines
placed before it, inside the boundary and apart by the spacing. Later runs start there. The map
counts only your own turbines, all of the first type at its hub height and without yaw, and it
cannot keep x/y bounds or the `sgd` optimizer's combined constraint (it says so).

A row holds `label`, `ok`, `cancelled`, `value`, `objectives`, `state`, `seconds`, `error`
and `folder`; a case that cannot run gets `ok == False` and its `error`, and the others go on.
`seed_repeats` reruns an optimizer that draws random numbers with different seeds:

```python
from topfarm.project.study import best_row

searcher = TopFarmProject.from_preset("quadratic_basic", optimizer={"name": "random_search",
                                                                    "options": {"maxiter": 50}})
rows = searcher.seed_repeats([0, 1, 2])
print(best_row(rows, searcher.direction)["label"])
```

Your own cases are dicts, `{"label": ..., "changes": {"dotted.path": value}}`, passed to
`project.run_study(cases, save_dir=None, workers=1)`. With `save_dir`, each case gets its own
run folder and the table goes to `study.json`. `workers > 1` runs cases in threads, but PyWake
runs one evaluation at a time, so more workers only speed up objectives without PyWake.

## 8. Progress, cancel and a time limit

```python
import threading

events = []
stop = threading.Event()                   # stop.set() from another thread cancels the run
result = quad.optimize(progress=events.append, cancel_event=stop, timeout=60)
print(len(events), events[-1]["evaluation"], events[-1]["value"], result.cancelled)
```

`progress` gets one dict per evaluation, with `evaluation` (its number), `value` and `state`
(the layout). A cancelled or timed-out run stops at its next evaluation and returns the last
finished one, with `cancelled` (and `timed_out`) set; nothing is lost.

## 9. Your own model

The `custom` objective calls your function with the design variables; give `maximize: True`
for a value to maximize, and `gradient_function` when you have derivatives (without it, they
are estimated by finite differences):

```python
import numpy as np

targets = np.array([300.0, 500.0, 700.0])

def distance_cost(x, y):
    return float(np.sum((x - targets) ** 2 + (y - 300.0) ** 2))

custom = TopFarmProject(design_variables=design_variables, objective="custom",
                        model={"cost_function": distance_cost}, constraints=constraints)
print(custom.optimize().state["x"])
```

`model["component"]` takes a ready TopFarm or OpenMDAO cost component instead, and the
`aep_load` objective takes a function returning AEP and loads, with a limit for each load.
Functions and components cannot be saved as JSON, so these configs only work from Python.

## 10. The command line

A config file is plain JSON, so you can check and run it without writing Python:

```python
import json
from pathlib import Path

Path("config.json").write_text(json.dumps(quad.config, indent=2))
```

```python (no-run)
python -m topfarm.project validate config.json
python -m topfarm.project run config.json --save-dir results --timeout 600
```

`validate` prints every issue and exits with 1 on errors. `run` optimizes, saves the run folder
(a new temporary folder without `--save-dir`) and prints its value; when `--timeout` stops it,
the folder holds the last finished evaluation and the exit code is 1.

## 11. The GUI

```python (no-run)
python -m topfarm.project.gui
```

On Windows, `python -m topfarm.project.gui --shortcut` puts a TopFarm icon on your Desktop that
does the same with a double-click, without activating the environment; close its window to stop it.

This opens the GUI in your browser; the terminal keeps it running until Ctrl+C. It edits the
same config, and Save to file and Load from file in the project box write and read the same
JSON as above. Rest the pointer on a button for a short hint; "Show hints" in the top bar turns them
off. It has four tabs:

- **Setup**: the seven sections, one form each, made from the same tables as the checks. The
  Checks pane updates as you type, and each field shows its own issues. Settings only Python can
  set, such as `wind_farm_model`, are shown greyed out. Beside the form: the start layout, and
  "Evaluate start layout".
- **Run**: a time limit and a save folder, live layout and objective plots, Cancel, and the
  result, with "Save animation (GIF)" and "Start the next run from this result".
- **Study**: a table of cases, added by comparing optimizers, sweeping a setting, repeating with
  seeds or random starts, or by hand. Each case is checked before the study runs.
- **Help**: pick a topic from the list, such as `spacing` or `SLSQP`, to read the same help as
  `show_help`; "Show the last run" shows the last run's setup and values; "Show the
  TopFarmProblem" lists the parts of the TopFarm problem the setup builds; "Show as Python" gives
  a script to copy.

While a run or study is going, the forms are locked. The GUI serves your own computer only and
has no login: it is a local tool, not a shared web service. It needs Panel
(`pip install "topfarm[gui]"`).

## 12. Dropping down to the legacy API

The project builds standard TopFarm objects; nothing is reimplemented. The underlying problem
is one attribute away:

```python
problem = quad.problem                     # a topfarm.TopFarmProblem
print(type(problem).__name__, problem.cost)
```

From there you have the whole legacy API, OpenMDAO included. Values you read from
`project.problem` are TopFarm's own: there, a maximized objective is negative.

The tests in `topfarm/tests/project_api/integration/test_legacy_parity.py` build the same
problems by hand from legacy classes (`TopFarmProblem`, `SpacingConstraint`,
`XYBoundaryConstraint`, `EasyScipyOptimizeDriver`, ...) and check that the project reaches the
same values and layouts. The notebook `Project_API_From_Classic_TopFarm.ipynb` shows four
classic examples that way, and the notebooks README maps every classic notebook to its project
equivalent.
