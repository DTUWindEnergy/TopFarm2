# TopFarm Project Architecture

> The one map of `topfarm.project`. Read
> [`CONTRIBUTOR_START_HERE.md`](./CONTRIBUTOR_START_HERE.md) first for scope
> and principles.
>
> For users: [`docs/project_api/user_guide.md`](../../docs/project_api/user_guide.md), the
> [quick reference](../../docs/project_api/quick_reference.md) and the notebooks in
> [`docs/notebooks/project_api/`](../../docs/notebooks/project_api/).


## Design

The design the package follows; "API as built" and "GUI as built" below describe the code and
the rules it keeps. The aim: little code, readable by an intermediate Python programmer, and no
silently ignored setting.

**The config is plain data** (a dict that can be saved as JSON):

```python
config = {
    "design_variables": {"x": {"initial": [...]}, "y": {"initial": [...]}},  # also z, type, yaw
    "objective": "aep",                 # or {"method": "weighted_sum", "terms": [...]}
    "model": {"site": "iea37", "wind_turbines": "iea37",
              "wake_model": "bastankhahgaussian"},   # every input the objective's model reads
    "constraints": {"spacing": {"min_spacing": 260.0},
                    "circle_boundary": {"center": [0, 0], "radius": 900.0}},
    "optimizer": {"name": "SLSQP", "options": {"maxiter": 200}},
    "problem": {},                      # optional TopFarmProblem options
    "seed": 0,                          # optional
}
```

- **The objective names the model.** A lookup table maps each objective (`aep`, `npv`, `irr`,
  `network_cost`, `aep_load`, `custom`, `quadratic`) to its one model. There are no aliases.
- **The optimizer is a name.** One table maps each name to its library (scipy, doe, ga,
  random_search, sgd, pyoptsparse) or to the OpenMDAO driver object you pass (`openmdao_driver`).
- **Name fields take a short name or a Python object.** That applies to the site, the wind
  turbines and the wake model.
- **Custom models are Python callables passed in code.** Config files never contain code.
- **Turbine positions are always `x` and `y`.** They are design variables like `z`, `type` and
  `yaw`, each given as `{"initial": [...]}` with optional bounds.
- **Multi-objective setups have two methods.** `weighted_sum` takes an optional
  `"normalize": true`, and `epsilon_constraint` is the other.
- **Values keep their natural sign everywhere.** AEP, NPV and IRR are reported as their real
  values by every project-API call. The raw, negated OpenMDAO cost is only reachable through
  `project.problem`.
- **One spacing constraint.** When `type` is a design variable, the spacing applies per turbine
  type.

**One schema.** Every model, constraint and optimizer declares its keys in one small table: key,
type, required or default, allowed values, and a one-line help. These all read that table:

- validation and its error messages;
- `show_help()` and `project.summary()`;
- the GUI forms.

**One pipeline, failing fast:**

- `validate_config(config)` returns a report and the canonical config. The report is a list of
  errors and warnings, each with a fix.
- Unknown keys are errors.
- `TopFarmProject(config)` (or `TopFarmProject(**config)`) validates and builds immediately,
  and raises `ConfigError` with the report if anything is wrong.
- Build reads the canonical config and never re-checks.

**The public API, which is all of it:**

- `TopFarmProject(...)`, `TopFarmProject.from_preset(name, **sections)`,
  `TopFarmProject.from_saved(path)`
- `validate_config(...)`, `project.evaluate(state=None)`, `project.evaluate_gradients()`,
  `project.optimize(save_dir=None, ...)`, `project.summary()`, `show_help(topic)`
- `project.run_study(cases)`, plus `compare_optimizers`, `parameter_sweep`, `seed_repeats` and
  `multi_start` as case builders; `project.smart_start()` (legacy `smart_start` writing the
  config's start layout)
- `project.plot()` and `project.animate(save)`
- `project.problem` for everything low-level from legacy TopFarm
- the CLI: `python -m topfarm.project run|validate config.json`

**Saved files.** A project file is the config JSON. A run folder holds `config.json`,
`state.json`, `result.json` and `layout.png`. The GUI's Save to file and Load from file use the
same JSON.

**GUI.** One form per config section, generated from the schema. Around the forms:

- a validation pane;
- a run panel with progress and cancel, through one `BackgroundJob`;
- results and plots, always off-screen;
- a study case table.

**Readability rules:**

- plain functions and plain data;
- no metaprogramming or mixin webs;
- explicit names;
- small modules;
- normal formatting, because squeezing lines is not a saving.

## API as built

### The flow

```text
config dict
-> validate_config        validation.py: every issue at once, plus the canonical config
-> build_problem          build.py: the legacy TopFarmProblem, built from the canonical config
-> evaluate / optimize    run.py: results in natural sign, with progress, cancel and timeout
-> save_run / studies     saved_runs.py, study.py
```

`TopFarmProject(config)` in [`project.py`](./project.py) runs the first two steps in its
constructor; its methods are thin calls into the others. The canonical config holds every
section and every key, with defaults filled in, so the build reads `config["model"]["wd"]`
directly and never checks again.

### Files

| File | What it holds |
|---|---|
| [`project.py`](./project.py) | `TopFarmProject`: constructor, `from_preset`, `from_saved`, `evaluate`, `evaluate_gradients`, `optimize`, `summary`, `plot`, studies |
| [`schema.py`](./schema.py) | `Field` (one config key), the value kinds, `check_section`, `Issue`, `ConfigError` |
| [`validation.py`](./validation.py) | `validate_config`, the design-variable, objective, optimizer and problem tables, and the rules across sections |
| [`models/__init__.py`](./models/__init__.py) | `OBJECTIVES`: objective name -> its model's fields, builder, direction and extra rules |
| [`models/pywake.py`](./models/pywake.py) | AEP, NPV, IRR; the site, turbine, wake-model and turbulence-model name tables |
| [`models/basic.py`](./models/basic.py) | quadratic test problem, custom Python models, AEP with load limits |
| [`models/network.py`](./models/network.py) | cable-network cost through OptiWindNet |
| [`models/multi_objective.py`](./models/multi_objective.py) | the weighted-sum and epsilon-constraint OpenMDAO groups |
| [`constraints.py`](./constraints.py) | `CONSTRAINTS`: constraint name -> fields and builder |
| [`optimizers.py`](./optimizers.py) | `OPTIMIZERS`: optimizer name -> library, options and builder |
| [`build.py`](./build.py) | `build_problem` and the lock around legacy `setup()` |
| [`run.py`](./run.py) | `Result`, natural sign, `evaluate`, `optimize` and its run hooks |
| [`saved_runs.py`](./saved_runs.py) | run folders (`config.json`, `state.json`, `result.json`; `optimize` adds `layout.png`) and loading them back |
| [`study.py`](./study.py) | `run_study` and the case builders |
| [`presets/`](./presets) | the preset configs as JSON files, and `load_preset` |
| [`help.py`](./help.py), [`summary.py`](./summary.py), [`plotting.py`](./plotting.py) | `show_help`, `project.summary()`, `project.plot()` and `project.animate()` (a GIF of the run), all read from the tables, the canonical config and the run history |
| [`__main__.py`](./__main__.py) | the CLI: `python -m topfarm.project validate|run config.json` |

The four tables (`OBJECTIVES`, `CONSTRAINTS`, `OPTIMIZERS`, and the section tables in
`validation.py`) are the schema: validation, `show_help`, the summary and the GUI forms all read
them.

### Where legacy TopFarm takes over

| Config section | Built in | Legacy object |
|---|---|---|
| `design_variables` | `design_vars_for_topfarm` ([`build.py`](./build.py)) | `TopFarmProblem` design vars: an array, or `(initial, lower, upper)` |
| objective `aep`, `npv`, `irr` | `build_aep` / `build_npv` / `build_irr` ([`models/pywake.py`](./models/pywake.py)) | `CostModelComponent(maximize=True)` around a PyWake `PropagateDownwind` |
| objective `quadratic` | `build_quadratic` ([`models/basic.py`](./models/basic.py)) | `DummyCost` |
| objective `custom` | `build_custom` | `CostModelComponent`, or a copy of your component |
| objective `aep_load` | `build_aep_load` | `AEPMaxLoadCostModelComponent` |
| objective `network_cost` | `build_network_cost` ([`models/network.py`](./models/network.py)) | `WFNComponent` with an OptiWindNet `MILPRouter` |
| multi-term `objective` | `build_cost_component` ([`models/__init__.py`](./models/__init__.py)) | `WeightedSumGroup` / `EpsilonConstraintGroup` around one legacy component per term |
| `constraints` | `build_constraints` ([`constraints.py`](./constraints.py)) | `SpacingConstraint` or `SpacingTypeConstraint`, `XYBoundaryConstraint`, `CircleBoundaryConstraint`, `MultiWFBoundaryConstraint`, `CapacityConstraint`; for `sgd`, one `DistanceConstraintAggregation` |
| `optimizer` | `build_driver` ([`optimizers.py`](./optimizers.py)) | `EasyScipyOptimizeDriver`, `DOEDriver`, `EasySimpleGADriver`, `EasyRandomSearchDriver`, `EasySGDDriver`, `EasyPyOptSparse*`, or your own driver object (`openmdao_driver`) |
| `problem` | `build_problem` | `TopFarmProblem(expected_cost=...)` |

`project.problem` is the live `TopFarmProblem`; every legacy method works on it. The parity tests
in [`integration/test_legacy_parity.py`](../tests/project_api/integration/test_legacy_parity.py)
check that presets give exactly what the same problem built by hand gives.

### Running

- **Natural sign.** TopFarm minimizes `cost`, and a maximized objective enters negated.
  `run.read_result` turns it back, so `Result.value` is the real AEP, NPV or IRR. A weighted sum
  is maximized only when all its terms are; otherwise it is minimized and maximized terms enter
  with a minus sign. `Result.objectives` holds each term's own value.
- **Every `optimize()` starts from the config's initial layout**, so repeated runs give the same
  result. `from_saved(folder)` starts from the saved final layout instead.
- **Every layout is computed.** Legacy `CostModelComponent` skips layouts whose constraint
  violation is above 1e5 and keeps its previous outputs; the builders switch that off
  (`use_constraint_violation=False`), so a result never pairs one layout with another's value.
- **Feasibility.** `Result.constraint_violation` is TopFarm's measure for spacing, boundary and
  capacity, plus how far the `aep_load` limits and the epsilon bounds are exceeded: 0 when
  everything holds, apart from rounding (a turbine on the boundary may give 1e-17).
  `Result.not_met` says in words which of them does not hold (an epsilon bound only beyond 1e-6
  of its size, or 1e-6 below 1: the optimizer's own tolerance), and a finished `optimize()`
  warns with it.
  `evaluate_gradients()` differentiates the objective (`cost`), not the
  penalised `final_cost` that GA, DOE and random search minimize.
- **Stopping.** `RunHooks` wraps `compute` and `compute_partials` of every cost-model component.
  When a stop is requested, the next evaluation raises `StopRequested`. Scipy catches it and
  carries on, so later evaluations get the last outputs again with zero gradients, which ends its
  loop fast. DOE would go on through every remaining sample, so `stop_doe_on_request` makes its
  generator stop. The result is the last finished evaluation, with `cancelled=True`; if none
  finished, its value is NaN and its state the initial layout. `plot()` draws the result's layout.
- **History.** `Result.history` has one entry per finished model evaluation (value, each term's
  value, constraint violation, layout), kept by the hooks; saved runs and plots read it. TopFarm's
  recorder (`project.problem.recorder`) is not used for this: it keys outputs by their last name,
  so the `cost` of each multi-objective term mixes with the combined `cost`.
- **Seeds.** With `seed` set, each run seeds `np.random` and `random` and restores them
  afterwards. Every run that seeds or uses an optimizer that draws random numbers holds
  `run.SEED_LOCK`, so threads cannot consume each other's random stream. The lock is re-entrant,
  so a progress callback may start another run in its own thread; it must not start a study with
  `workers > 1`, whose threads would wait for the lock forever. Custom functions that draw random
  numbers should use their own `np.random.default_rng()`.
- **Threads.** Legacy `TopFarmProblem.setup()` switches warnings to errors process-wide, so
  `build.SETUP_LOCK` lets one project build at a time. PyWake switches its numpy backend
  process-wide while it differentiates, so every PyWake call holds `models.pywake.PYWAKE_LOCK`.
  Threaded studies therefore help little for PyWake objectives, but stay correct.

### Rules and limits worth knowing

- `project.evaluate(state=None)` and `project.evaluate_gradients()` report in natural sign; the
  gradients are taken at the current layout (the legacy call linearizes at x = 0).
- The DOE generators are separate optimizer names: `doe_lhs`, `doe_uniform`,
  `doe_full_factorial`, `doe_list`. Every iterative optimizer takes `maxiter`.
- The scipy list is SLSQP, COBYLA, shgo (global; needs bounds), L-BFGS-B and Nelder-Mead. The
  other scipy methods silently ignore constraints, bounds or `maxiter`, or fail with TopFarm
  constraints. Giving constraints to L-BFGS-B or Nelder-Mead is a validation error.
- `sgd` combines `spacing` and the boundary into one aggregated constraint by itself.
- A `type` design variable takes `lower` and `upper` (type indices). Design variables have fixed
  units (metres and degrees).
- AEP, NPV and IRR give gradient-based optimizers exact derivatives from PyWake's automatic
  differentiation (NPV and IRR through the chain rule), about 4 times faster than finite
  differences on the IEA37 preset. `model.gradients = 'finite_difference'` switches back; it
  is required for GCL and Fuga, whose exact gradients PyWake gets wrong. `wind_farm_model`
  accepts a ready PyWake model, `turbulence_model` names one, and `n_cpu` is passed to PyWake.
  `deflection_model` and `shear_exponent` make the `yaw` and `z` design variables matter with
  named models, and `types` holds the turbine types fixed (a study then searches them).
- `xy_boundary` takes `exclusion_zones` (legacy `InclusionZone`/`ExclusionZone`, `multi_polygon`).
- `fixed_turbines` are neighbouring turbines whose wakes count but whose AEP does not. They need
  `gradients: 'finite_difference'`, because PyWake's exact gradient is of all turbines' AEP.
- `network_cost` keys sit directly in `model`, and the solver defaults to `ortools`, the one
  OptiWindNet installs.
- Optimizer limits found in the legacy drivers, now validation errors: `sgd` applies no
  design-variable bounds and follows only its first constraint, so it takes only `x` and `y`,
  without bounds, and not `aep_load`; `random_search` moves only `x`, `y` and `type`, and like
  DOE and GA it needs bounds, which `xy_boundary` and `circle_boundary` provide for x and y
  (`multi_wf_boundary` does not).
- Weighted-sum terms take an optional `scale`. `normalize` fills each missing one with the term's
  size at the initial layout, once, when the project is built, and stores it in `project.config`;
  so saved runs, warm starts and study cases divide by the same scales and stay comparable.
- `aep_load_gradient` returns one `(d_aep, d_loads)` pair per input key, in `input_keys` order
  (a single key may return the pair alone); the `loads` output takes the shape of `max_loads`.
- `aep_load` works only as a single objective, because its load limits are a post-constraint
  that a multi-objective group cannot pass on. A matrix of `max_loads` needs an optimizer with
  real constraints: the penalty of GA, DOE and random search cannot compare one.
- More validation rules from the legacy code: GA `bits` may only name continuous design variables
  (a continuous `type` would be rounded by PyWake but truncated by the capacity and spacing
  components); `multi_wf_boundary` groups must name every turbine exactly once, with one area per
  group; a ready `wind_farm_model` takes no `wake_model`; `discount_rate` must be above -1;
  `evaluate(state)` refuses names that are not design variables.
- Three settings are valid but warned about (`validation.check_warnings`): a seed on an optimizer
  that draws no random numbers, an AEP/NPV/IRR layout with neither a boundary nor x/y bounds,
  and a full-factorial grid of more than 100,000 layouts. `TopFarmProject` issues them as Python
  warnings; the CLI prints them.
- The CLI and GUI functions are `run_cli` and `run_gui`, not `main`, because the legacy
  `topfarm/tests/test_main.py` calls every module's `main()` as a demo.
- `plot()` returns an off-screen matplotlib figure; `animate(save="run.gif")` writes a GIF of the
  last run from its history.

## Common Workflows

One file list per workflow; the order is the reading order.

### API: build and run a project

1. `project.py` — the constructor and `optimize`
2. `build.py` — `build_problem`
3. `run.py` — `optimize`, `read_result` and the run hooks

### Validate a config

1. `validation.py` — `validate_config` and the rules across sections
2. `schema.py` — `check_section` and the value kinds
3. the table of the section in question: `models/`, `constraints.py` or `optimizers.py`

### Add an objective

1. a builder and its `Field` tuple in `models/` (`build(model, design, n_wt)` returns a TopFarm
   cost component whose `cost` output is minimized)
2. one `Objective(...)` row in `OBJECTIVES` in `models/__init__.py`
3. a test in `topfarm/tests/project_api/unit/test_project.py`

### Add a constraint or an optimizer

1. one row in `CONSTRAINTS` (`constraints.py`) or `OPTIMIZERS` (`optimizers.py`), with its
   builder next to it
2. a rule in `validation.check_combination` if it does not work with every optimizer

### CLI and saved runs

1. `__main__.py` — `validate` and `run`
2. `saved_runs.py` — what a run folder holds, and `load_saved_config`

## GUI as built

`python -m topfarm.project.gui` opens it in the browser (`--port`, default 5006, and
`--no-browser`); `--shortcut` saves a Windows Desktop shortcut to the same command, with this
Python and `gui/TopFarm.ico` (the logo's first turbine, with its wake and cable). `pn.serve`
serves it on localhost only, and Bokeh's websocket origin check lets only pages from that
address connect. The GUI cannot run Python: config files are plain data.

The page has a header and four tabs:

- **Header:** a project box (the name, Load from preset, Load from file, Save to file: the same
  JSON as config files), Run, Cancel, and "Show hints", which turns the hover
  hints on buttons and a few inputs off and on (the section ones are `SECTION_HINTS` in `sections.py`).
- **Setup:** the seven config sections on the left, the form of the chosen one in the middle, and
  on the right the Checks pane and the start layout with "Evaluate start layout". Each field's own
  issues show under it; each check links to its section.
- **Run:** a time limit and a save folder; live layout and objective plots; the result; "Save
  animation (GIF)"; "Start the next run from this result", which copies the result layout into
  the Setup start layout (and the normalize scales with it, so values stay comparable).
- **Study:** add cases (compare optimizers, sweep one setting, repeat with seeds, random starts,
  a blank case), edit a case's label or changes (JSON) in the table, then run them with a number
  of workers and an optional save folder. The table shows each case's status, value and time,
  and marks the best.
- **Help:** a topic picked from a grouped list (`help.TOPICS`) shows its `help_text` (what
  `show_help` prints); "Show the last run" shows `project_summary` of the last run; "Show the
  TopFarmProblem" builds the setup in the background and lists its OpenMDAO parts, driver and
  driver variables; "Show as Python" prints a script that builds the setup.

| File | What it holds |
|---|---|
| [`gui/app.py`](./gui/app.py) | `TopFarmApp`: the config dict, the header, the Setup tab, checks, preview, and `start_job` / `poll` / `lock` |
| [`gui/forms.py`](./gui/forms.py) | one widget per `Field` kind, parsing typed text, and `Form`, which writes edits into the config and shows each field's issues; `page` and `column` lay out every tab the same way |
| [`gui/sections.py`](./gui/sections.py) | the seven section builders, reading the field tables |
| [`gui/run_tab.py`](./gui/run_tab.py), [`gui/study_tab.py`](./gui/study_tab.py), [`gui/help_tab.py`](./gui/help_tab.py) | the Run, Study and Help tabs |
| [`gui/jobs.py`](./gui/jobs.py) | `BackgroundJob`: one call in a thread |
| [`gui/__main__.py`](./gui/__main__.py) | the launcher |

Rules the code keeps:

- **The config dict is the only state the forms edit.** Each edit writes into it and calls
  `refresh()`, which validates (0.1 ms) and updates the checks, the field lines, the section
  labels, the preview and the buttons. A change to which fields a section has (another
  optimizer, a constraint switched on, another objective mode) rebuilds that section.
- **Typed text is data:** JSON or a Python literal. Text that is neither is stored as text, so
  validation reports it like any other wrong value. An empty field removes the key, so its
  default applies.
- **Python-only settings** (functions, and ready objects such as `wind_farm_model`) are shown
  greyed out with "set it in code"; the objectives `custom` and `aep_load` cannot be picked.
- **Keys the tables do not know** (a typo in a loaded file, or the finance keys after switching
  from npv to aep) are listed with a Remove button.
- **One job at a time.** Run, Evaluate and Run study go through `BackgroundJob`. Its thread never
  touches a widget: it appends progress events and stores its result, and `poll()`, a periodic
  callback every 300 ms, hands them to the tab on the page's own thread. While a job runs, every
  editor is disabled: the forms, presets and loading, the run and study settings, and the case
  table. Cancel sets the job's cancel event, and so does closing the page.
- **Plots are drawn off-screen** (`plotting.new_figure`, Agg) and shown as PNG scaled to the
  width. The run's own thread draws the live plots and sends them as PNG bytes with its progress
  events: drawn on the page's thread, each drawing call waited for the optimizer to release the
  GIL, and the page froze for the whole run. Drawing pauses the optimizer, so the next drawing
  waits at least a second, and four times as long as the last one took.
- **No fixed widths:** rows are `FlexBox`es that wrap, and widgets only get minimum and maximum
  widths. The page works down to 420 px wide without sideways scrolling.

### GUI: change a form

1. `gui/sections.py`: the section's builder
2. `gui/forms.py`: `field_widget` for a new kind of field

A new field in a table appears in its form with no GUI change.

## Tests

- `topfarm/tests/project_api/unit/` — public behaviour: `test_validation.py`, `test_project.py`,
  `test_run.py`, `test_saved_runs_and_studies.py`, `test_help_and_wake_models.py`, and
  `test_gui.py`, which drives the GUI's widgets in Python (no server): it sets values, clicks
  buttons (`clicks += 1`), and after a job joins its thread and calls `poll()`.
- `topfarm/tests/project_api/integration/test_legacy_parity.py` — the API against hand-built
  legacy problems.
- `unit/test_user_guide.py` runs every python block of `docs/project_api/user_guide.md` in order;
  `test_help_and_wake_models.py` checks that the quick reference names every table entry.
- `topfarm/tests/project_api/notebooks/` — runs each notebook in `docs/notebooks/project_api/`
  and checks that it is stored without outputs (about four minutes).

## Folders

| Folder | Purpose |
|---|---|
| [`models/`](./models) | the objective table and its models |
| [`presets/`](./presets) | preset configs as JSON |
| [`gui/`](./gui) | the Panel GUI (see "GUI as built") |
