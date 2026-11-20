# Master Prompt: Build A High-Level API And Matching GUI For TopFarm

Use this prompt when you want an agent to inspect a plain TopFarm repository and build the kind of
high-level API and local GUI that lives in `topfarm/project/`: one plain config, checked in one
pass, run through the legacy `TopFarmProblem`, with a browser GUI over the same config.

## How To Use

- Give the full prompt below as the implementation brief, with any screenshots or workflows you
  care about.
- Ask the agent to implement code, tests and docs end to end.
- Every requirement carries a tag:
  - **`[MUST]`**: behaviour, contract or safety. The acceptance criteria test these; they transfer
    unchanged to any variant.
  - **`[SUGGESTED]`**: the shape this repository chose (names, files, counts). Keep the
    "Invariant:" sentence next to it; change the shape freely.

## Copy-Paste Prompt

```text
Please inspect the existing TopFarm repository and build a high-level project API and a matching
local GUI on top of it, as a package `topfarm.project`.

Goal: make TopFarm usable from one small plain config, readable by an intermediate Python
programmer, with no silently ignored setting and a verified path back to the legacy API. Legacy
code outside the new package is read-only: build its classes, never edit or reimplement them.

== Tags ==

[MUST] behaviour, contract or safety; acceptance-tested.
[SUGGESTED] a name, path or count; keep its "Invariant:" sentence if you change it, and say so.

== One config ==

[MUST] Everything speaks ONE config: the API, the GUI, the CLI and saved runs. It is plain data
(a dict that can be saved as JSON); Python objects (functions, PyWake objects, ready components)
are allowed only when the config is built in Python. A config never carries code to execute.

[SUGGESTED] Seven sections: `design_variables` (x and y required; z, type, yaw optional; each
`{"initial": [...], "lower": ..., "upper": ...}` with bounds as one number or one per turbine),
`objective` (a name, or `{"method": "weighted_sum" | "epsilon_constraint", "terms": [...]}`),
`model` (the keys the objective reads; no model name: the objective decides the model),
`constraints` (`{name: settings}`), `optimizer` (`{"name", "options"}`, default SLSQP),
`problem` (`expected_cost`) and `seed`. Invariant: one shape everywhere; re-cut it everywhere.

[SUGGESTED] A facade `TopFarmProject(config)` (or keyword sections) validates and builds in its
constructor; `from_preset`, `from_saved`, `evaluate`, `evaluate_gradients`, `optimize`, `summary`,
`plot`, `animate`, `smart_start`, `run_study` and the study shortcuts; `project.config` is the canonical config
and `project.problem` the legacy problem. Invariant: no lazy or half-built projects.

== The name tables are the schema ==

[MUST] Each objective, constraint and optimizer is one row in a table that lists its keys as
`Field(name, kind, help, required, default, choices)` and the builder of its legacy object.
Validation, help text, summaries and the GUI forms all read these tables; adding a row adds it
everywhere, with no GUI change. Optimizer rows also say what they honour: constraints natively,
as a penalty, aggregated (SGD) or not at all; integer variables; random numbers; bounds needed.
[SUGGESTED] `OBJECTIVES` in `models/__init__.py`, `CONSTRAINTS` in `constraints.py`,
`OPTIMIZERS` in `optimizers.py`, section tables in `validation.py`, `Field` and the one checker
in `schema.py`. Invariant: one table per name list, no second copy of any key list.

== Checks: fail fast, all at once, each with a fix ==

[MUST] One function, `validate_config(config) -> (issues, canonical)`, finds every problem in one
pass. An issue is `(path, message, fix, level)`, e.g. `model.wind_turbin: unknown key. Fix: Did
you mean 'wind_turbines'?`. Unknown keys are errors (with a close-match suggestion). Rules that
span sections run only when every section is valid on its own. `canonical` fills in every
default. The constructor raises `ConfigError` (a ValueError carrying `.issues`) when any issue
is an error, and warns for each warning (valid but probably unintended, e.g. a seed given to an
optimizer that draws no random numbers). Nothing else in the code re-checks the config.

[MUST] Refuse every combination that legacy TopFarm would silently ignore or misread, with a
fix. Examples found in this repository: constraints given to an optimizer that ignores them;
an epsilon constraint without native constraints; SGD with anything but one spacing and one
boundary, with bounds, or with variables other than x/y; a `type` design variable without an
integer optimizer; GA `bits` naming `type`; sampling optimizers without bounds (an xy or circle
boundary counts for x and y); exact gradients where PyWake's are wrong (GCL, Fuga) or with fixed
neighbour turbines; a multi-farm boundary that does not name every turbine exactly once.

== Semantics the implementer must not invent ==

All [MUST]. Every wrapper around an optimizer faces these questions; answer them once.

(a) Natural sign. TopFarm minimizes `cost`; legacy `CostModelComponent(maximize=True)` negates
internally, so model functions return the positive value and never negate. The facade reports
every value in its natural sign: AEP, NPV and IRR positive, costs as costs. The direction comes
from the objective table, never from the sign of a number. A weighted sum is maximized only when
all its terms are; an epsilon constraint follows its first term; each term's own value is
reported too. Values read from `project.problem` are TopFarm's raw, signed costs.

(b) Results. `evaluate()` and `optimize()` return one `Result`: `value`, `objectives` (per term),
`state` (the layout), `constraint_violation` (0 when spacing, boundary, capacity, load limits and
epsilon bounds hold, up to rounding), `history` (one row per evaluation), `seconds`, `cancelled`,
`timed_out`. Every `optimize()` starts from the config's initial layout.

(c) Every layout is computed. Legacy `CostModelComponent` skips layouts whose constraint
violation is above 1e5 and keeps its previous outputs; switch that off
(`use_constraint_violation=False`) or a result pairs one layout with another's value.

(d) Stopping. Scipy and OpenMDAO's DOE driver swallow exceptions raised in the model. So: wrap
`compute` and `compute_partials` of every component of the cost model; at the first evaluation
after a stop request raise once, then return the last outputs with zero partials, which ends the
driver's loops fast; wrap the DOE generator so it stops drawing; take `cancelled` from your own
flag, never from a caught exception; return the last finished evaluation (NaN and the initial
layout if none finished); restore the patched methods and detach the driver's recorders in a
`finally`. The same hooks keep the history and report progress.

(e) Progress. `progress(event)` gets `{"evaluation", "value", "state"}` after each objective
evaluation, on the thread running the driver. A GUI may only store it there.

(f) Seeds and threads. A seed reseeds `np.random` and `random` for the run and restores them
after. Runs that seed or use a random optimizer hold one re-entrant lock, so threads cannot
consume each other's random stream. PyWake's automatic differentiation switches numpy's backend
for the whole process: one lock around every PyWake call. Building a `TopFarmProblem` toggles
warnings process-wide: one lock around the build.

(g) Gradients. Exact gradients by default: PyWake's autograd for AEP, and the chain rule through
AEP for NPV and IRR (implicit differentiation for IRR). Finite differences where exact ones are
wrong or unavailable, chosen by a model key, never silently.

(h) Normalized weighted sums. A term without a scale gets its size at the initial layout, once,
and the scale is stored in the config, so saved runs, warm starts and study cases divide by the
same numbers.

(i) Saved runs. `optimize(save_dir=...)` writes `config.json` (canonical), `state.json` (final
layout), `result.json` (values and history) and `layout.png`. Python objects are written as a
marker; `from_saved(folder, warm_start=True)` refuses such a config and names each path, and
otherwise starts from the saved layout (or the original one with `warm_start=False`).

== Studies and the command line ==

[MUST] A study optimizes one config once per case; a case is `{"label", "changes": {"dotted.path":
value}}`, each case builds its own project, a failing case gets an error row and the others go
on, and the result is one row per case (label, ok, cancelled, value, objectives, state, seconds,
error, folder). Threads, not processes (configs may hold Python objects); with `workers > 1`,
PyWake still runs one evaluation at a time. [SUGGESTED] shortcuts `compare_optimizers`,
`parameter_sweep`, `seed_repeats`, `multi_start` (random starts inside the boundary and bounds).

[MUST] A CLI validates and runs config files: `validate` lists every issue and exits non-zero on
errors; `run` saves the run folder and stops at `--timeout` with the last finished evaluation.
[SUGGESTED] `python -m topfarm.project validate|run config.json`. Name its function anything but
`main`, and the GUI launcher's too: the legacy `topfarm/tests/test_main.py` calls every `main()`.

== The bridge to legacy ==

[MUST] One build function hands each section to legacy code: design variables to the
`TopFarmProblem` design_vars form, the objective to a legacy cost component (or an OpenMDAO
group for several terms), constraints to `topfarm.constraint_components`, the optimizer to the
Easy* drivers or OpenMDAO's DOEDriver. Document that map. A parity test suite builds the same
problems by hand from legacy classes and checks equal values and layouts. `project.problem` is
the live legacy problem.

== GUI ==

[MUST] A local GUI that edits the same config, one form per section, generated from the tables:
the config dict is the only state the forms edit; every edit is written into it and checked at
once with `validate_config`, and each field shows its own issues. Text typed into a field is
parsed as JSON or a Python literal, and text that is neither is kept as text so the check
reports it. Settings only Python can set are shown but cannot be edited. Keys the tables do not
know get a Remove button. Save and Load read and write the same JSON as config files.

[MUST] Slow work (run, evaluate, study) goes through one background-job class: its thread never
touches a widget; it stores progress events and the result, and a periodic callback on the
page's own thread reads them. One job at a time; while it runs, every editor is locked; Cancel
sets the job's cancel event, and so does closing the page.

[MUST] Plots are drawn off-screen (a matplotlib `Figure` with an Agg canvas, never pyplot) and
shown as images; live plots are throttled so drawing does not slow the optimizer. No fixed
widths inside flex rows: wrapping rows and minimum/maximum widths only.

[MUST] The GUI serves localhost only, and only pages from that address may open its websocket.
It cannot run Python from a file, because configs carry no code.

[SUGGESTED] Panel, served with `pn.serve`; four tabs: Setup (section list, form, Checks pane,
start-layout preview, "Evaluate start layout"), Run (time limit, save folder, live layout and
objective plots, result, GIF, "Start the next run from this result"), Study (an editable table
of cases, added by optimizer comparison, sweep, seeds, random starts or by hand) and Help (the
help text of any name, the last run, the built problem's parts, the setup as a Python script).
About 1,300 lines in eight modules.

== Legacy reality notes (verified in this repository; re-check before relying on them) ==

- `CostModelComponent(maximize=True)` negates internally (cost_factor -1); its default
  `use_constraint_violation` skips layouts with violation above 1e5 (see (c)).
- TopFarm's recorder keys outputs by their last name segment, so in a multi-objective group each
  term's `cost` collides with the combined `cost`; keep the history in your own hooks.
- `EasyScipyOptimizeDriver` accepts only SLSQP and COBYLA: build it as SLSQP and set
  `driver.options["optimizer"]` afterwards. TNC ignores `maxiter`; L-BFGS-B and Nelder-Mead
  ignore constraints.
- `XYBoundaryConstraint` and `CircleBoundaryConstraint` set design-variable limits for x and y;
  `MultiWFBoundaryConstraint` does not. The SGD driver ignores bounds and follows only its first
  constraint, so it needs spacing and boundary aggregated into one.
- The GA driver treats variables without `bits` as integers.
- `TopFarmProblem.optimize()` detaches its recorder only when it ends normally.
- NPV and IRR have no legacy class: compute them from AEP (`numpy_financial` for IRR) and wrap
  them in `CostModelComponent`. The OptiWindNet network component needs `objective = True` set
  after construction; OptiWindNet ships only the ortools solver.
- pyoptsparse drivers may exist as classes without pyoptsparse installed; probe for pyoptsparse
  itself.

== Quality bar ==

[MUST] Any common workflow can be followed by reading at most 2-3 files. Plain functions and
plain data; no metaprogramming, `__getattr__` tricks or mixin webs; explicit names; small modules;
comments only for a non-obvious why.

[MUST] Tests of public behaviour: validation, the facade, runs (every optimizer on a quick
problem), saved runs and studies, help, every wake model, the parity suite, the GUI driven
through its widgets without a server, and an executable user guide (every python block runs in
order). Pin the traps above, each with a test.

[MUST] Docs: a task-ordered user guide (executable), a one-page quick reference, an architecture
map with the legacy map and a file list per workflow, and tutorial notebooks.

Working style: inspect the repository first; do the work end to end; state assumptions, and
every [SUGGESTED] item you deviated from.

== Acceptance criteria ==

- A config can be built, checked, run, saved and reloaded through the API, the CLI and the GUI.
- A wrong config lists every problem with its path and a fix; unknown keys never pass.
- Every reported value is in its natural sign; a maximized objective reads positive everywhere.
- Cancel and timeout stop a gradient driver and a DOE driver at the next evaluation and return
  the last finished one; patched methods are restored and no recorder stays attached.
- Seeded runs are reproducible, also with studies in threads.
- The parity suite matches hand-built legacy problems for every preset.
- The GUI checks as you type, locks its editors during a run, cancels, and serves localhost only.
- The unit tests, the parity tests, the executable user guide and the notebooks pass.
```

## Adapting This Prompt

The `[MUST]` items transfer to any variant and any base library: one config, the tables as the
schema, the single check with fixes, the semantics section, the legacy bridge with its parity
tests, and the GUI's threading and safety rules. The `[SUGGESTED]` items are where you
customize: names, sections, the list of models and optimizers, the GUI's tabs. The legacy
reality notes are TopFarm-specific: replace them with your library's traps. State your
deviations at the top of the edited prompt, so the agent does not mix two designs.
