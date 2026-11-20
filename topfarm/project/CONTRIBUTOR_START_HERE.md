# TopFarm Project — Start Here

This is the single entry point for contributors to `topfarm.project`, the
high-level API and GUI layer built on top of legacy TopFarm.

Users (people running optimizations, not changing the code) start at
[`docs/project_api/user_guide.md`](../../docs/project_api/user_guide.md) instead.

Read this file first. Then:

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — the one map: the flow, the files, the
  legacy map, and the file list for every common workflow.

## The Main Principle

**A developer should be able to follow any common workflow by reading at most
2-3 files.**

This is the standard for evaluating new code, refactors, naming, module
boundaries, and documentation. If a normal workflow requires jumping across
many files, mixins, helpers, or layers, treat that as a design problem and
simplify it.

Supporting rules:

- Keep all active work inside `topfarm/project/`.
- Legacy code outside `topfarm/project/` is read-only reference material: read
  it to understand behavior, but do not edit it. If a problem is rooted in
  legacy code, solve it here through adapters, validation, or docs.
- Prefer small files with one clear job, plain-English names, and obvious data
  flow over clever abstractions and hidden state changes.
- Plain functions and plain data; no metaprogramming or mixin webs.

## The One Thing To Remember

Everything revolves around one plain config:

`design_variables`, `objective`, `model`, `constraints`, `optimizer`, `problem`, `seed`

`TopFarmProject(config)` validates it, builds the legacy `TopFarmProblem`, and
runs it. Each objective, constraint and optimizer is one row in a table that
lists its keys, so validation, help and the GUI forms read the same table.

## Your First Day: Reading Order

1. This file, then the "API as built" section of [`ARCHITECTURE.md`](./ARCHITECTURE.md).
2. Run a preset:
   `TopFarmProject.from_preset("aep_layout_basic").optimize()`, and print
   `project.summary()`.
3. [`project.py`](./project.py), then [`validation.py`](./validation.py) and
   [`build.py`](./build.py) — how a config becomes a runnable problem.
4. One table row end to end: `"aep"` in [`models/__init__.py`](./models/__init__.py)
   and its builder in [`models/pywake.py`](./models/pywake.py).
5. [`run.py`](./run.py) — natural sign, and how a run is stopped.

With a task in hand, skip this and use the "Common Workflows" file lists in
ARCHITECTURE.

## Tests

Run the project API suite after every non-trivial change:

```bash
# macOS (repo venv)
.venv/bin/python -m pytest topfarm/tests/project_api/ --no-cov -q
# Windows (in the activated conda env)
python -m pytest topfarm/tests/project_api/ --no-cov -q
```

## Starting The GUI

`python -m topfarm.project.gui` opens it in your browser (Ctrl+C stops it). It needs
Panel: `pip install "topfarm[gui]"`. How it works: "GUI as built" in
[`ARCHITECTURE.md`](./ARCHITECTURE.md).

## Code Conventions

- Comments only where the why is not obvious. Docstrings are one short line, longer only to
  state a contract such as a sign convention or a threading rule.
- Prefer editing an existing file to creating a new one.
- Maximized objectives return `+value`: `CostModelComponent(maximize=True)` negates it.
  Weights live only in the multi-objective group; the API reports values in natural sign.
- GUI: widgets change only on the page's thread; slow work runs in a `gui/jobs.py`
  `BackgroundJob`, read by the app's `poll()`.
- GUI: a Select's "not set" option is `""`, not `None`.
- GUI: never set Panel `width=` on a widget inside a CSS flex container.

## Before Merging A Change

1. Can a new contributor find the main entry point quickly?
2. Can they trace the affected workflow by reading only 2-3 files?
3. Did the work stay inside `topfarm/project/`?
4. Are the docs still accurate?

If any answer is "no", the change needs another pass.
