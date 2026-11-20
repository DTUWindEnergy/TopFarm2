# gui/ — file index

The TopFarm GUI: `python -m topfarm.project.gui` opens it in your browser. It edits the same
config that `TopFarmProject` takes, one form per section, generated from the field tables. How
it works and the rules it keeps: "GUI as built" in [`../ARCHITECTURE.md`](../ARCHITECTURE.md).

- [`app.py`](./app.py) — `TopFarmApp`: the config dict, the header (with the "Show hints" box), the
  Setup tab (sections, checks, start layout), and the one background job at a time (`start_job`,
  `poll`, `lock`).
- [`forms.py`](./forms.py) — one widget per `Field`, parsing typed text into data, and `Form`, which
  writes edits into the config and shows each field's issues; also `page` and `column`, which lay out
  every tab the same way (a grey line saying what it is for, then titled boxes side by side).
- [`sections.py`](./sections.py) — the seven Setup sections, built from the field tables.
- [`run_tab.py`](./run_tab.py) — the Run tab: live progress, the result, the GIF, the next run.
- [`study_tab.py`](./study_tab.py) — the Study tab: the case table and running it.
- [`help_tab.py`](./help_tab.py) — the Help tab: `show_help` for a topic picked from a grouped list,
  the last run's summary, the parts of the built TopFarmProblem, and the setup as a Python script.
- [`jobs.py`](./jobs.py) — `BackgroundJob`: one call in a thread, read by a periodic callback.
- `TopFarm_logo.svg` — the header logo, a copy of `docs/_static/TopFarm_logo.svg`.
- [`__main__.py`](./__main__.py) — the launcher (`--port`, `--no-browser`, `--shortcut` for a Desktop icon,
  [`TopFarm.ico`](./TopFarm.ico)); localhost only.

Tests: `topfarm/tests/project_api/unit/test_gui.py`.
