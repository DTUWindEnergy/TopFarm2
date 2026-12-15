"""The Study tab: one table of cases, each changing a few Setup settings, all optimized in one go."""

import copy
import html

import pandas as pd
import panel as pn

from ..models import objective_direction
from ..optimizers import OPTIMIZERS
from ..study import (apply_changes, best_row, compare_optimizers, multi_start, parameter_sweep, run_study,
                     seed_repeats)
from ..validation import errors, validate_config
from .forms import ERROR_STYLE, HELP_STYLE, OK_STYLE, column, page, parse, text_pane, to_text
from .sections import PYTHON_ONLY_OPTIMIZERS

COLUMNS = ["label", "changes", "status", "value", "seconds"]
KINDS = ("Compare optimizers", "Sweep one setting", "Repeat with seeds", "Random starts", "Blank case")


def setting_paths(value, path=""):
    """The dotted path of every setting in a canonical config, for the sweep's suggestions."""
    if isinstance(value, dict) and value:
        return [found for key, item in value.items() for found in setting_paths(item, f"{path}.{key}".strip("."))]
    return [path] if path else []


def row_status(row, is_best):
    if not row["ok"]:
        return f"error: {row['error']}"
    if is_best:
        return "best"
    return "cancelled" if row["cancelled"] else "done"


class StudyTab:
    def __init__(self, app):
        self.app = app
        self.cases = []   # {"label": ..., "changes": {dotted path: value}}, as study.run_study takes them
        self.rows = []    # the last study's result rows, one per case
        self.direction, self.done = "minimize", 0
        self.kind = pn.widgets.Select(label="Kind of cases", options=list(KINDS), value=KINDS[0], max_width=320,
                                      description="How the cases differ from the setup. Each case is one optimization.",
                                      sizing_mode="stretch_width")
        self.optimizers = pn.widgets.MultiChoice(label="Optimizers", sizing_mode="stretch_width",
                                                 options=[name for name in OPTIMIZERS if name not in PYTHON_ONLY_OPTIMIZERS])
        self.path = pn.widgets.AutocompleteInput(label="Setting", placeholder="e.g. constraints.spacing.min_spacing",
                                                 case_sensitive=False, min_characters=1, restrict=False,
                                                 sizing_mode="stretch_width")
        self.values = pn.widgets.TextInput(label="Values", placeholder="e.g. [260, 400, 520]",
                                           sizing_mode="stretch_width")
        self.seeds = pn.widgets.TextInput(label="Seeds", placeholder="e.g. [1, 2, 3]", sizing_mode="stretch_width")
        self.starts = pn.widgets.TextInput(label="Number of random start layouts", value="5",
                                           sizing_mode="stretch_width")
        self.start_seed = pn.widgets.TextInput(label="Seed for drawing them", placeholder="optional",
                                               sizing_mode="stretch_width")
        self.inputs = {KINDS[0]: [self.optimizers], KINDS[1]: [self.path, self.values], KINDS[2]: [self.seeds],
                       KINDS[3]: [self.starts, self.start_seed], KINDS[4]: []}
        self.input_area = pn.Column(*self.inputs[KINDS[0]], sizing_mode="stretch_width")
        self.kind.param.watch(lambda event: setattr(self.input_area, "objects", self.inputs[event.new]), "value")
        self.add_button = pn.widgets.Button(label="Add cases", description="Add these cases to the Cases table.")
        self.add_button.on_click(self.add)
        self.message = text_pane("")
        self.table = pn.widgets.Tabulator(self.frame(), show_index=False, selectable="checkbox",
                                          editors={"status": None, "value": None, "seconds": None},
                                          layout="fit_data_stretch", sizing_mode="stretch_width")
        self.table.on_edit(self.edited)
        self.remove_button = pn.widgets.Button(label="Remove selected cases",
                                               description="Remove the cases ticked in the table.")
        self.remove_button.on_click(self.remove)
        self.workers = pn.widgets.IntInput(label="Workers", value=1, start=1, max_width=160,
                                           sizing_mode="stretch_width")
        self.folder = pn.widgets.TextInput(label="Save every case to a folder", placeholder="optional",
                                           sizing_mode="stretch_width")
        self.run_button = pn.widgets.Button(label="Run study", color="primary",
                                            description="Optimize each case; the table shows the results, best marked.")
        self.run_button.on_click(app.idle(self.run))
        self.status = text_pane("")
        self.layout = page(
            "Optimize the Setup config once per case. Each case changes a few settings, named by their dotted "
            "path; edit a cell to change a case.",
            column("Add cases", self.kind, self.input_area, self.add_button, self.message,
                   min_width=280, max_width=340),
            column("Cases", self.table, self.remove_button, main=True, min_width=360),
            column("Run the study", self.workers, self.folder,
                   text_pane("PyWake runs one evaluation at a time, so more workers only speed up studies of "
                             "objectives without PyWake (network_cost, quadratic).", HELP_STYLE),
                   self.run_button, self.status, min_width=280, max_width=340))

    def new_cases(self):
        """The cases the add-case inputs describe; raises ValueError with what is missing."""
        kind = self.kind.value
        if kind == "Compare optimizers":
            if not self.optimizers.value:
                raise ValueError("Pick at least one optimizer.")
            return compare_optimizers(self.optimizers.value)
        if kind == "Sweep one setting":
            values = parse(self.values.value)
            if not self.path.value.strip() or not isinstance(values, list) or not values:
                raise ValueError("Give the setting's dotted path and a list of values.")
            return parameter_sweep(self.path.value.strip(), values)
        if kind == "Repeat with seeds":
            seeds = parse(self.seeds.value)
            if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
                raise ValueError("Give the seeds as a list of whole numbers, e.g. [1, 2, 3].")
            return seed_repeats(seeds)
        if kind == "Random starts":
            count, seed = parse(self.starts.value), parse(self.start_seed.value)
            if not isinstance(count, int) or count < 1 or not (seed is None or isinstance(seed, int)):
                raise ValueError("Give the number of start layouts, and a whole-number seed or nothing.")
            if errors(self.app.issues):
                raise ValueError("Fix the Setup errors first: the start layouts are drawn inside its boundary.")
            return multi_start(self.app.canonical, count, seed)
        return [{"label": f"case {len(self.cases) + 1}", "changes": {}}]

    def add(self, event):
        try:
            cases = self.new_cases()
        except ValueError as exc:
            self.message.object, self.message.styles = html.escape(str(exc)), ERROR_STYLE
            return
        self.message.object = ""
        self.cases += cases
        self.show(new_cases=True)

    def edited(self, event):
        case = self.cases[event.row]
        if event.column == "label":
            case["label"] = str(event.value)
        elif event.column == "changes":
            changes = parse(str(event.value))
            if isinstance(changes, dict):
                case["changes"] = changes
            else:
                self.message.object = "Changes must be a dict of dotted path -> value, e.g. {\"seed\": 1}."
                self.message.styles = ERROR_STYLE
        self.show(new_cases=True)

    def remove(self, event):
        selected = set(self.table.selection)
        self.cases = [case for index, case in enumerate(self.cases) if index not in selected]
        self.show(new_cases=True)

    def run(self, event):
        if not self.cases:
            self.status.object = "Add cases first."
            return
        config, cases = copy.deepcopy(self.app.config), copy.deepcopy(self.cases)
        workers, folder = self.workers.value or 1, self.folder.value.strip() or None
        canonical = self.app.canonical
        self.direction = objective_direction(canonical["objective"], canonical["model"])
        self.rows, self.done = [], 0
        self.status.object, self.status.styles = f"Running {len(cases)} cases…", {}
        self.app.start_job(lambda progress, cancel_event: run_study(config, cases, folder, workers, progress,
                                                                    cancel_event),
                           self.progress, self.finished)

    def progress(self, events):
        self.done += len(events)
        self.status.object = f"{self.done} of {len(self.cases)} cases done."

    def finished(self, rows, error):
        if error:
            self.status.object, self.status.styles = html.escape(error), ERROR_STYLE
            return
        self.rows = rows
        ran = sum(row["ok"] for row in rows)
        best = best_row(rows, self.direction)
        summary = f"{ran} of {len(rows)} cases ran."
        self.status.object = html.escape(summary + (f" Best: {best['label']}." if best else ""))
        self.status.styles = OK_STYLE
        self.show()

    def statuses(self):
        if self.rows:
            best = best_row(self.rows, self.direction)
            return [row_status(row, row is best) for row in self.rows]
        statuses = []
        for case in self.cases:
            try:
                found = [str(issue) for issue in errors(validate_config(apply_changes(self.app.config,
                                                                                      case["changes"]))[0])]
            except Exception as exc:  # a path that runs through a list, e.g. objective.terms.0
                found = [f"cannot apply the changes: {type(exc).__name__}: {exc}"]
            statuses.append(f"error: {found[0]}" if found else "ready")
        return statuses

    def frame(self):
        statuses = self.statuses()
        data = []
        for index, case in enumerate(self.cases):
            row = self.rows[index] if self.rows else {}
            value, seconds = row.get("value"), row.get("seconds")
            data.append({"label": case["label"], "changes": to_text(case["changes"]), "status": statuses[index],
                         "value": None if value is None else float(f"{value:.6g}"),
                         "seconds": None if seconds is None else round(seconds, 1)})
        return pd.DataFrame(data, columns=COLUMNS)

    def show(self, new_cases=False):
        """Redraw the table; after a change to the cases, the last study's results no longer fit."""
        if new_cases:
            self.rows = []
        self.table.value = self.frame()
        self.table.selection = []

    def refresh(self, canonical):
        self.path.options = setting_paths(canonical)
        if not self.rows:
            self.show()

    def lock(self, locked):
        for widget in (self.kind, self.add_button, self.remove_button, self.workers, self.folder, self.optimizers,
                       self.path, self.values, self.seeds, self.starts, self.start_seed):
            widget.disabled = locked
        self.table.disabled = locked
