"""The Run tab: optimize the Setup config in the background with live progress, then show the result."""

import copy
import html
import io
import tempfile
import time
from pathlib import Path

import numpy as np
import panel as pn

from ..models import objective_direction
from ..plotting import draw_layout, new_figure, png_bytes
from ..project import TopFarmProject
from ..schema import is_number
from .forms import (ERROR_STYLE, HELP_STYLE, LEVEL_STYLES, OK_STYLE, column, page, parse, set_path, text_pane,
                    title)

REDRAW_SECONDS = 1.0


def history_figure(values, direction):
    figure, ax = new_figure()
    figure.set_size_inches(6, 3.5)
    ax.plot(np.arange(1, len(values) + 1), values, color="tab:blue", linewidth=1.2)
    ax.set_xlabel("evaluation")
    ax.set_ylabel(f"objective ({direction}d)")
    ax.grid(alpha=0.3)
    return figure


def live_plots(canonical, direction, values, state):
    """The layout and the history so far, as PNG bytes."""
    figure, ax = new_figure()
    draw_layout(ax, canonical, state)
    ax.set_title(f"evaluation {len(values)}: {values[-1]:.6g}")
    return png_bytes(figure), png_bytes(history_figure(values, direction))


def keep_normalize_scales(objective, run_objective):
    """Copy the scales normalize measured at the run's start into the config's terms that have none.

    Without them the next run would measure new scales at its new start, and the two runs' values
    would not be comparable.
    """
    if not (isinstance(objective, dict) and objective.get("normalize") and isinstance(run_objective, dict)):
        return
    terms = objective.get("terms") or []
    if [term.get("name") for term in terms if isinstance(term, dict)] != [t["name"] for t in run_objective["terms"]]:
        return  # the objective changed since the run
    for term, run_term in zip(terms, run_objective["terms"]):
        if term.get("scale") is None:
            term["scale"] = run_term["scale"]


def plot_pane(**options):
    """A pane for png_bytes(figure); scale_width keeps its aspect without a fixed size."""
    return pn.pane.PNG(None, sizing_mode="scale_width", min_width=300, max_width=480, **options)


class RunTab:
    def __init__(self, app):
        self.app = app
        self.project = None          # the last run's TopFarmProject
        self.canonical, self.direction = None, "minimize"
        self.values, self.started = [], 0.0
        self.timeout = pn.widgets.TextInput(label="Stop after (seconds)", placeholder="no limit",
                                            description="Time limit. The run then stops with the last layout it tried.",
                                            sizing_mode="stretch_width")
        self.folder = pn.widgets.TextInput(label="Save the run to a folder", placeholder="optional, e.g. runs/first",
                                           sizing_mode="stretch_width")
        self.status = text_pane("Press Run to optimize the Setup config.")
        self.next_button = pn.widgets.Button(label="Start the next run from this result", disabled=True,
                                             description="Use this result's layout as the start layout in Setup.",
                                             sizing_mode="stretch_width")
        self.next_button.on_click(self.start_from_result)
        self.gif = pn.widgets.FileDownload(callback=self.gif_file, filename="run.gif", disabled=True,
                                           label="Save animation (GIF)", sizing_mode="stretch_width")
        self.layout_plot, self.history_plot = plot_pane(), plot_pane()
        side = column("Settings", self.timeout, self.folder,
                      text_pane("The folder gets config.json, state.json, result.json and layout.png. A relative "
                                "path starts in the folder the GUI was started from.", HELP_STYLE),
                      title("Result"), self.status, self.next_button, self.gif, min_width=280, max_width=380)
        self.layout = page("Press Run at the top to optimize the setup. The run's progress and result show here.", side,
                           column("Layout", text_pane("The turbines and the path each one took.", HELP_STYLE),
                                  self.layout_plot, min_width=320, max_width=500),
                           column("Objective", text_pane("Its value after each evaluation.", HELP_STYLE),
                                  self.history_plot, min_width=320, max_width=500))

    def run(self):
        timeout = parse(self.timeout.value)
        if timeout is not None and not (is_number(timeout) and timeout > 0):
            self.show_status("Stop after must be a number of seconds above 0, or empty.", ERROR_STYLE)
            return
        config, folder = copy.deepcopy(self.app.config), self.folder.value.strip() or None
        self.canonical = copy.deepcopy(self.app.canonical)
        self.direction = objective_direction(self.canonical["objective"], self.canonical["model"])
        canonical, direction = self.canonical, self.direction
        self.project, self.values, self.started = None, [], time.perf_counter()
        self.layout_plot.object = self.history_plot.object = None
        self.show_status("Building the problem…")

        def work(progress, cancel_event):
            values, next_draw = [], 0.0

            def report(event):
                # Drawn here: in the page's thread, every drawing call would wait for this thread to release the GIL.
                # The drawing pauses the run, so the next one waits four times as long as this one took.
                nonlocal next_draw
                values.append(event["value"])
                began = time.perf_counter()
                if began >= next_draw:
                    event = {**event, "plots": live_plots(canonical, direction, values, event["state"])}
                    next_draw = time.perf_counter() + max(REDRAW_SECONDS, 4 * (time.perf_counter() - began))
                progress(event)

            project = TopFarmProject(config)
            project.optimize(save_dir=folder, progress=report, cancel_event=cancel_event, timeout=timeout)
            return project

        self.app.start_job(work, self.progress, self.finished)

    def progress(self, events):
        self.values += [event["value"] for event in events]
        best = np.nanmax(self.values) if self.direction == "maximize" else np.nanmin(self.values)
        self.show_status(f"Evaluation {len(self.values)}, best so far {best:.6g}, "
                         f"{time.perf_counter() - self.started:.1f} s")
        plots = [event["plots"] for event in events if "plots" in event]
        if plots:
            self.layout_plot.object, self.history_plot.object = plots[-1]

    def finished(self, project, error):
        if error:
            self.show_status(error, ERROR_STYLE)
            return
        self.project, result = project, project.result
        lines = [f"Objective ({self.direction}d): {result.value:.6g}"]
        if len(result.objectives) > 1:
            lines += [f"{name}: {value:.6g}" for name, value in result.objectives.items()]
        if np.isnan(result.constraint_violation):
            lines.append("Constraints: not evaluated")
        else:
            lines += [f"Not met: {text}" for text in result.not_met] or ["Constraints: all hold"]
        lines.append(f"{len(result.history)} evaluations in {result.seconds:.1f} s")
        if result.cancelled:
            lines.append("Stopped by the time limit." if result.timed_out else "Cancelled.")
        if self.folder.value.strip():
            lines.append(f"Saved to {self.folder.value.strip()}")
        warn = result.cancelled or result.not_met
        self.show_status("\n".join(lines[1:]), LEVEL_STYLES["warning"] if warn else OK_STYLE)
        self.status.object = f"<b>{html.escape(lines[0])}</b><br>{self.status.object}"
        self.layout_plot.object = png_bytes(project.plot())
        self.history_plot.object = png_bytes(history_figure([row["value"] for row in result.history], self.direction))
        self.next_button.disabled, self.gif.disabled = False, not result.history

    def start_from_result(self, event):
        config = self.app.config
        for name, values in self.project.result.state.items():
            set_path(config, ("design_variables", name, "initial"), np.asarray(values).tolist())
        keep_normalize_scales(config.get("objective"), self.project.config["objective"])
        self.app.show_section(self.app.section)
        self.show_status("The Setup start layout is now this result's layout.")

    def gif_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.gif"
            self.project.animate(path)
            return io.BytesIO(path.read_bytes())

    def show_status(self, text, style=None):
        self.status.object = html.escape(text).replace("\n", "<br>")
        self.status.styles = style or {}

    def lock(self, locked):
        self.timeout.disabled = self.folder.disabled = locked
        self.next_button.disabled = locked or self.project is None
        self.gif.disabled = locked or self.project is None or not self.project.result.history

    def clear(self):
        self.project = None
        self.layout_plot.object = self.history_plot.object = None
        self.show_status("Press Run to optimize the Setup config.")
        self.lock(False)
