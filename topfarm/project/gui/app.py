"""The TopFarm GUI page: a project config edited in section forms and checked as you type, then
run and studied in the background.

One TopFarmApp per browser session. The config dict is the only state the forms edit; Save to
file writes it as JSON, and Load from file reads such a file back.
"""

import base64
import copy
import html
import io
import json
from pathlib import Path

import panel as pn

from ..plotting import draw_layout, new_figure, png_bytes
from ..presets import PRESETS, load_preset
from ..project import TopFarmProject
from ..saved_runs import to_json
from ..validation import SECTIONS, errors, validate_config
from .forms import (ERROR_STYLE, HELP_STYLE, LEVEL_STYLES, OK_STYLE, Form, column, issue_text, page, text_pane,
                    title, to_text)
from .help_tab import HelpTab
from .jobs import BackgroundJob
from .run_tab import RunTab, plot_pane
from .sections import SECTION_FORMS, SECTION_HINTS
from .study_tab import StudyTab

POLL_MILLISECONDS = 300
TAB_CSS = (".bk-tab {border: 1px solid #d3dae1; border-radius: 6px 6px 0 0; padding: 6px 18px; margin-right: 4px}"
           " .bk-tab.bk-active {background: #0072b5; color: white}")
HINT_CSS = ".bk-Tooltip {--tooltip-color: #e8f1fa; --tooltip-border: #0072b5; --tooltip-arrow-color: #0072b5}"
PAGE_CSS = "body {background: #eef2f6}"  # a light page, so the white boxes stand out
LOGO = base64.b64encode(Path(__file__).with_name("TopFarm_logo.svg").read_bytes()).decode()  # a copy of the docs' logo
# the browser's file picker cannot be relabelled, so it lies invisible on a label of our own and takes the clicks
LOAD_CSS = (':host {position: relative} :host(:hover)::before {background: #e6e6e6}'
            ' :host::before {content: "Load from file"; display: flex; align-items: center; height: 31px;'
            ' padding: 0 12px; border-radius: 4px; background: #f3f3f3; font: 12px Helvetica, Arial, sans-serif}'
            ' .bk-input-group {display: contents}'
            ' input[type="file"] {position: absolute; inset: 0; opacity: 0; cursor: pointer}'
            ' input[type="file"]:disabled {opacity: 0} :host:has(input:disabled)::before {opacity: 0.5}')
SAVE_CSS = ".bk-btn {line-height: 17px} .bk-btn a {padding: 6px 12px}"  # the same height as the other buttons


def section_of(path):
    return path.split(".")[0].split("[")[0]


class TopFarmApp:
    def __init__(self, config=None, name="aep_layout_basic"):
        self.config = copy.deepcopy(config) if config is not None else load_preset(name)
        self.issues, self.canonical = [], {}
        self.job, self.handlers, self.seen, self.poller = BackgroundJob(), None, 0, None
        self.form, self.section, self.drawn, self.locked = None, SECTIONS[0], None, False

        self.project_name = pn.pane.HTML("")
        self.presets = pn.widgets.MenuButton(name="Load from preset", items=list(PRESETS))
        self.presets.on_click(lambda event: self.set_config(load_preset(event.new), event.new))
        self.loader = pn.widgets.FileInput(accept=".json", stylesheets=[LOAD_CSS])
        self.loader.param.watch(self.load_project, "value")
        self.saver = pn.widgets.FileDownload(callback=self.project_file, label="Save to file", stylesheets=[SAVE_CSS])
        self.run_button = pn.widgets.Button(name="Run", button_type="primary", styles={"margin-left": "auto"},
                                            description="Optimize the setup. Progress shows in the Run tab.")
        self.run_button.on_click(self.idle(self.run_clicked))
        self.cancel_button = pn.widgets.Button(name="Cancel", disabled=True,
                                               description="Stop the run, evaluation or study that is running.")
        self.cancel_button.on_click(lambda event: self.job.cancel())
        self.hints = pn.widgets.Checkbox(name="Show hints", value=True)
        self.hints.param.watch(self.show_hints, "value")
        self.message = text_pane("")
        logo = pn.pane.HTML(f"<img src='data:image/svg+xml;base64,{LOGO}' alt='TopFarm' style='height:40px'>",
                            styles={"border-right": "1px solid #d3dae1", "padding-right": "16px"})
        # flex 0 0 auto: without it the project box takes a whole row
        project = pn.FlexBox(self.project_name, self.presets, self.loader, self.saver, align_items="center",
                             styles={"background": "white", "border": "1px solid #d3dae1", "border-radius": "6px",
                                     "flex": "0 0 auto", "width": "auto", "padding": "0 4px"})
        header = pn.FlexBox(logo, project, self.run_button, self.cancel_button, self.hints, flex_wrap="wrap",
                            align_items="center", sizing_mode="stretch_width",
                            styles={"border-bottom": "1px solid #d3dae1", "background": "white", "padding": "2px"})

        self.nav = {section: pn.widgets.Button(name=SECTION_FORMS[section][0], description=SECTION_HINTS[section],
                                               sizing_mode="stretch_width") for section in SECTIONS}
        for section, button in self.nav.items():
            button.on_click(lambda event, section=section: self.show_section(section))
        self.form_area = column("", main=True, min_width=360)  # show_section puts the section's title and form in
        self.checks = pn.Column(sizing_mode="stretch_width")
        self.preview, self.preview_note = plot_pane(), text_pane("", HELP_STYLE)
        self.evaluate_button = pn.widgets.Button(name="Evaluate start layout",
                                                 description="Compute the start layout's objective without optimizing.")
        self.evaluate_button.on_click(self.idle(self.evaluate))
        self.smart_button = pn.widgets.Button(name="Smart start", description="Move the start layout to the best "
                                              "spots of a wake-aware AEP map inside the boundary.")
        self.smart_button.on_click(self.idle(self.smart_start))
        self.evaluation = text_pane("")
        nav = column("Sections", *self.nav.values(), min_width=160, max_width=220)
        side = column("Checks", self.checks, title("Start layout"), self.preview, self.preview_note,
                      self.evaluate_button, self.smart_button, self.evaluation, min_width=300, max_width=380)

        self.run_tab, self.study_tab, self.help_tab = RunTab(self), StudyTab(self), HelpTab(self)
        setup = page("Pick a section on the left and fill in its form. The checks on the right update as you type.",
                     nav, self.form_area, side)
        self.tabs = pn.Tabs(("Setup", setup),
                            ("Run", self.run_tab.layout), ("Study", self.study_tab.layout),
                            ("Help", self.help_tab.layout),
                            sizing_mode="stretch_width", stylesheets=[TAB_CSS])
        self.tabs.param.watch(lambda event: self.study_tab.refresh(self.canonical) if event.new == 2 else None,
                              "active")
        self.layout = pn.Column(header, self.message, self.tabs, sizing_mode="stretch_width")
        self.hinted = [(widget, widget.description) for widget in self.layout.select(pn.widgets.Widget)
                       if getattr(widget, "description", None)]  # what "Show hints" turns off and on
        self.evaluated_config = None  # the config text the shown evaluation belongs to
        self.set_config(self.config, name)
        if pn.state.curdoc is not None:  # a closed page stops its job
            pn.state.curdoc.on_session_destroyed(lambda context: self.job.cancel())

    # The config and its forms

    def set_config(self, config, name):
        self.config = config
        self.project_name.object = ("<span style='font-size:13px; color:#4b5968'>Project:</span> "
                                    f"<span style='font-size:15px'>{html.escape(name)}</span>")
        self.saver.filename = name if name.endswith(".json") else f"{name}.json"
        self.message.object = ""
        self.run_tab.clear()
        self.study_tab.show(new_cases=True)  # the cases stay; their results were for the old config
        self.show_section(self.section)

    def show_section(self, section):
        self.section = section
        self.form = Form(self.config, self.refresh, lambda: self.show_section(self.section),
                         locked=self.job.running)
        label, build = SECTION_FORMS[section]
        self.form_area.objects = [title(label), *build(self.form)]
        self.refresh()

    def refresh(self):
        """Check the config again and show the result everywhere: checks, fields, sections, buttons."""
        self.issues, self.canonical = validate_config(self.config)
        self.form.show_issues(self.issues)
        self.show_checks()
        for section, button in self.nav.items():
            found = [issue for issue in self.issues if section_of(issue.path) == section]
            count = len(errors(found))
            label = SECTION_FORMS[section][0]
            if count:
                label += f" ({count} error{'s' if count > 1 else ''})"
            elif found:
                label += f" ({len(found)} warning{'s' if len(found) > 1 else ''})"
            button.name = label
            button.button_type = "primary" if section == self.section else "default"
        self.draw_preview()
        if self.evaluated_config is not None and to_text(self.config) != self.evaluated_config:
            self.evaluation.object, self.evaluated_config = "", None
        if self.tabs.active == 2:
            self.study_tab.refresh(self.canonical)
        self.update_buttons()

    def show_checks(self):
        if not self.issues:
            self.checks.objects = [text_pane("No problems found. Ready to run.", OK_STYLE)]
            return
        cards = []
        for issue in self.issues:
            go = pn.widgets.Button(name=issue.path or "config")
            go.on_click(lambda event, path=issue.path: self.go_to(path))
            cards.append(pn.Column(go, text_pane(issue_text(issue)), styles=LEVEL_STYLES[issue.level],
                                   sizing_mode="stretch_width"))
        self.checks.objects = cards

    def go_to(self, path):
        if section_of(path) in SECTION_FORMS:
            self.tabs.active = 0
            self.show_section(section_of(path))

    def draw_preview(self):
        broken = [issue for issue in errors(self.issues)
                  if section_of(issue.path) in ("design_variables", "constraints", "")]
        design = self.canonical.get("design_variables", {})
        key = None if broken or "x" not in design or "y" not in design else to_text(
            [design["x"]["initial"], design["y"]["initial"], self.canonical["constraints"]])
        if key == self.drawn:
            return
        self.drawn, self.preview.object = key, None
        self.preview_note.object = "" if key else "The layout shows once x, y and the constraints are valid."
        if key:
            try:
                figure, ax = new_figure()
                draw_layout(ax, self.canonical)
                self.preview.object = png_bytes(figure)
            except Exception as exc:  # e.g. an xy_boundary of points on one line
                self.preview_note.object = html.escape(f"Cannot draw the layout: {exc}")

    def update_buttons(self):
        can_run = not errors(self.issues) and not self.job.running
        self.run_button.disabled = self.evaluate_button.disabled = self.smart_button.disabled = not can_run
        self.study_tab.run_button.disabled = not can_run
        self.cancel_button.disabled = not self.job.running
        self.cancel_button.button_type = "danger" if self.job.running else "default"

    def show_hints(self, event):
        for widget, text in self.hinted:
            widget.description = text if event.new else None

    # Save and load

    def project_file(self):
        return io.BytesIO(to_json(self.config).encode("utf-8"))

    def load_project(self, event):
        if not event.new:
            return
        try:
            config = json.loads(event.new.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            config = exc
        if not isinstance(config, dict):
            self.message.object, self.message.styles = html.escape(f"Not a project file: {config}"), ERROR_STYLE
            return
        self.set_config(config, self.loader.filename or "project.json")

    # Background jobs: one at a time, and the editors are locked while it runs

    def idle(self, action):
        """action(event), but not while locked: a click can reach the page before its button shows disabled."""
        return lambda event: None if self.locked else action(event)

    def run_clicked(self, event):
        self.tabs.active = 1
        self.run_tab.run()

    def evaluate(self, event):
        config = copy.deepcopy(self.config)
        self.evaluation.object, self.evaluated_config = "Evaluating…", to_text(config)
        self.start_job(lambda progress, cancel_event: TopFarmProject(config).evaluate(), None, self.evaluated)

    def evaluated(self, result, error):
        if error:
            self.evaluation.object, self.evaluation.styles = html.escape(error), ERROR_STYLE
            return
        lines = [f"objective: {result.value:.6g}"]
        if len(result.objectives) > 1:
            lines += [f"{name}: {value:.6g}" for name, value in result.objectives.items()]
        self.evaluation.object, self.evaluation.styles = "<br>".join(lines), {}

    def smart_start(self, event):
        config = copy.deepcopy(self.config)
        self.evaluation.object, self.evaluated_config = "Placing the turbines…", None
        self.start_job(lambda progress, cancel_event: TopFarmProject(config).smart_start(), None, self.smart_started)

    def smart_started(self, layout, error):
        if error:
            self.evaluation.object, self.evaluation.styles = html.escape(error), ERROR_STYLE
            return
        for name, values in layout.items():
            self.config["design_variables"][name]["initial"] = values
        self.show_section(self.section)  # the form, the checks and the preview show the new layout
        self.evaluation.object, self.evaluation.styles = "The start layout is now the smart start.", {}

    def start_job(self, work, on_events, on_done):
        """Run work(progress, cancel_event) in the background. on_events(new events) and
        on_done(result, error) are called from poll(), which the page calls every 300 ms."""
        self.job.start(work)
        self.handlers, self.seen = (on_events, on_done), 0
        self.lock(True)
        if pn.state.curdoc is not None:  # in a served page; tests call poll() themselves
            self.poller = pn.state.add_periodic_callback(self.poll, period=POLL_MILLISECONDS)

    def poll(self):
        finished = not self.job.running  # read before the events, so none arrive unseen
        events = self.job.events[self.seen:]
        self.seen += len(events)
        on_events, on_done = self.handlers
        if events and on_events:
            on_events(events)
        if finished:
            if self.poller is not None:
                self.poller.stop()
                self.poller = None
            self.lock(False)
            on_done(self.job.result, self.job.error)

    def lock(self, locked):
        self.locked = locked
        for widget in self.form.editors:
            widget.disabled = locked
        self.presets.disabled = self.loader.disabled = locked
        self.run_tab.lock(locked)
        self.study_tab.lock(locked)
        self.help_tab.lock(locked)
        self.update_buttons()


def build_app():
    """The page for one browser session."""
    pn.extension("tabulator", raw_css=[HINT_CSS, PAGE_CSS])  # these style the page body, outside every widget
    return TopFarmApp().layout
