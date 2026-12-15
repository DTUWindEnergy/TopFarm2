"""The Help tab: pick a topic and read its help, read the last run, list the parts of the built
TopFarmProblem, or show the setup as a Python script to copy.
"""

import copy
import html
import io
import pprint

import panel as pn

from ..help import TOPICS, help_text
from ..project import TopFarmProject
from ..summary import project_summary
from .forms import ERROR_STYLE, HELP_STYLE, column, page, text_pane


OVERVIEW = "Overview of every name"
# each topic's first help line, so a search for a word such as "cable" finds network_cost
SEARCH = {help_text(topic, check_install=False).splitlines()[0]: topic for group in TOPICS.values() for topic in group}


def pre(text):
    return pn.pane.HTML(f"<pre style='margin:0; white-space:pre-wrap'>{html.escape(text)}</pre>",
                        sizing_mode="stretch_width")


def problem_text(problem):
    """The legacy TopFarmProblem as text: its OpenMDAO parts, its driver, and what the driver changes and keeps."""
    parts = [(system.pathname, type(system).__name__) for system in problem.model.system_iter(recurse=True)]
    width = max(len(path) for path, _ in parts)
    method = problem.driver.options["optimizer"] if "optimizer" in problem.driver.options else ""
    lines = ["Parts:", *(f"  {path:<{width}}  {name}" for path, name in parts),
             f"Driver: {type(problem.driver).__name__} {method}".rstrip()]
    listing = io.StringIO()
    problem.list_driver_vars(out_stream=listing)
    return "\n".join(lines) + "\n" + listing.getvalue()


def python_script(config):
    """A script that builds this setup; the config is plain data, so its repr is valid Python."""
    config_text = pprint.pformat(config, sort_dicts=False, width=100, compact=True).replace("\n", "\n" + " " * 9)
    return ("from topfarm.project import TopFarmProject\n\n"
            f"config = {config_text}\n\n"
            "project = TopFarmProject(config)\n"
            "problem = project.problem  # the classic TopFarm API's TopFarmProblem\n"
            "result = project.optimize()\n"
            "print(result.value)\n")


class HelpTab:
    def __init__(self, app):
        self.app = app
        self.name = pn.widgets.Select(groups={"Start here": ["", OVERVIEW], **TOPICS}, value=OVERVIEW,
                                      sizing_mode="stretch_width")
        self.name.param.watch(lambda event: self.show_help(), "value")
        self.search = pn.widgets.AutocompleteInput(placeholder="Search, e.g. cable, distance or random",
                                                   options=list(SEARCH), search_strategy="includes", restrict=True,
                                                   case_sensitive=False, min_characters=2, sizing_mode="stretch_width")
        self.search.param.watch(lambda event: self.searched(SEARCH.get(event.new)), "value")
        self.last_run_button = pn.widgets.Button(label="Show the last run", sizing_mode="stretch_width",
                                                 description="The last run's setup with every default, and its values.")
        self.last_run_button.on_click(lambda event: self.show_last_run())
        self.problem_button = pn.widgets.Button(label="Show the TopFarmProblem", sizing_mode="stretch_width",
                                                description="Build the setup and list the parts of its TopFarmProblem.")
        self.problem_button.on_click(app.idle(lambda event: self.show_problem()))
        self.script_button = pn.widgets.Button(label="Show as Python", sizing_mode="stretch_width",
                                               description="The setup as a script to copy into a .py file or notebook.")
        self.script_button.on_click(lambda event: self.show_script())
        self.output = pn.Column(sizing_mode="stretch_width")
        self.layout = page("Look up any name a setup can use, or see the last run, the TopFarm problem the setup "
                           "builds, or the setup as a Python script.",
                           column("Look up", text_pane("Search, or pick a topic from the list.", HELP_STYLE),
                                  self.search, self.name, self.last_run_button, self.problem_button, self.script_button,
                                  min_width=280, max_width=340),
                           column("Answer", self.output, main=True, min_width=360))
        self.show_help()

    def show_help(self):
        if self.name.value:  # "" while the answer is not a topic
            self.output.objects = [pre(help_text(None if self.name.value == OVERVIEW else self.name.value))]

    def searched(self, topic):
        if topic:  # and empty the search, so picking the same line again shows its topic again
            self.name.value, self.search.value = topic, ""

    def answer(self, pane):
        """Show an answer that is not a topic; the list then shows no topic, so picking any topic shows it."""
        self.name.value = ""
        self.output.objects = [pane]

    def show_last_run(self):
        project = self.app.run_tab.project
        self.answer(pre(project_summary(project) if project else "No finished run yet: press Run."))

    def show_problem(self):
        config = copy.deepcopy(self.app.config)
        self.answer(pre("Building the TopFarmProblem…"))
        building = self.output[0]
        self.app.start_job(lambda progress, cancel_event: problem_text(TopFarmProject(config).problem), None,
                           lambda text, error: self.problem_shown(text, error, building))

    def problem_shown(self, text, error, building):
        if self.output[0] is building:  # nothing else was picked while it was built
            self.output.objects = [text_pane(error, ERROR_STYLE) if error else pre(text)]

    def show_script(self):
        self.answer(pre(python_script(self.app.config)))

    def lock(self, locked):
        self.problem_button.disabled = locked
