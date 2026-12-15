"""The GUI, driven through its widgets the way a browser drives them (no server needed)."""

from types import SimpleNamespace

import pytest

pn = pytest.importorskip("panel")

from topfarm.project import TopFarmProject  # noqa: E402
from topfarm.project.constraints import CONSTRAINTS  # noqa: E402
from topfarm.project.gui import __main__ as launcher  # noqa: E402
from topfarm.project.gui.app import TopFarmApp  # noqa: E402
from topfarm.project.gui.forms import LEVEL_STYLES, PYTHON_ONLY, field_widget, parse, path_text, set_path  # noqa: E402
from topfarm.project.gui.help_tab import SEARCH, python_script  # noqa: E402
from topfarm.project.models import OBJECTIVES  # noqa: E402
from topfarm.project.optimizers import OPTIMIZERS  # noqa: E402
from topfarm.project.presets import PRESETS, load_preset  # noqa: E402
from topfarm.project.validation import DESIGN_VARIABLE_FIELDS, PROBLEM_FIELDS, SEED, SECTIONS  # noqa: E402


def quadratic_app():
    return TopFarmApp(load_preset("quadratic_basic"), "quadratic_basic")


def editor(app, label):
    return next(widget for widget in app.form.editors if widget.label == label)


def finish(app):
    """Wait for the background job and let the app take its outcome, as its periodic callback does."""
    app.job.thread.join(120)
    app.poll()


def test_typed_text_becomes_data():
    assert parse("  ") is None
    assert parse("[1, 2.5]") == [1, 2.5]
    assert parse("{'x': [1], 'y': [2]}") == {"x": [1], "y": [2]}
    assert parse("true") is True
    assert parse("[1, 2,") == "[1, 2,"  # unfinished text stays text, and validation reports it
    assert path_text(("objective", "terms", 0, "weight")) == "objective.terms[0].weight"
    config = {}
    set_path(config, ("model", "wd"), [0.0])
    assert config == {"model": {"wd": [0.0]}}
    set_path(config, ("model", "wd"), None)
    assert config == {"model": {}}


def test_every_field_of_every_table_gets_a_widget():
    fields = [*DESIGN_VARIABLE_FIELDS, *PROBLEM_FIELDS, SEED]
    fields += [field for objective in OBJECTIVES.values() for field in objective.fields]
    fields += [field for constraint in CONSTRAINTS.values() for field in constraint.fields]
    fields += [field for optimizer in OPTIMIZERS.values() for field in optimizer.fields]
    for field in fields:
        widget = field_widget(field, None, lambda value: None)
        assert widget.disabled == (field.kind in PYTHON_ONLY), field.name


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_section_of_every_preset_builds_without_issues(preset):
    app = TopFarmApp(load_preset(preset), preset)
    for section in SECTIONS:
        app.show_section(section)
    assert app.issues == []
    assert not app.run_button.disabled


def test_edits_are_checked_as_you_type():
    app = quadratic_app()
    app.show_section("constraints")
    spacing = editor(app, "min_spacing (required)")
    spacing.value_input = "-5"
    assert [issue.path for issue in app.issues] == ["constraints.spacing.min_spacing"]
    assert app.form.markers["constraints.spacing.min_spacing"].visible
    assert app.nav["constraints"].label == "Constraints (1 error)"
    assert app.run_button.disabled and app.evaluate_button.disabled
    spacing.value_input = "[1, 2,"
    assert "must be a number or a list of numbers" in app.issues[0].message
    spacing.value_input = "200"
    assert app.issues == [] and not app.run_button.disabled
    assert app.config["constraints"]["spacing"]["min_spacing"] == 200


def test_a_check_links_to_its_section():
    app = quadratic_app()
    app.config["seed"] = 3
    app.refresh()
    assert app.nav["seed"].label == "Seed (1 warning)"
    app.checks.objects[0].objects[0].clicks += 1  # the path button on the warning card
    assert app.section == "seed"


def test_structure_changes_rebuild_the_section():
    app = TopFarmApp(load_preset("aep_layout_basic"), "aep_layout_basic")
    app.show_section("objective")
    app.form.editors[0].value = "weighted_sum"  # the method buttons
    assert app.config["objective"] == {"method": "weighted_sum", "terms": [{"name": "aep"}]}
    next(widget for widget in app.form.editors if widget.label == "Add term").clicks += 1
    assert [term["name"] for term in app.config["objective"]["terms"]] == ["aep", "npv"]
    app.show_section("model")
    assert "energy_price (required)" in [widget.label for widget in app.form.editors]
    app.show_section("optimizer")
    editor(app, "maxiter").value_input = "5"
    editor(app, "name").value = "COBYLA"
    assert app.config["optimizer"] == {"name": "COBYLA"}  # SLSQP's options do not carry over
    app.show_section("constraints")
    editor(app, "spacing: " + CONSTRAINTS["spacing"].help).value = False
    assert "spacing" not in app.config["constraints"]
    app.show_section("design_variables")
    app.form.editors[0].value = ["x", "y", "yaw"]
    assert app.config["design_variables"]["yaw"] == {}
    assert "design_variables.yaw.initial" in [issue.path for issue in app.issues]


def test_a_malformed_objective_or_optimizer_name_still_opens_its_section():
    app = quadratic_app()
    for objective in ({}, {"method": "weighted-sum", "terms": [{"name": "aep"}]}, ["aep"]):
        app.config["objective"] = objective
        app.show_section("objective")
    editor(app, "objective").value = "aep"  # shown as not set, so picking the first objective counts
    assert app.config["objective"] == "aep"
    app.config["optimizer"] = {"name": ["SLSQP"]}
    app.show_section("optimizer")
    assert editor(app, "name").value == "['SLSQP']"


def test_switching_the_objective_mode_keeps_the_current_term_names():
    app = TopFarmApp(load_preset("aep_npv_multiobjective"), "aep_npv_multiobjective")
    app.show_section("objective")
    next(widget for widget in app.form.editors if widget.label == "name (required)").value = "irr"
    app.form.editors[0].value = "one objective"
    assert app.config["objective"] == "irr"


def test_keys_the_tables_do_not_know_can_be_removed():
    config = load_preset("quadratic_basic")
    config["model"]["typo"] = 1
    app = TopFarmApp(config, "typo")
    assert [issue.path for issue in app.issues] == ["model.typo"]
    app.show_section("model")
    next(widget for widget in app.form.editors if widget.label == "Remove").clicks += 1
    assert app.issues == [] and "typo" not in app.config["model"]


def test_x_and_y_cannot_be_switched_off_and_are_shown_when_missing():
    config = load_preset("aep_layout_basic")
    del config["design_variables"]["y"]
    app = TopFarmApp(config, "no y")
    app.show_section("design_variables")
    assert editor(app, "").options == ["z", "type", "yaw"]  # the buttons; x and y are not among them
    assert [issue.path for issue in app.issues] == ["design_variables.y.initial"]  # an empty y box to fill in


def test_python_only_settings_are_shown_but_cannot_be_edited():
    app = TopFarmApp(load_preset("aep_layout_basic"), "aep_layout_basic")
    app.show_section("model")
    names = [widget.label for widget in app.form.editors]
    assert "site" in names and "wind_farm_model" not in names
    app.show_section("objective")
    assert set(editor(app, "objective").disabled_options) == {"custom", "aep_load"}
    app.show_section("optimizer")
    assert "openmdao_driver" in editor(app, "name").disabled_options
    assert "openmdao_driver" not in app.study_tab.optimizers.options


def test_a_run_locks_the_editors_and_shows_the_result(tmp_path):
    app = quadratic_app()
    app.run_tab.folder.value = str(tmp_path / "run")
    app.run_clicked(None)
    assert app.tabs.active == 1
    assert all(widget.disabled for widget in app.form.editors)
    assert app.presets.disabled and app.loader.disabled and app.run_button.disabled
    assert not app.cancel_button.disabled
    finish(app)
    assert not any(widget.disabled for widget in app.form.editors)
    assert app.cancel_button.disabled
    assert "Objective (minimized): 10000" in app.run_tab.status.object
    assert "Constraints: all hold" in app.run_tab.status.object
    assert app.run_tab.layout_plot.object[:4] == b"\x89PNG"
    assert (tmp_path / "run" / "layout.png").exists()
    assert app.run_tab.gif_file().getvalue()[:3] == b"GIF"
    app.run_tab.next_button.clicks += 1
    assert app.config["design_variables"]["x"]["initial"] == app.run_tab.project.result.state["x"].tolist()


def test_the_next_run_keeps_the_normalize_scales_of_the_first():
    config = load_preset("aep_npv_multiobjective")
    config["optimizer"]["options"] = {"maxiter": 2}
    config["objective"]["terms"][1]["scale"] = None  # as missing
    app = TopFarmApp(config, "aep_npv_multiobjective")
    app.run_clicked(None)
    finish(app)
    app.run_tab.next_button.clicks += 1
    scales = [term["scale"] for term in app.config["objective"]["terms"]]
    assert scales == pytest.approx([27.23879648735415, 2396547.437894728], rel=1e-4)  # PyWake versions differ


@pytest.mark.filterwarnings("ignore:The optimized layout does not meet")
def test_a_result_that_misses_its_epsilon_says_which_in_yellow():
    config = load_preset("npv_layout_finance")
    config["objective"] = {"method": "epsilon_constraint", "terms": [{"name": "aep"}, {"name": "npv", "epsilon": 4e6}]}
    config["optimizer"]["options"] = {"maxiter": 3}
    app = TopFarmApp(config, "npv_layout_finance")
    app.run_clicked(None)
    finish(app)
    assert "Not met: npv is" in app.run_tab.status.object
    assert app.run_tab.status.styles == LEVEL_STYLES["warning"]


def test_cancel_stops_the_run():
    app = TopFarmApp(load_preset("aep_layout_basic"), "aep_layout_basic")
    app.run_clicked(None)
    app.cancel_button.clicks += 1
    finish(app)
    assert "Cancelled." in app.run_tab.status.object


def test_a_bad_time_limit_starts_nothing():
    app = quadratic_app()
    app.run_tab.timeout.value = "soon"
    app.run_clicked(None)
    assert app.job.thread is None
    assert "Stop after must be" in app.run_tab.status.object


def test_evaluate_shows_the_start_value():
    app = TopFarmApp(load_preset("aep_npv_multiobjective"), "aep_npv_multiobjective")
    app.evaluate_button.clicks += 1
    app.run_button.clicks += 1  # a click sent before the page showed Run disabled is ignored
    assert app.tabs.active == 0
    finish(app)
    assert app.evaluation.object.startswith("objective: 1<br>aep: 27.23") and "npv: 2.396" in app.evaluation.object
    app.show_section("problem")
    assert app.evaluation.object  # looking at another section changes nothing
    editor(app, "expected_cost").value_input = "0.01"
    assert app.evaluation.object == ""  # the value belonged to the config before the edit


def test_smart_start_moves_the_start_layout():
    app = TopFarmApp(load_preset("aep_layout_basic"), "aep_layout_basic")
    before = list(app.config["design_variables"]["x"]["initial"])
    app.smart_button.clicks += 1
    assert app.smart_button.disabled  # it runs as a background job
    finish(app)
    assert app.config["design_variables"]["x"]["initial"] != before
    assert "smart start" in app.evaluation.object and app.issues == []


def test_show_hints_turns_the_hover_hints_off_and_on():
    app = quadratic_app()
    hinted = [widget for widget, _ in app.hinted]
    assert app.run_button in hinted and app.nav["seed"] in hinted and app.study_tab.kind in hinted
    app.hints.value = False
    assert all(widget.description is None for widget in hinted)
    app.hints.value = True
    assert [widget.description for widget in hinted] == [text for _, text in app.hinted]


def test_the_help_tab_shows_a_name_and_the_last_run():
    app = quadratic_app()
    shown = app.help_tab.output
    assert "presets:" in shown[0].object  # no name: the overview of every name
    app.help_tab.name.value = "spacing"
    assert "min_spacing" in shown[0].object
    app.help_tab.search.value = next(label for label in SEARCH if "cable" in label)  # found by a word in its line
    assert "Objective &#x27;network_cost&#x27;" in shown[0].object
    app.help_tab.last_run_button.clicks += 1
    assert "No finished run yet" in shown[0].object
    app.help_tab.name.value = "network_cost"  # the topic shown before, picked again
    assert "Objective &#x27;network_cost&#x27;" in shown[0].object
    app.run_clicked(None)
    finish(app)
    app.help_tab.last_run_button.clicks += 1
    assert "Last run: finished" in shown[0].object


def test_the_help_tab_lists_the_problem_and_shows_the_setup_as_python():
    app = quadratic_app()
    app.help_tab.problem_button.clicks += 1
    assert app.help_tab.problem_button.disabled  # the build runs as a background job
    finish(app)
    assert "DummyCost" in app.help_tab.output[0].object and "Design Variables" in app.help_tab.output[0].object
    app.help_tab.problem_button.clicks += 1
    app.help_tab.name.value = "spacing"  # picked while the problem is built: the build does not replace it
    finish(app)
    assert "min_spacing" in app.help_tab.output[0].object
    app.help_tab.script_button.clicks += 1
    assert "TopFarmProject(config)" in app.help_tab.output[0].object
    namespace = {}
    exec(python_script(app.config), namespace)  # the shown script runs as it is
    assert namespace["result"].value == TopFarmProject(app.config).optimize().value


def test_save_and_load_project():
    app = quadratic_app()
    app.config["seed"] = 3
    saved = app.project_file().getvalue()
    other = TopFarmApp()
    other.loader.filename = "mine.json"
    other.loader.value = saved
    assert other.config == app.config
    assert other.saver.filename == "mine.json"
    other.loader.value = b"not json"
    assert "Not a project file" in other.message.object
    assert other.config == app.config
    other.presets.clicked = "npv_layout_finance"
    assert other.config == load_preset("npv_layout_finance")
    assert other.saver.filename == "npv_layout_finance.json"


def test_preview_follows_the_layout():
    app = quadratic_app()
    assert app.preview.object is not None
    app.show_section("design_variables")
    editor(app, "initial (required)").value_input = "[1, 2"
    assert app.preview.object is None
    assert "once x, y and the constraints are valid" in app.preview_note.object


def test_study_cases_are_checked_run_and_ranked():
    app = quadratic_app()
    study = app.study_tab
    study.kind.value = "Repeat with seeds"
    study.seeds.value = "[1, 2]"
    study.add_button.clicks += 1
    study.kind.value = "Compare optimizers"
    study.optimizers.value = ["COBYLA", "L-BFGS-B"]
    study.add_button.clicks += 1
    statuses = list(study.table.value["status"])
    assert statuses[:3] == ["ready"] * 3
    assert statuses[3].startswith("error: optimizer.name: L-BFGS-B ignores constraints")
    study.edited(SimpleNamespace(row=0, column="changes", value='{"seed": 5}'))
    assert study.cases[0]["changes"] == {"seed": 5}
    study.table.selection = [1]
    study.remove_button.clicks += 1
    assert [case["label"] for case in study.cases] == ["seed=1", "COBYLA", "L-BFGS-B"]
    study.workers.value = None  # an emptied box means one worker
    with pytest.warns(UserWarning, match="seed: has no effect on SLSQP"):
        study.run_button.clicks += 1
        finish(app)
    table = study.table.value
    assert list(table["status"][:2]) == ["best", "done"]
    assert table["status"][2].startswith("error: ConfigError")
    assert table["value"][0] == pytest.approx(10000.0)
    assert "2 of 3 cases ran" in study.status.object
    app.presets.clicked = "quadratic_basic"
    assert list(study.table.value["status"][:2]) == ["ready", "ready"]  # results of the old config are gone
    study.edited(SimpleNamespace(row=0, column="changes", value="{1: 2}"))
    assert study.table.value["status"][0].startswith("error: cannot apply the changes")


def test_study_inputs_say_what_is_missing():
    app = quadratic_app()
    study = app.study_tab
    study.kind.value = "Sweep one setting"
    study.add_button.clicks += 1
    assert "dotted path" in study.message.object and study.cases == []
    study.path.value = "constraints.spacing.min_spacing"
    study.values.value = "[100, 200]"
    study.add_button.clicks += 1
    assert [case["label"] for case in study.cases] == ["min_spacing=100", "min_spacing=200"]
    study.kind.value = "Random starts"
    study.starts.value = "2"
    study.add_button.clicks += 1
    assert len(study.cases) == 4


def test_the_launcher_serves_on_localhost_only(monkeypatch):
    served = {}
    monkeypatch.setattr(pn, "serve", lambda app, **options: served.update(options))
    assert launcher.run_gui(["--port", "5123", "--no-browser"]) == 0
    assert served["address"] == "localhost" and served["port"] == 5123 and served["show"] is False
    assert served["websocket_origin"] == ["localhost:5123", "127.0.0.1:5123"]


def test_the_shortcut_starts_this_python_with_the_logo(monkeypatch):
    scripts = []
    monkeypatch.setattr(launcher.sys, "platform", "win32")
    monkeypatch.setattr(launcher.subprocess, "run",
                        lambda command, **options: scripts.append(command[-1]) or SimpleNamespace(stdout="TopFarm.lnk"))
    assert launcher.run_gui(["--shortcut"]) == 0
    assert launcher.sys.executable in scripts[0] and "'-m topfarm.project.gui'" in scripts[0]
    assert "TopFarm.ico" in scripts[0] and launcher.Path(launcher.__file__).with_name("TopFarm.ico").exists()
    assert launcher.powershell_text("C:\\Users\\O’Neil's") == "'C:\\Users\\O’’Neil''s'"  # each quote doubled
