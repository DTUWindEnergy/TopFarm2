import json
import subprocess
import sys
import threading

import numpy as np
import pytest

from topfarm.project import TopFarmProject
from topfarm.project.presets import load_preset
from topfarm.project.saved_runs import load_saved_config, to_json
from topfarm.project.study import apply_changes, best_row, multi_start, random_layout, run_study


def test_save_run_writes_its_files_and_warm_starts_from_the_best_sample(tmp_path):
    project = TopFarmProject.from_preset("quadratic_basic", seed=1,
                                         optimizer={"name": "doe_lhs", "options": {"num_samples": 10}})
    result = project.optimize(save_dir=tmp_path)
    files = sorted(path.name for path in tmp_path.iterdir())
    assert files == ["config.json", "layout.png", "result.json", "state.json"]
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["value"] == result.value
    assert min(row["value"] for row in saved["history"]) == result.value  # the best sample, not the last
    again = TopFarmProject.from_saved(tmp_path)
    assert again.evaluate().value == result.value
    assert TopFarmProject.from_saved(tmp_path, warm_start=False).config == project.config


def test_python_objects_are_marked_and_refused_on_load(tmp_path):
    config = load_preset("quadratic_basic")
    config.update(objective="custom", model={"cost_function": lambda x, y: float(np.sum(x))})
    TopFarmProject(config, optimizer={"name": "SLSQP", "options": {"maxiter": 2}}).optimize(save_dir=tmp_path)
    assert "<python object: <lambda>>" in (tmp_path / "config.json").read_text()
    with pytest.raises(ValueError, match="model.cost_function"):
        load_saved_config(tmp_path)


def test_to_json_keeps_number_lists_on_one_line():
    text = to_json({"x": np.array([1.0, 2.0]), "points": [[0, 1], [2, 3]], "name": "a"})
    assert '"x": [1.0, 2.0]' in text and '"points": [[0, 1], [2, 3]]' in text
    assert json.loads(text) == {"x": [1.0, 2.0], "points": [[0, 1], [2, 3]], "name": "a"}


def test_apply_changes_sets_dotted_paths_on_a_copy():
    config = load_preset("quadratic_basic")
    changed = apply_changes(config, {"constraints.spacing.min_spacing": 80.0, "seed": 4,
                                     "optimizer": {"name": "COBYLA"}})
    assert changed["constraints"]["spacing"]["min_spacing"] == 80.0
    assert changed["seed"] == 4 and changed["optimizer"] == {"name": "COBYLA"}
    assert config["constraints"]["spacing"]["min_spacing"] == 50.0


def test_case_builders_and_parallel_studies_keep_case_order(tmp_path):
    project = TopFarmProject.from_preset("quadratic_basic")
    rows = project.compare_optimizers(["SLSQP", {"name": "doe_lhs", "options": {"num_samples": 4}}, "nope"],
                                      workers=3, save_dir=tmp_path)
    assert [row["label"] for row in rows] == ["SLSQP", "doe_lhs", "nope"]
    assert [row["ok"] for row in rows] == [True, True, False]
    assert "ConfigError" in rows[2]["error"]
    assert best_row(rows, "minimize")["label"] == "SLSQP"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["001_slsqp", "002_doe-lhs", "study.json"]
    labels = [row["label"] for row in project.parameter_sweep("constraints.spacing.min_spacing", [50.0, 150.0])]
    assert labels == ["min_spacing=50.0", "min_spacing=150.0"]
    with pytest.warns(UserWarning, match="seed: has no effect on SLSQP"):
        assert [row["label"] for row in project.seed_repeats([0, 1])] == ["seed=0", "seed=1"]


def test_cancel_stops_a_running_case_and_skips_the_rest():
    event = threading.Event()
    project = TopFarmProject.from_preset("aep_layout_basic")
    stop_soon = threading.Timer(1.0, event.set)
    stop_soon.start()
    rows = project.run_study([{"label": "a", "changes": {}}, {"label": "b", "changes": {}}], cancel_event=event)
    stop_soon.cancel()
    assert rows[0]["ok"] and rows[0]["cancelled"] and rows[0]["seconds"] < 30
    assert rows[1]["cancelled"] and not rows[1]["ok"] and rows[1]["value"] is None


@pytest.mark.parametrize("preset", ["aep_layout_basic", "quadratic_basic"])
def test_multi_start_layouts_stay_inside_the_boundary(preset):
    from matplotlib.path import Path

    config = TopFarmProject.from_preset(preset).config
    rng = np.random.default_rng(0)
    x, y = np.hstack([random_layout(config, rng) for _ in range(10)])
    if preset == "aep_layout_basic":
        assert np.all(np.hypot(x, y) <= 900.0)
    else:
        assert Path(config["constraints"]["xy_boundary"]["vertices"]).contains_points(np.column_stack([x, y])).all()
    cases = multi_start(config, 2, seed=0)
    assert [case["label"] for case in cases] == ["start 1", "start 2"]
    assert cases[0]["changes"]["design_variables.x.initial"] != cases[1]["changes"]["design_variables.x.initial"]


def test_smart_start_places_the_turbines_by_a_wake_aware_aep_map():
    from scipy.spatial.distance import pdist

    project = TopFarmProject.from_preset("aep_layout_basic")
    start = project.evaluate().value
    layout = project.smart_start(resolution=20, seed=0)
    assert project.config["design_variables"]["x"]["initial"] == layout["x"]  # later runs start there
    assert np.all(np.hypot(layout["x"], layout["y"]) <= 900.0 + 1e-9)
    assert pdist(np.column_stack([layout["x"], layout["y"]])).min() >= 260.0
    assert project.evaluate().value > start
    with pytest.raises(ValueError, match="aep, npv or irr"):
        TopFarmProject.from_preset("quadratic_basic").smart_start()
    project.config["design_variables"]["x"].update(lower=-900.0, upper=900.0)
    for refused in (project, TopFarmProject.from_preset("aep_layout_basic", optimizer={"name": "sgd"})):
        with pytest.raises(ValueError, match="x/y bounds or see sgd"):
            refused.smart_start()


def test_cli_validate_and_run(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(load_preset("quadratic_basic")))
    command = [sys.executable, "-m", "topfarm.project"]
    done = subprocess.run([*command, "validate", str(path)], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "Config is valid."
    done = subprocess.run([*command, "run", str(path), "--save-dir", str(tmp_path / "run")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "value: 10000.00000000004"
    assert (tmp_path / "run" / "state.json").is_file()
    path.write_text(json.dumps({**load_preset("quadratic_basic"), "objective": "aepp"}))
    done = subprocess.run([*command, "validate", str(path)], capture_output=True, text=True)
    assert done.returncode == 1 and "Did you mean 'aep'?" in done.stdout


def test_multi_start_keeps_each_turbine_inside_its_own_bounds_too():
    config = TopFarmProject.from_preset("quadratic_basic").config
    config["design_variables"]["x"].update(lower=[0.0, 400.0, 800.0], upper=[200.0, 600.0, 1000.0])
    rng = np.random.default_rng(0)
    for _ in range(10):
        x, y = random_layout(config, rng)
        assert np.all((x >= [0, 400, 800]) & (x <= [200, 600, 1000])) and np.all((y >= 0) & (y <= 1000))
    rows = TopFarmProject(config).multi_start(2, seed=0)
    assert all(row["ok"] for row in rows)
    config = TopFarmProject.from_preset("quadratic_basic", constraints={}).config
    with pytest.raises(ValueError, match="circle_boundary"):  # no region to draw start layouts in
        multi_start(config, 1)


def test_normalized_values_stay_comparable_across_warm_starts_and_studies(tmp_path):
    project = TopFarmProject.from_preset("aep_npv_multiobjective")
    scales = [term["scale"] for term in project.config["objective"]["terms"]]
    assert scales == pytest.approx([27.23879648735415, 2396547.437894728], rel=1e-4)  # PyWake versions differ
    result = project.optimize(save_dir=tmp_path)
    history = json.loads((tmp_path / "result.json").read_text())["history"]  # each term's value per evaluation
    assert len(history) == len(result.history) > 1 and history[-1]["value"] == pytest.approx(result.value)
    assert [set(row["objectives"]) for row in history] == [{"aep", "npv"}] * len(history)
    reloaded = TopFarmProject.from_saved(tmp_path)
    assert [term["scale"] for term in reloaded.config["objective"]["terms"]] == scales
    assert reloaded.evaluate().value == pytest.approx(result.value)
    rows = project.run_study([{"label": "same", "changes": {}}])
    assert rows[0]["value"] == pytest.approx(result.value)
    moved = {"design_variables.y.initial": [0.0, 400.0, 800.0], "optimizer.options": {"maxiter": 3}}
    row = run_study(load_preset("aep_npv_multiobjective"), [{"label": "moved", "changes": moved}])[0]  # as the GUI
    assert row["value"] == pytest.approx(project.evaluate(row["state"]).value)  # divided by the project's scales
    broken = {**load_preset("quadratic_basic"), "objective": {"method": "weighted_sum", "normalize": True, "terms": 1}}
    assert not run_study(broken, [{"label": "broken", "changes": {}}])[0]["ok"]  # an error row, not a crash


def test_animate_writes_a_gif_of_the_run(tmp_path):
    project = TopFarmProject.from_preset("quadratic_basic")
    with pytest.raises(ValueError, match="optimize"):
        project.animate(tmp_path / "none.gif")
    project.optimize()
    path = project.animate(tmp_path / "run.gif", frames=5)
    assert path.read_bytes()[:3] == b"GIF"
