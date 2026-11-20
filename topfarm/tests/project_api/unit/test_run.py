import threading

import numpy as np
import pytest

from topfarm.project import TopFarmProject
from topfarm.project.optimizers import OPTIMIZERS, available

QUICK_OPTIONS = {
    "doe_lhs": {"num_samples": 8}, "doe_uniform": {"num_samples": 8}, "doe_full_factorial": {"levels": 2},
    "doe_list": {"cases": [[("x", [100.0, 500.0, 900.0]), ("y", [0.0, 0.0, 0.0])],
                           [("x", [300.0, 700.0, 1000.0]), ("y", [200.0, 200.0, 200.0])]]},
    "ga": {"maxiter": 5, "pop_size": 10}, "random_search": {"maxiter": 20}, "shgo": {"maxiter": 2},
}
# Values at the starting commit 764dbcf for the same settings. Not COBYLA: where it
# stops after 20 steps depends on the SciPy version.
BASELINE = {"SLSQP": 10000.00000000004, "doe_lhs": 261085.06846226484,
            "doe_uniform": 442496.08208026574, "ga": 149384.0, "random_search": 101927.04908638913,
            "ipopt": 9999.999998000021, "shgo": 10000.000000010159}


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_every_optimizer_runs_on_the_quadratic_preset(name):
    if not available(name):
        pytest.skip(f"{name} is not installed")
    options = QUICK_OPTIONS.get(name, {"maxiter": 20})
    if name == "openmdao_driver":
        from openmdao.api import ScipyOptimizeDriver

        options = {"driver": ScipyOptimizeDriver(optimizer="SLSQP", disp=False)}
    sections = {"optimizer": {"name": name, "options": options}, "seed": 0 if OPTIMIZERS[name].random else None}
    if OPTIMIZERS[name].constraints == "none":
        sections["constraints"] = {}
    result = TopFarmProject.from_preset("quadratic_basic", **sections).optimize()
    assert np.isfinite(result.value)
    if name in BASELINE:
        assert result.value == pytest.approx(BASELINE[name], rel=1e-9)
    if name == "doe_list":
        assert result.value == 10000.0  # the second listed layout is the constrained optimum
    if name == "openmdao_driver":
        assert result.value == pytest.approx(10000.0, rel=1e-6)


def test_ga_keeps_turbine_types_whole_numbers():
    config = TopFarmProject.from_preset("quadratic_basic").config
    config["objective"] = "custom"
    config["model"] = {"cost_function": lambda x, y, type: float(np.sum((x - 300) ** 2) - 1e4 * np.sum(type))}
    config["design_variables"]["type"] = {"initial": [0, 0, 0], "lower": 0, "upper": 1}
    config["constraints"]["capacity"] = {"max_capacity": 7, "rated_power": [2000, 3000]}
    config["optimizer"] = {"name": "ga", "options": {"maxiter": 10, "pop_size": 20, "bits": {"x": 8, "y": 8}}}
    config["seed"] = 0
    result = TopFarmProject(config).optimize()
    types = result.state["type"]
    assert np.all(types == np.round(types)) and set(types) <= {0.0, 1.0}
    assert np.sum(np.where(types == 1, 3.0, 2.0)) <= 7.0


def test_same_seed_same_result_and_another_seed_differs():
    def run(seed):
        return TopFarmProject.from_preset("quadratic_basic", seed=seed,
                                          optimizer={"name": "doe_uniform", "options": {"num_samples": 6}}).optimize()

    assert run(3).value == run(3).value == run(np.int64(3)).value  # a numpy integer works like an int
    assert run(3).value != run(4).value


def test_seeding_leaves_the_global_random_state_alone():
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    optimizer = {"name": "random_search", "options": {"maxiter": 5}}
    TopFarmProject.from_preset("quadratic_basic", seed=0, optimizer=optimizer).optimize()
    assert np.random.random() == expected


def test_progress_reports_each_evaluation_with_the_natural_sign():
    seen = []
    project = TopFarmProject.from_preset("aep_layout_basic", optimizer={"name": "SLSQP", "options": {"maxiter": 2}})
    project.optimize(progress=seen.append)
    assert [row["evaluation"] for row in seen] == list(range(1, len(seen) + 1))
    assert seen[0]["value"] == pytest.approx(175.12002739120368)
    assert np.allclose(seen[0]["state"]["x"], project.config["design_variables"]["x"]["initial"])


def test_timeout_stops_the_run_and_keeps_the_last_finished_evaluation():
    seen = []
    project = TopFarmProject.from_preset("aep_layout_basic")
    result = project.optimize(progress=seen.append, timeout=0.5)
    assert result.cancelled and result.timed_out
    assert result.seconds < 10
    assert result.value == seen[-1]["value"]


def test_a_run_cancelled_before_it_starts_reports_no_value_and_leaves_the_project_ready():
    project = TopFarmProject.from_preset("quadratic_basic")
    event = threading.Event()
    event.set()
    stopped = project.optimize(cancel_event=event)
    assert stopped.cancelled and not stopped.timed_out
    assert np.isnan(stopped.value) and stopped.history == []
    np.testing.assert_array_equal(stopped.state["x"], [100.0, 500.0, 900.0])
    assert project.problem.driver._rec_mgr._recorders == []
    result = project.optimize()
    assert not result.cancelled
    assert result.value == pytest.approx(10000.0, rel=1e-9)


def test_cancel_during_a_doe_run_skips_the_remaining_samples():
    event = threading.Event()
    optimizer = {"name": "doe_uniform", "options": {"num_samples": 1_000_000}}
    project = TopFarmProject.from_preset("quadratic_basic", optimizer=optimizer, seed=0)

    def stop_after_three(row):
        if row["evaluation"] == 3:
            event.set()

    result = project.optimize(progress=stop_after_three, cancel_event=event)
    assert result.cancelled
    assert result.seconds < 30  # the million remaining samples are not drawn
    assert len(result.history) == 3
    assert result.value == result.history[-1]["value"]
    assert project.problem.recorder.num_cases <= 4


def test_runs_that_draw_random_numbers_take_turns_even_without_a_seed():
    from topfarm.project.run import SEED_LOCK, random_numbers

    entered = threading.Event()

    def unseeded_random_run():
        with random_numbers(None, draws_random_numbers=True):
            entered.set()

    with SEED_LOCK:
        thread = threading.Thread(target=unseeded_random_run)
        thread.start()
        assert not entered.wait(0.2)
    thread.join(5)
    assert entered.is_set()


def test_parallel_pywake_studies_match_serial_ones():
    project = TopFarmProject.from_preset("aep_layout_basic", optimizer={"name": "SLSQP", "options": {"maxiter": 3}})
    cases = [{"label": "a", "changes": {}}, {"label": "b", "changes": {}}]
    serial = [row["value"] for row in project.run_study(cases)]
    parallel = [row["value"] for row in project.run_study(cases, workers=2)]
    assert parallel == serial


def test_a_progress_callback_may_start_another_random_run_in_its_thread():
    inner = TopFarmProject.from_preset("quadratic_basic", seed=1,
                                       optimizer={"name": "doe_uniform", "options": {"num_samples": 2}})
    values = []

    def progress(row):
        if not values:
            values.append(inner.optimize().value)

    outer = TopFarmProject.from_preset("quadratic_basic", seed=0,
                                       optimizer={"name": "doe_uniform", "options": {"num_samples": 3}})
    worker = threading.Thread(target=outer.optimize, kwargs={"progress": progress})
    worker.start()
    worker.join(60)
    assert not worker.is_alive() and len(values) == 1


def test_run_hooks_put_back_methods_an_object_had_of_its_own():
    from topfarm.project.run import RunHooks

    class Component:
        def compute(self):
            return "class"

    own, plain = Component(), Component()
    own.compute = lambda: "own"
    hooks = RunHooks(None, None, None, lambda: False)
    for target in (own, plain):
        hooks._patch(target, "compute", lambda: "hook")
    assert own.compute() == plain.compute() == "hook"
    hooks.remove()
    assert (own.compute(), plain.compute()) == ("own", "class")
