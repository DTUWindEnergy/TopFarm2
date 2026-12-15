import threading
import warnings

import numpy as np
import numpy.testing as npt
import pytest

from topfarm.project import TopFarmProject
from topfarm.project.presets import load_preset


def quadratic_project(**sections):
    return TopFarmProject.from_preset("quadratic_basic", **sections)


def test_a_project_is_built_from_a_preset_a_dict_or_keyword_sections():
    project = quadratic_project(optimizer={"name": "COBYLA", "options": {"maxiter": 5}})
    assert project.config["optimizer"]["name"] == "COBYLA" and project.config["optimizer"]["options"]["maxiter"] == 5
    assert repr(project) == "TopFarmProject(quadratic, 3 turbines, COBYLA)"
    config = load_preset("quadratic_basic")
    assert TopFarmProject(config).config == TopFarmProject(**config).config


def test_quadratic_optimum_matches_the_starting_commit():
    project = quadratic_project()
    result = project.optimize()
    assert result.value == pytest.approx(10000.0, rel=1e-9)
    assert result.objectives == {"quadratic": result.value}
    assert result.constraint_violation == 0.0
    assert not result.cancelled and result.history[-1]["value"] == result.value
    npt.assert_array_equal(project.optimize().history[0]["state"]["x"], [100.0, 500.0, 900.0])  # not the result


def test_maximized_objectives_keep_their_natural_sign():
    project = TopFarmProject.from_preset("aep_layout_basic")
    assert project.direction == "maximize"
    assert project.evaluate().value == pytest.approx(175.12002739120368, rel=1e-12)
    assert float(project.problem["cost"][0]) == pytest.approx(-175.12002739120368, rel=1e-12)
    model = {**load_preset("aep_layout_basic")["model"], "n_cpu": 2}  # PyWake may use several CPUs
    assert TopFarmProject.from_preset("aep_layout_basic", model=model).evaluate().value == pytest.approx(
        175.12002739120368, rel=1e-12)


def test_evaluate_at_a_given_state():
    project = quadratic_project()
    result = project.evaluate({"x": [300.0, 700.0, 1100.0], "y": [200.0, 200.0, 200.0]})
    assert result.value == 0.0
    npt.assert_array_equal(result.state["x"], [300.0, 700.0, 1100.0])
    with pytest.raises(ValueError, match="not design variables"):
        project.evaluate({"X": [0.0, 1.0, 2.0]})


def test_projects_sharing_a_component_do_not_interfere():
    from topfarm.cost_models.cost_model_wrappers import CostModelComponent

    component = CostModelComponent(["x", "y"], 3, lambda x, y: float(np.sum(x + y)), maximize=True)
    config = load_preset("quadratic_basic")
    config.update(objective="custom", model={"component": component})
    config["constraints"].pop("spacing")  # so the optimum, all three turbines in one corner, is allowed
    first, second = TopFarmProject(config), TopFarmProject(config)
    assert first.direction == "maximize"
    assert first.optimize().value == pytest.approx(6000.0)
    assert second.optimize().value == pytest.approx(6000.0)
    assert first.evaluate().value == pytest.approx(6000.0)


def test_custom_function_with_maximize():
    config = load_preset("quadratic_basic")
    config.update(objective="custom", model={"cost_function": lambda x, y: float(np.sum(y)), "maximize": True})
    result = TopFarmProject(config).optimize()
    assert result.value == pytest.approx(3000.0)


def test_network_cost_is_the_optiwindnet_cable_cost():
    pytest.importorskip("optiwindnet")
    config = load_preset("quadratic_basic")
    config.update(objective="network_cost",
                  model={"substations": [[500.0, 500.0]], "cables": [[2, 2000.0], [5, 2200.0]]})
    project = TopFarmProject(config)
    result = project.evaluate()
    assert project.direction == "minimize"
    assert result.value == pytest.approx(project.problem.model.cost_comp.wfn.cost()) and result.value > 0
    assert np.all(np.isfinite(project.evaluate_gradients()["x"]))


def test_aep_load_keeps_the_load_limits():
    def one_load(x, y):
        return float(np.sum(x) / 1000), np.array([np.max(x) / 1000])

    def a_load_per_turbine(x, y):
        return float(np.sum(x) / 1000), x / 1000

    config = load_preset("quadratic_basic")
    config.update(objective="aep_load", model={"aep_load_function": one_load, "max_loads": [0.8]})
    assert np.max(TopFarmProject(config).optimize().state["x"]) == pytest.approx(800.0, abs=1e-3)
    config["model"] = {"aep_load_function": a_load_per_turbine, "max_loads": [0.2, 0.6, 0.85]}
    npt.assert_allclose(TopFarmProject(config).optimize().state["x"], [200.0, 600.0, 850.0], atol=1e-3)


def test_aep_load_gradient_reaches_every_input_key():
    def aep_load(x, y):
        return float(np.sum(x**2 + 3 * y)), x / 1000

    def gradient(x, y):  # one (d_aep, d_loads) pair per input key
        return [(2 * x, np.eye(len(x)) / 1000), (np.full(len(y), 3.0), np.zeros((len(x), len(y))))]

    config = load_preset("quadratic_basic")
    config.update(objective="aep_load", model={"aep_load_function": aep_load, "aep_load_gradient": gradient,
                                               "max_loads": [1.0, 1.0, 1.0]})
    gradients = TopFarmProject(config).evaluate_gradients()
    npt.assert_allclose(gradients["x"], 2 * np.array(config["design_variables"]["x"]["initial"]))
    npt.assert_allclose(gradients["y"], [3.0, 3.0, 3.0])


def test_epsilon_constraint_on_a_maximized_term_is_a_floor():
    config = load_preset("npv_layout_finance")
    config["objective"] = {"method": "epsilon_constraint",
                           "terms": [{"name": "aep"}, {"name": "npv", "epsilon": 2.5e6}]}
    config["optimizer"] = {"name": "SLSQP", "options": {"maxiter": 30}}
    project = TopFarmProject(config)
    result = project.optimize()
    assert project.direction == "maximize"
    assert result.objectives["npv"] >= 2.5e6 - 1.0
    assert result.not_met == []  # met to the optimizer's tolerance, so not reported
    assert result.objectives["aep"] > project.evaluate({"x": [100.0, 500.0, 900.0], "y": [0.0, 0.0, 0.0]}).value


def test_a_mixed_direction_weighted_sum_is_minimized():
    config = load_preset("quadratic_basic")
    config["objective"] = {"method": "weighted_sum",
                           "terms": [{"name": "quadratic"}, {"name": "custom", "weight": 2.0}]}
    config["model"]["cost_function"] = lambda x, y: float(np.sum(x))
    config["model"]["maximize"] = True
    project = TopFarmProject(config)
    result = project.evaluate()
    assert project.direction == "minimize"
    assert result.value == pytest.approx(result.objectives["quadratic"] - 2.0 * result.objectives["custom"])


def test_turbine_types_reach_pywake():
    from py_wake.examples.data.dtu10mw import DTU10MW
    from py_wake.examples.data.hornsrev1 import V80
    from py_wake.wind_turbines import WindTurbines

    from topfarm.project.models.pywake import aep_functions

    config = load_preset("npv_layout_finance")
    config["objective"] = "aep"
    config["model"] = {"site": "hornsrev1", "wind_turbines": WindTurbines.from_WindTurbine_lst([V80(), DTU10MW()])}
    config["design_variables"]["type"] = {"initial": [0, 0, 0], "lower": 0, "upper": 1}
    config["optimizer"] = {"name": "ga", "options": {"maxiter": 1, "pop_size": 2}}
    project = TopFarmProject(config)
    aep, _ = aep_functions(project.config["model"])
    x, y = np.array([100.0, 500.0, 900.0]), np.zeros(3)
    small = project.evaluate().value
    big = project.evaluate({"type": [1, 1, 1]}).value
    assert small == pytest.approx(aep(x, y, type=np.zeros(3)))
    assert big == pytest.approx(aep(x, y, type=np.ones(3)))
    assert big > 2 * small
    del config["design_variables"]["type"]  # types held fixed, while another optimizer moves the turbines
    config.update(optimizer={"name": "SLSQP"}, model={**config["model"], "types": [1, 1, 1]})
    assert TopFarmProject(config).evaluate().value == pytest.approx(big)


def test_named_deflection_and_shear_make_yaw_and_hub_height_matter():
    config = load_preset("aep_layout_basic")
    config["design_variables"].update(yaw={"initial": [0.0] * 9, "lower": -30.0, "upper": 30.0},
                                      z={"initial": [110.0] * 9, "lower": 80.0, "upper": 150.0})
    with pytest.warns(UserWarning) as recorded:
        plain = TopFarmProject(config)
    messages = [str(w.message) for w in recorded]
    assert any("model.deflection_model: is not set" in msg for msg in messages)
    assert any("model.shear_exponent: is not set" in msg for msg in messages)
    config["model"].update(deflection_model="jimenez", shear_exponent=0.1)
    steered = TopFarmProject(config)
    yawed, raised = {"yaw": [25.0] * 9}, {"z": [150.0] * 9}
    assert plain.evaluate(raised).value == pytest.approx(plain.evaluate({"z": [110.0] * 9}).value)  # same wind
    assert steered.evaluate(raised).value > steered.evaluate({"z": [110.0] * 9}).value  # faster wind higher up
    assert steered.evaluate(yawed).value != pytest.approx(plain.evaluate(yawed).value)  # the wakes move


def test_exclusion_zones_keep_turbines_and_random_starts_out():
    from topfarm.project.plotting import boundary_outlines
    from topfarm.project.study import random_layout

    config = load_preset("quadratic_basic")
    zone = [[200.0, 100.0], [400.0, 100.0], [400.0, 300.0], [200.0, 300.0]]  # around turbine 0's optimum
    config["constraints"]["xy_boundary"]["exclusion_zones"] = np.array([zone])
    project = TopFarmProject(config)
    result = project.optimize()
    assert result.value == pytest.approx(20000.0, rel=1e-6) and result.not_met == []  # turbine 0 at its edge
    x, y = np.hstack([random_layout(project.config, np.random.default_rng(0)) for _ in range(10)])
    assert not np.any((200 < x) & (x < 400) & (100 < y) & (y < 300))
    assert len(boundary_outlines(project.config["constraints"])) == 2  # plots draw the zone too


def test_summary_mentions_every_section():
    project = quadratic_project()
    project.optimize()
    text = project.summary()
    for expected in ("Objective: quadratic (minimize)", "Turbines: 3", "optimal_state", "spacing", "SLSQP",
                     "Last run: finished"):
        assert expected in text
    cases = [[["x", [100.0, 500.0, 900.0]], ["y", [0.0, 0.0, 0.0]]]]
    assert "doe_list" in quadratic_project(optimizer={"name": "doe_list", "options": {"cases": cases}}).summary()
    model = {**load_preset("aep_layout_basic")["model"], "wd": np.arange(0.0, 360.0, 30.0)}
    assert "wd: 12 values from 0 to 330" in TopFarmProject.from_preset("aep_layout_basic", model=model).summary()


def test_plot_returns_an_off_screen_figure(tmp_path):
    project = TopFarmProject.from_preset("aep_layout_basic", optimizer={"name": "SLSQP", "options": {"maxiter": 2}})
    project.optimize()
    figure = project.plot(save=tmp_path / "layout.png")
    assert type(figure).__name__ == "Figure"
    assert (tmp_path / "layout.png").stat().st_size > 0
    assert figure._repr_png_()[:4] == b"\x89PNG"  # what Jupyter shows, also without pyplot


def test_building_projects_in_threads_leaves_warning_filters_alone():
    quadratic_project()  # TopFarmProblem adds one permanent OpenMDAOWarning filter on first use
    before = list(warnings.filters)
    threads = [threading.Thread(target=quadratic_project) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert warnings.filters == before


@pytest.mark.parametrize("preset", ["aep_layout_basic", "npv_layout_finance", "irr_layout_finance"])
def test_exact_gradients_match_central_differences(preset):
    project = TopFarmProject.from_preset(preset)
    exact = project.evaluate_gradients()
    layout = {name: np.array(project.config["design_variables"][name]["initial"]) for name in ("x", "y")}
    step = 0.1
    for name in ("x", "y"):
        scale = np.abs(exact[name]).max()
        for turbine in range(len(layout[name])):
            values = []
            for sign in (1, -1):
                moved = {key: value.copy() for key, value in layout.items()}
                moved[name][turbine] += sign * step
                values.append(project.evaluate(moved).value)
            central = (values[0] - values[1]) / (2 * step)
            assert exact[name][turbine] == pytest.approx(central, rel=1e-3, abs=1e-3 * scale)


def test_exact_gradients_are_refused_for_gcl():
    from topfarm.project import ConfigError

    model = {**load_preset("aep_layout_basic")["model"], "wake_model": "gcl"}
    with pytest.raises(ConfigError, match="model.gradients"):
        TopFarmProject.from_preset("aep_layout_basic", model=model)
    TopFarmProject.from_preset("aep_layout_basic", model={**model, "gradients": "finite_difference"})


def test_normalize_scales_every_term_by_its_own_size():
    project = TopFarmProject.from_preset("aep_npv_multiobjective")
    result = project.evaluate()
    assert project.direction == "maximize" and set(result.objectives) == {"aep", "npv"}
    assert result.value == pytest.approx(0.7 * 1 + 0.3 * 1)  # each term divided by its size at the start
    config = load_preset("irr_layout_finance")
    config["model"]["capex"] = 32e6  # a loss: a small, negative IRR
    config["objective"] = {"method": "weighted_sum", "normalize": True,
                           "terms": [{"name": "aep", "weight": 0.5}, {"name": "irr", "weight": 0.5}]}
    result = TopFarmProject(config).evaluate()
    assert result.objectives["irr"] < 0
    assert result.value == pytest.approx(0.5 * 1 + 0.5 * -1)  # IRR is about -0.003, not scaled by 1


def test_a_zero_integer_discount_rate_has_gradients():
    model = {**load_preset("npv_layout_finance")["model"], "discount_rate": 0}
    gradients = TopFarmProject.from_preset("npv_layout_finance", model=model).evaluate_gradients()
    assert np.all(np.isfinite(gradients["x"]))


def test_a_strongly_infeasible_layout_reports_its_own_objective():
    config = load_preset("quadratic_basic")
    config["constraints"]["spacing"]["min_spacing"] = 320.0
    project = TopFarmProject(config)
    assert project.evaluate().value == 240000.0
    collapsed = project.evaluate({"x": [0.0, 0.0, 0.0], "y": [0.0, 0.0, 0.0]})
    assert collapsed.value == 300.0**2 + 700.0**2 + 1100.0**2 + 3 * 200.0**2
    assert collapsed.constraint_violation > 0


def test_sgd_reports_the_violation_of_its_combined_constraint():
    collapsed = quadratic_project(optimizer={"name": "sgd"}).evaluate({"x": [0.0, 0.0, 0.0], "y": [0.0, 0.0, 0.0]})
    assert collapsed.constraint_violation == pytest.approx(3 * 50.0**2)  # three pairs, each 50 m too close
    assert collapsed.not_met == ["the spacing, boundary or capacity constraints are violated by 7.5e+03 "
                                 "(squared metres for spacing and the boundary)"]


def test_gradients_are_of_the_objective_at_the_current_layout_not_of_a_penalty():
    project = quadratic_project(optimizer={"name": "doe_uniform"})
    project.evaluate({"x": [100.0, 120.0, 900.0]})  # turbines 0 and 1 violate the spacing
    gradients = project.evaluate_gradients()
    npt.assert_allclose(gradients["x"], 2 * (np.array([100.0, 120.0, 900.0]) - [300.0, 700.0, 1100.0]))
    npt.assert_allclose(gradients["y"], [-400.0, -400.0, -400.0])


def test_constraint_violation_includes_load_limits_and_epsilon_bounds():
    config = load_preset("quadratic_basic")
    config.update(objective="aep_load", model={"aep_load_function": lambda x, y: (1.0, np.array([2.0])),
                                               "max_loads": [1.5]})
    result = TopFarmProject(config).evaluate()
    assert result.constraint_violation == pytest.approx(0.5)
    assert result.not_met == ["the loads exceed max_loads by 0.5 in total"]
    config = load_preset("npv_layout_finance")
    config["objective"] = {"method": "epsilon_constraint", "terms": [{"name": "aep"}, {"name": "npv", "epsilon": 4e6}]}
    result = TopFarmProject(config).evaluate()
    assert result.constraint_violation == pytest.approx(4e6 - result.objectives["npv"])
    assert result.not_met == [f"npv is {result.objectives['npv']:,.0f}, but its epsilon asks for at least 4,000,000"]
    config["optimizer"]["options"] = {"maxiter": 3}  # a run that ends without meeting it also warns
    with pytest.warns(UserWarning, match="npv is .*, but its epsilon asks for at least 4,000,000. The optimizer treats"):
        assert len(TopFarmProject(config).optimize().not_met) == 1


def test_the_presets_improve_on_their_start():
    for name in ("irr_layout_finance", "aep_npv_multiobjective"):
        project = TopFarmProject.from_preset(name)
        start = project.evaluate().value
        assert project.optimize().value > start + 1e-4 * abs(start), name


def test_the_plot_shows_the_returned_layout_after_a_stop():
    cases = [[["x", [300.0, 700.0, 1000.0]], ["y", [200.0, 200.0, 200.0]]],
             [["x", [100.0, 500.0, 900.0]], ["y", [0.0, 0.0, 0.0]]]]
    project = quadratic_project(optimizer={"name": "doe_list", "options": {"cases": cases}})
    event = threading.Event()
    result = project.optimize(progress=lambda row: event.set() if row["evaluation"] == 2 else None,
                              cancel_event=event)
    figure = project.plot()
    line = next(line for line in figure.axes[0].lines if line.get_label() == "result")
    npt.assert_array_equal(line.get_xdata(), result.state["x"])


def test_fixed_neighbour_turbines_take_wind_but_do_not_count():
    from py_wake.deficit_models import IEA37SimpleBastankhahGaussianDeficit
    from py_wake.examples.data.iea37 import IEA37_WindTurbines, IEA37Site
    from py_wake.wind_farm_models import PropagateDownwind

    config = load_preset("aep_layout_basic")
    neighbours = {"x": [-1500.0, -1500.0], "y": [0.0, 500.0]}
    config["model"].update(fixed_turbines=neighbours, gradients="finite_difference")
    with_neighbours = TopFarmProject(config).evaluate().value
    alone = TopFarmProject.from_preset("aep_layout_basic").evaluate().value
    wfm = PropagateDownwind(IEA37Site(16), IEA37_WindTurbines(), IEA37SimpleBastankhahGaussianDeficit())
    x = np.concatenate([config["design_variables"]["x"]["initial"], neighbours["x"]])
    y = np.concatenate([config["design_variables"]["y"]["initial"], neighbours["y"]])
    expected = wfm(x, y, wd=config["model"]["wd"]).aep().sum(["wd", "ws"]).values[:9].sum()
    assert with_neighbours == pytest.approx(expected, rel=1e-12)
    assert with_neighbours < alone
