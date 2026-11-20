import copy

import numpy as np
import pytest

from topfarm.project import ConfigError, TopFarmProject, validate_config
from topfarm.project.constraints import CONSTRAINTS
from topfarm.project.models import OBJECTIVES
from topfarm.project.optimizers import OPTIMIZERS
from topfarm.project.presets import PRESETS, load_preset
from topfarm.project.schema import KIND_TEXT, check_value
from topfarm.project.validation import (DESIGN_VARIABLE_FIELDS, OBJECTIVE_FIELDS, PROBLEM_FIELDS, TERM_FIELDS,
                                        errors)


def quadratic(**changes):
    config = load_preset("quadratic_basic")
    config.update(changes)
    return config


def error_paths(config):
    return [issue.path for issue in errors(validate_config(config)[0])]


def all_fields():
    for objective in OBJECTIVES.values():
        yield from objective.fields
    for constraint in CONSTRAINTS.values():
        yield from constraint.fields
    for optimizer in OPTIMIZERS.values():
        yield from optimizer.fields
    yield from DESIGN_VARIABLE_FIELDS + PROBLEM_FIELDS
    for fields in [*OBJECTIVE_FIELDS.values(), *TERM_FIELDS.values()]:
        yield from fields


def test_every_field_has_a_known_kind_and_a_default_that_fits():
    for field in all_fields():
        assert field.kind in KIND_TEXT, field
        assert field.help, field
        if field.default is not None:
            assert check_value(field, field.default) is None, field


@pytest.mark.parametrize("name", PRESETS)
def test_presets_are_valid_and_canonical_configs_validate_to_themselves(name):
    issues, canonical = validate_config(load_preset(name))
    assert issues == []
    again_issues, again = validate_config(copy.deepcopy(canonical))
    assert again_issues == [] and again == canonical


def test_canonical_config_fills_every_default():
    _, canonical = validate_config(load_preset("quadratic_basic"))
    assert canonical["optimizer"] == {"name": "SLSQP",
                                      "options": {"maxiter": 200, "tol": 1e-8, "disp": False, "settings": {}}}
    assert canonical["design_variables"]["x"] == {"initial": [100.0, 500.0, 900.0], "lower": None, "upper": None}
    assert canonical["constraints"]["xy_boundary"]["type"] == "convex_hull"
    assert canonical["problem"] == {"expected_cost": 1.0}
    assert canonical["seed"] is None


def test_unknown_names_are_errors_with_a_suggestion():
    config = quadratic(plot=None, objective="quadratc")
    config["constraints"]["spacing"]["min_spacng"] = 3
    config["optimizer"] = {"name": "slsqp"}
    issues = errors(validate_config(config)[0])
    by_path = {issue.path: issue for issue in issues}
    assert by_path["plot"].message == "unknown section."
    assert "quadratic" in by_path["objective"].fix
    assert "min_spacing" in by_path["constraints.spacing.min_spacng"].fix
    assert "SLSQP" in by_path["optimizer.name"].fix


def test_constructor_raises_every_problem_at_once():
    with pytest.raises(ConfigError) as caught:
        TopFarmProject(quadratic(objective="nope", optimizer={"name": "nope"}))
    assert {issue.path for issue in caught.value.issues} == {"objective", "optimizer.name"}
    assert "2 problem(s)" in str(caught.value)


@pytest.mark.parametrize("design, path", [
    ({"x": {"initial": [0.0, 1.0]}}, "design_variables.y"),
    ({"x": {"initial": [0.0, 1.0]}, "y": {"initial": [0.0]}}, "design_variables.y.initial"),
    ({"x": {"initial": [0.0, 1.0], "lower": 0.0}, "y": {"initial": [0.0, 1.0]}}, "design_variables.x"),
    ({"x": {"initial": [0.0, 5.0], "lower": 0.0, "upper": 1.0}, "y": {"initial": [0.0, 1.0]}},
     "design_variables.x.initial"),
    ({"x": {"initial": [0.0, 1.0], "lower": 2.0, "upper": 1.0}, "y": {"initial": [0.0, 1.0]}}, "design_variables.x"),
    ({"x": {"initial": [0.0, 1.0]}, "y": {"initial": [0.0, 1.0]}, "yaww": {"initial": [0, 0]}},
     "design_variables.yaww"),
    ({"x": [0.0, 1.0], "y": {"initial": [0.0, 1.0]}}, "design_variables.x"),
])
def test_design_variable_rules(design, path):
    assert path in error_paths({"design_variables": design, "objective": "custom", "model": {"cost_function": abs}})


def test_type_needs_whole_numbers_a_range_and_an_integer_optimizer():
    config = quadratic(objective="custom", model={"cost_function": abs})
    config["design_variables"]["type"] = {"initial": [0, 0, 0], "lower": 0, "upper": 1}
    assert error_paths(config) == ["design_variables.type"]  # SLSQP cannot optimize integers
    config["optimizer"] = {"name": "ga"}
    config["design_variables"]["type"] = {"initial": [0, 0.5, 1]}
    assert sorted(error_paths(config)) == ["design_variables.type", "design_variables.type.initial"]


def test_every_design_variable_is_checked_and_a_bad_one_does_not_break_the_model_checks():
    config = quadratic(plot=None)
    config["design_variables"]["x"].update(lower=[0.0, 0.0], upper=1000.0)
    config["design_variables"]["y"].update(lower=10.0, upper=0.0)
    assert error_paths(config) == ["plot", "design_variables.x.lower", "design_variables.y"]
    config["design_variables"]["x"] = {"initial": 5}
    assert error_paths(config) == ["plot", "design_variables.x.initial"]


def test_a_design_variable_no_objective_reads_is_an_error():
    config = quadratic()
    config["design_variables"]["yaw"] = {"initial": [0.0, 0.0, 0.0]}
    assert error_paths(config) == ["design_variables.yaw"]


def test_model_keys_follow_the_objective():
    assert error_paths(quadratic(model={})) == ["model.optimal_state"]
    assert error_paths(quadratic(model={"optimal_state": [[0, 0]] * 3, "site": "iea37"})) == ["model.site"]
    assert error_paths(quadratic(model={"optimal_state": [[0, 0]] * 2})) == ["model.optimal_state"]
    assert error_paths(quadratic(model={"optimal_state": [[0, 0], [1]]})) == ["model.optimal_state"]  # not a crash


def test_turbulence_dependent_wake_models_need_a_turbulence_model():
    from py_wake.deficit_models import NOJLocalDeficit

    from topfarm.project.models.pywake import NEEDS_TURBULENCE, WAKE_MODELS, make

    assert set(NEEDS_TURBULENCE) == {name for name in WAKE_MODELS if make(WAKE_MODELS, name).TI_key == "TI_eff_ilk"}
    config = load_preset("aep_layout_basic")
    config["model"]["wake_model"] = "zonggaussian"
    issues = errors(validate_config(config)[0])
    assert [issue.path for issue in issues] == ["model.turbulence_model"] and "crespohernandez" in issues[0].fix
    config["model"]["turbulence_model"] = "crespohernandez"
    assert error_paths(config) == []
    config["model"] = {**load_preset("aep_layout_basic")["model"], "wake_model": NOJLocalDeficit}  # a class
    assert error_paths(config) == ["model.turbulence_model"]
    config["model"]["wake_model_options"] = {"use_effective_ti": False}
    assert error_paths(config) == []
    config["model"]["wake_model_options"] = {"no_such_option": 1}
    assert error_paths(config) == ["model.wake_model_options"]


def test_a_ready_wind_farm_model_replaces_the_site_turbines_and_wake_model():
    config = load_preset("aep_layout_basic")
    config["model"] = {}
    assert error_paths(config) == ["model.site", "model.wind_turbines"]
    config["model"] = {"wind_farm_model": object(), "site": "iea37"}
    assert error_paths(config) == ["model.site"]
    config["model"] = {"wind_farm_model": object(), "wake_model": "bastankhahgaussian"}
    assert error_paths(config) == ["model.wake_model"]


@pytest.mark.parametrize("objective, path", [
    ({"method": "weighted_sum", "terms": [{"name": "aep"}]}, "objective.terms"),
    ({"method": "weighted_sum", "terms": [{"name": "aep"}, {"name": "aep"}]}, "objective.terms"),
    ({"method": "weighted_sum", "terms": [{"name": "aep"}, {"name": "npv", "epsilon": 1.0}]},
     "objective.terms[1].epsilon"),
    ({"method": "epsilon_constraint", "terms": [{"name": "aep"}, {"name": "npv"}]}, "objective.terms[1].epsilon"),
    ({"method": "epsilon_constraint", "terms": [{"name": "aep", "epsilon": 1.0}, {"name": "npv", "epsilon": 1.0}]},
     "objective.terms[0].epsilon"),
    ({"method": "epsilon_constraint", "normalize": True, "terms": [{"name": "aep"}, {"name": "npv", "epsilon": 1.0}]},
     "objective.normalize"),
    ({"method": "weighted_sum", "terms": [{"name": "aep"}, {"name": "aep_load"}]}, "objective.terms"),
    ({"method": "pareto", "terms": []}, "objective.method"),
])
def test_multi_objective_rules(objective, path):
    config = load_preset("npv_layout_finance")
    config["objective"] = objective
    assert path in error_paths(config)


@pytest.mark.parametrize("changes, message", [
    ({"optimizer": {"name": "L-BFGS-B"}}, "L-BFGS-B ignores constraints."),
    ({"optimizer": {"name": "sgd"}, "constraints": {"spacing": {"min_spacing": 50.0}}}, "sgd needs exactly"),
    ({"optimizer": {"name": "random_search", "options": {"randomizer": "type_and_position"}}}, "type_and_position"),
    ({"optimizer": {"name": "doe_lhs"}, "constraints": {}}, "needs lower and upper"),
])
def test_rules_across_sections(changes, message):
    issues = errors(validate_config(quadratic(**changes))[0])
    assert any(message in issue.message for issue in issues), issues


def test_epsilon_constraint_needs_an_optimizer_that_keeps_constraints():
    config = load_preset("npv_layout_finance")
    config["objective"] = {"method": "epsilon_constraint", "terms": [{"name": "aep"}, {"name": "npv", "epsilon": 0.0}]}
    config["optimizer"] = {"name": "ga"}
    assert error_paths(config) == ["optimizer.name"]


def test_per_type_lists_need_the_type_design_variable_and_a_value_per_type():
    config = quadratic()
    config["constraints"]["spacing"]["min_spacing"] = [50.0, 80.0]
    assert error_paths(config) == ["constraints.spacing.min_spacing"]
    config.update(objective="custom", model={"cost_function": abs}, optimizer={"name": "ga"})
    config["design_variables"]["type"] = {"initial": [0, 1, 1], "lower": 0, "upper": 2}
    assert error_paths(config) == ["constraints.spacing.min_spacing"]  # types 0..2, but two distances


@pytest.mark.parametrize("value, kind, ok", [
    (1, "number", True), (True, "number", False), (float("nan"), "number", False),
    (0, "positive", False), (2, "count", True), (2.0, "count", False), (0, "integer", True),
    ([1, 2], "numbers", True), ([[1, 2]], "numbers", False), ("12", "numbers", False),
    ([[0, 0], [1, 1]], "points", True), ([0, 1, 2], "points", False), ([1, 2], "point", True),
    (3.0, "number_or_numbers", True), ({}, "dict", True), (abs, "callable", True),
])
def test_check_value_kinds(value, kind, ok):
    from topfarm.project.schema import Field

    assert (check_value(Field("key", kind, "help"), value) is None) == ok


def warnings_of(config):
    return [(issue.path, issue.message) for issue in validate_config(config)[0] if issue.level == "warning"]


def test_a_seed_on_an_optimizer_without_randomness_is_a_warning():
    assert warnings_of(quadratic(seed=1))[0][0] == "seed"
    assert warnings_of(quadratic(seed=1, optimizer={"name": "doe_lhs"})) == []


def test_an_unbounded_wind_farm_is_a_warning():
    config = load_preset("npv_layout_finance")
    config["constraints"] = {"spacing": {"min_spacing": 320.0}}
    assert [path for path, _ in warnings_of(config)] == ["constraints"]
    config["design_variables"]["x"].update(lower=0.0, upper=1000.0)
    config["design_variables"]["y"].update(lower=0.0, upper=1000.0)
    assert warnings_of(config) == []
    assert warnings_of(quadratic(constraints={})) == []  # the quadratic optimum is finite


def test_a_huge_full_factorial_grid_is_a_warning():
    assert warnings_of(quadratic(optimizer={"name": "doe_full_factorial", "options": {"levels": 3}})) == []
    config = load_preset("aep_layout_basic")
    config["optimizer"] = {"name": "doe_full_factorial", "options": {"levels": 3}}
    assert warnings_of(config) == [("optimizer.options.levels", "makes a grid of 387,420,489 layouts.")]


def test_the_constructor_turns_warnings_into_python_warnings():
    with pytest.warns(UserWarning, match="seed: has no effect on SLSQP"):
        TopFarmProject(quadratic(seed=1))


def bounded(config, low=0.0, high=1000.0):
    for name in ("x", "y"):
        config["design_variables"][name].update(lower=low, upper=high)
    return config


def test_sgd_refuses_bounds_other_variables_and_load_limits():
    config = quadratic(optimizer={"name": "sgd"})
    assert error_paths(config) == []
    assert error_paths(bounded(quadratic(optimizer={"name": "sgd"}))) == ["design_variables.x", "design_variables.y"]
    config = quadratic(optimizer={"name": "sgd"}, objective="custom", model={"cost_function": abs})
    config["design_variables"]["z"] = {"initial": [100.0, 100.0, 100.0]}
    assert error_paths(config) == ["design_variables.z"]
    loads = {"aep_load_function": abs, "max_loads": [1.0]}
    assert error_paths(quadratic(optimizer={"name": "sgd"}, objective="aep_load", model=loads)) == ["optimizer.name"]
    config = quadratic(optimizer={"name": "sgd"})
    config["constraints"]["xy_boundary"]["exclusion_zones"] = [[[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]]
    assert error_paths(config) == ["constraints.xy_boundary.exclusion_zones"]


def test_random_search_refuses_variables_it_never_moves():
    config = quadratic(optimizer={"name": "random_search"}, objective="custom", model={"cost_function": abs})
    config["design_variables"]["yaw"] = {"initial": [0.0, 0.0, 0.0], "lower": -30.0, "upper": 30.0}
    assert error_paths(config) == ["design_variables.yaw"]


def test_a_multi_farm_boundary_does_not_count_as_sampling_bounds():
    areas = {"geometry": [[[0, -10], [600, -10], [600, 10], [0, 10]], [[800, -10], [1000, -10], [1000, 10]]],
             "wt_groups": [[0, 1], [2]], "type": "polygon"}
    config = quadratic(optimizer={"name": "ga"}, constraints={"multi_wf_boundary": areas})
    assert error_paths(config) == ["design_variables.x", "design_variables.y"]
    assert error_paths(bounded(config)) == []


def test_aep_load_gradient_needs_exactly_one_input_key():
    model = {"aep_load_function": abs, "max_loads": [1.0], "aep_load_gradient": abs}
    assert error_paths(quadratic(objective="aep_load", model=model)) == ["model.aep_load_gradient"]
    assert error_paths(quadratic(objective="aep_load", model={**model, "input_keys": ["x"]})) == []


def test_seeds_must_suit_numpy():
    assert error_paths(quadratic(seed=2**32, optimizer={"name": "doe_lhs"})) == ["seed"]
    assert error_paths(quadratic(seed=np.int64(3), optimizer={"name": "doe_lhs"})) == []


def test_ga_bits_must_name_continuous_design_variables():
    config = quadratic(objective="custom", model={"cost_function": abs},
                       optimizer={"name": "ga", "options": {"bits": {"type": 8, "xx": 8}}})
    config["design_variables"]["type"] = {"initial": [0, 0, 0], "lower": 0, "upper": 1}
    assert error_paths(config) == ["optimizer.options.bits.type", "optimizer.options.bits.xx"]


def test_multi_farm_groups_must_cover_every_turbine_once():
    areas = {"geometry": [[[0, -10], [600, -10], [600, 10]]], "wt_groups": [[0, 1]], "type": "polygon"}
    assert error_paths(quadratic(constraints={"multi_wf_boundary": areas})) == [
        "constraints.multi_wf_boundary.wt_groups"]
    areas.update(wt_groups=[[0, 1], [2]])
    assert error_paths(quadratic(constraints={"multi_wf_boundary": areas})) == [
        "constraints.multi_wf_boundary.geometry"]
    areas.update(geometry=areas["geometry"] * 2, wt_groups=[[0, 1], ["2"]])
    assert error_paths(quadratic(constraints={"multi_wf_boundary": areas})) == [
        "constraints.multi_wf_boundary.wt_groups"]
    del areas["type"]
    assert error_paths(quadratic(constraints={"multi_wf_boundary": areas})) == ["constraints.multi_wf_boundary.type"]


def test_an_xy_boundary_needs_three_points_unless_it_is_a_rectangle():
    two = {"vertices": [[0.0, 0.0], [1000.0, 1000.0]]}
    assert error_paths(quadratic(constraints={"xy_boundary": two})) == ["constraints.xy_boundary.vertices"]
    assert error_paths(quadratic(constraints={"xy_boundary": {**two, "type": "rectangle"}})) == []
    zoned = {**quadratic()["constraints"]["xy_boundary"], "exclusion_zones": [two["vertices"]]}
    assert error_paths(quadratic(constraints={"xy_boundary": zoned})) == ["constraints.xy_boundary.exclusion_zones"]


def test_the_cable_buffer_needs_a_border_or_obstacles_and_no_minus_sign():
    network = {"substations": [[500.0, 500.0]], "cables": [[2, 2000.0]]}
    assert error_paths(quadratic(objective="network_cost", model={**network, "buffer": 10.0})) == ["model.buffer"]
    network["border"] = [[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0]]
    assert error_paths(quadratic(objective="network_cost", model={**network, "buffer": 10.0})) == []
    assert error_paths(quadratic(objective="network_cost", model={**network, "buffer": -10.0})) == ["model.buffer"]


def test_a_matrix_of_load_limits_needs_an_optimizer_with_real_constraints():
    model = {"aep_load_function": abs, "max_loads": [[1.0, 1.0], [1.0, 1.0]]}
    assert error_paths(bounded(quadratic(objective="aep_load", model=model, optimizer={"name": "ga"}))) == [
        "model.max_loads"]
    assert error_paths(quadratic(objective="aep_load", model=model)) == []


def test_finance_inputs_that_cannot_be_computed():
    config = load_preset("npv_layout_finance")
    config["model"]["lifetime"] = 0
    assert error_paths(config) == ["model.lifetime"]
    config["model"].update(lifetime=25, discount_rate=-1.0)
    assert error_paths(config) == ["model.discount_rate"]
    config["model"].update(discount_rate=0.05, lifetime=np.int64(3), opex_per_year=[1.0, 2.0])
    assert error_paths(config) == ["model.opex_per_year"]


def test_fixed_turbines_rules():
    def paths(fixed, **model):
        config = load_preset("aep_layout_basic")
        config["model"].update({"fixed_turbines": fixed, "gradients": "finite_difference", **model})
        return error_paths(config)

    assert paths({"x": [2000.0], "y": [0.0]}) == []
    assert paths({"x": [2000.0], "y": [0.0, 1.0]}) == ["model.fixed_turbines"]
    assert paths({"x": [2000.0], "y": [0.0], "h": [90.0]}) == ["model.fixed_turbines.h"]
    assert paths({"x": [2000.0], "y": [0.0], "type": "oops"}) == ["model.fixed_turbines.type"]
    assert paths({"x": [2000.0], "y": [0.0], "type": [0.9]}) == ["model.fixed_turbines.type"]
    assert paths({"x": [2000.0], "y": [0.0]}, gradients="exact") == ["model.gradients"]


def test_shear_needs_a_site_name_and_fixed_types_one_index_per_turbine():
    config = load_preset("aep_layout_basic")
    config["model"].update(site=object(), shear_exponent=0.1, types=[0, 0])
    assert error_paths(config) == ["model.shear_exponent", "model.types"]
    config["model"].update(site="iea37", types=[0] * 9)
    assert error_paths(config) == []


def test_a_constraint_value_is_checked_while_another_section_has_errors():
    config = load_preset("aep_layout_basic")
    config["design_variables"]["y"] = {}
    config["constraints"]["spacing"]["min_spacing"] = 0
    assert error_paths(config) == ["design_variables.y.initial", "constraints.spacing.min_spacing"]
