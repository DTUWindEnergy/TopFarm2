from pathlib import Path

import pytest

from topfarm.project import TopFarmProject, show_help
from topfarm.project.constraints import CONSTRAINTS
from topfarm.project.help import TOPICS, help_text
from topfarm.project.models import OBJECTIVES
from topfarm.project.models.pywake import NEEDS_TURBULENCE, WAKE_MODELS
from topfarm.project.optimizers import OPTIMIZERS
from topfarm.project.presets import PRESETS, load_preset

# AEP of the aep_layout_basic preset at the starting commit 764dbcf; the other wake models did not run there
BASELINE_AEP = {
    "bastankhahgaussian": 167.13508545286186,
    "fuga": 202.94270048632154,
    "gcl": 182.24885845750165,
    "iea37simplebastankhahgaussian": 175.12002739120368,
    "noj": 187.6471120862464,
    "nowake": 264.114,
    "turbogaussian": 163.786559639119,
    "turbonoj": 184.42035547649616,
}


@pytest.mark.parametrize("topic", [None, *(topic for group in TOPICS.values() for topic in group)])
def test_every_topic_has_help(topic):  # TOPICS is also the GUI's Help list
    text = help_text(topic)
    assert text and "No help on" not in text


def test_the_quick_reference_names_every_table_entry():
    reference = (Path(__file__).parents[4] / "docs" / "project_api" / "quick_reference.md").read_text(
        encoding="utf-8")
    missing = [name for name in [*OBJECTIVES, *CONSTRAINTS, *OPTIMIZERS, *PRESETS] if f"`{name}`" not in reference]
    assert missing == []


def test_help_lists_every_key_of_a_table():
    text = help_text("aep")
    for field in OBJECTIVES["aep"].fields:
        assert f"  {field.name}:" in text
    assert "default 'noj'" in text


def test_unknown_help_topic_suggests_a_name(capsys):
    show_help("spacng")
    assert "Did you mean 'spacing'?" in capsys.readouterr().out


@pytest.mark.parametrize("name", WAKE_MODELS)
def test_wake_models_give_the_starting_commit_aep(name):
    model = {**load_preset("aep_layout_basic")["model"], "wake_model": name}
    if name in NEEDS_TURBULENCE:
        model["turbulence_model"] = "crespohernandez"
    if name in ("gcl", "fuga"):
        model["gradients"] = "finite_difference"  # PyWake's exact gradients are wrong for them
    value = TopFarmProject.from_preset("aep_layout_basic", model=model).evaluate().value
    old = BASELINE_AEP.get(name)
    if old is not None:
        assert value == pytest.approx(old, rel=1e-5)  # PyWake updates move some in the 6th digit
    else:
        assert name in NEEDS_TURBULENCE and value > 0


def test_a_wake_model_class_with_options_and_an_instance_work():
    from py_wake.deficit_models import NOJDeficit

    model = load_preset("aep_layout_basic")["model"]
    by_class = TopFarmProject.from_preset("aep_layout_basic", model={
        **model, "wake_model": NOJDeficit, "wake_model_options": {"k": 0.05}}).evaluate().value
    by_instance = TopFarmProject.from_preset("aep_layout_basic", model={
        **model, "wake_model": NOJDeficit(k=0.05)}).evaluate().value
    assert by_class == by_instance
    assert by_class != pytest.approx(BASELINE_AEP["noj"])
