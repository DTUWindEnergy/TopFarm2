"""Every project-API notebook runs top to bottom, and is stored without outputs."""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
ExecutePreprocessor = pytest.importorskip("nbconvert.preprocessors").ExecutePreprocessor

pytestmark = pytest.mark.filterwarnings(
    "ignore:Proactor event loop does not implement add_reader family of methods required for zmq:RuntimeWarning"
)

FOLDER = Path(__file__).resolve().parents[4] / "docs" / "notebooks" / "project_api"
NOTEBOOKS = [
    "Project_API_Quick_Start.ipynb",
    "Project_API_Guided_Project_Build.ipynb",
    "Project_API_MultiObjective_Examples.ipynb",
    "Project_API_Wake_Models_Discovery.ipynb",
    "Project_API_Advanced_Models_Workflows.ipynb",
    "Project_API_Studies.ipynb",
    "Project_API_Optimizers_And_Scaling.ipynb",
    "Simple_Topfarm_optiwindnet.ipynb",
    "Project_API_More_Features.ipynb",
    "Project_API_From_Classic_TopFarm.ipynb",
    "API_demo.ipynb",
]


def test_the_list_matches_the_folder():
    assert sorted(NOTEBOOKS) == sorted(path.name for path in FOLDER.glob("*.ipynb"))


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs(name, tmp_path, monkeypatch):
    monkeypatch.delenv("COV_CORE_SOURCE", raising=False)  # coverage in a kernel outside the repo misses its omit list
    if name == "Simple_Topfarm_optiwindnet.ipynb":
        pytest.importorskip("optiwindnet")
    notebook = nbformat.read(FOLDER / name, as_version=4)
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(notebook, {"metadata": {"path": str(tmp_path)}})


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_is_stored_without_outputs(name):
    notebook = nbformat.read(FOLDER / name, as_version=4)
    assert all(not cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code")
