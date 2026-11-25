"""Every project-API notebook runs top to bottom (with --notebooks, pixi run docs)."""

from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.notebook,
    pytest.mark.filterwarnings(
        "ignore:Proactor event loop does not implement add_reader family of methods required for zmq:RuntimeWarning"
    ),
]

FOLDER = Path(__file__).resolve().parents[4] / "docs" / "notebooks" / "project_api"
NOTEBOOKS = sorted(path.name for path in FOLDER.glob("*.ipynb"))


@pytest.mark.executes_notebook
@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs(name, run_notebook):
    if name == "Simple_Topfarm_optiwindnet.ipynb":
        pytest.importorskip("optiwindnet")
    run_notebook(FOLDER / name, timeout=900)
