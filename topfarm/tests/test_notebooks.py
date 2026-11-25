"""Check the documentation notebooks and execute them in Jupyter kernels (with --notebooks, pixi run docs)."""
import importlib.util
import re
from pathlib import Path

import nbformat
import pytest

import topfarm
from topfarm.tests.notebook_runner import code_cells

pytestmark = pytest.mark.notebook

NOTEBOOK_DIR = Path(topfarm.__file__).parents[1] / "docs" / "notebooks"

excluded = [
    "wind_farm_cluster.ipynb",  # too long runtime
]

# notebooks that need optional packages; they are skipped where those aren't installed
optional_requirements = {
    "external_drivers.ipynb": ["pymoo", "modopt", "pyoptsparse"],  # in the pixi default and py314 environments
    # PyWake's DTU 10MW load surrogate
    "layout_and_loads.ipynb": ["surrogates_interface", "tensorflow"],
    "wake_steering_and_loads.ipynb": ["surrogates_interface", "tensorflow"],
}

PIP_HEADER = """# Install TopFarm if needed
import importlib
if not importlib.util.find_spec("topfarm"):
    %pip install git+https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2.git"""


def notebook_paths():
    return [p for p in sorted(NOTEBOOK_DIR.glob("*.ipynb")) if p.name not in excluded]


def notebook_param(path):
    marks = []
    required = optional_requirements.get(path.name, [])
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    if missing:
        marks.append(pytest.mark.skip(reason=f"needs {', '.join(missing)}"))
    return pytest.param(path, marks=marks, id=path.name)


@pytest.mark.parametrize("path", notebook_paths(), ids=lambda p: p.name)
def test_notebook_format(path):
    nb = nbformat.read(path, as_version=4)
    code = code_cells(nb)
    assert not code or code[0].source.strip() == PIP_HEADER, \
        f"the first code cell must be the pip install header:\n{PIP_HEADER}"
    last = nb.cells[-1] if nb.cells else None
    assert last is None or last.cell_type != "code" or last.source.strip(), "the notebook ends with an empty code cell"
    text = "\n".join(cell.source for cell in nb.cells if cell.cell_type == "markdown")
    for label, url in re.findall(r"\[([^]]*)]\(([^)]*)\)", text):
        if url.startswith("../_static"):
            assert (path.parent / url).is_file(), f"missing link target: [{label}]({url})"


@pytest.mark.executes_notebook
@pytest.mark.parametrize("path", [notebook_param(p) for p in notebook_paths()])
def test_notebooks(path, run_notebook):
    run_notebook(path)
