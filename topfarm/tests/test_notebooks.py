import importlib.util
from unittest.mock import patch
import matplotlib.pyplot as plt  # fmt:skip
import os
import subprocess
import uuid
import pytest
from topfarm.tests.notebook import Notebook
import topfarm
import sys
import matplotlib  # fmt:skip
matplotlib.use("Agg")


def no_show(*args, **kwargs):  # fmt:skip
    pass


def no_pause(*args, **kwargs):  # fmt:skip
    # TopFarm's plot components pause after every update (0.05 s by default); under the Agg backend
    # that is pure sleeping, which made the notebook tests spend most of their time idle
    pass


plt.show = no_show  # disable plt show that requires the user to close the plot
plt.ioff()


def get_notebooks():  # fmt:skip
    def get(path):  # fmt:skip
        return [
            Notebook(path + f)
            for f in [f for f in os.listdir(path) if f.endswith(".ipynb")]
        ]
    path = os.path.dirname(topfarm.__file__) + "/../docs/notebooks/"
    return get(path)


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


def notebook_marks(nb):  # fmt:skip
    marks = [pytest.mark.xdist_group(name=f"{uuid.uuid4()}_group")]
    required = optional_requirements.get(os.path.basename(nb.filename), [])
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    if missing:
        marks.append(pytest.mark.skip(reason=f"needs {', '.join(missing)}"))
    return marks


notebooks = get_notebooks()
notebooks = [nb for nb in notebooks if os.path.basename(nb.filename) not in excluded]
grouped_notebooks = [pytest.param(nb, marks=notebook_marks(nb)) for nb in notebooks]


# OR-Tools (which optiwindnet uses) and TensorFlow each bundle pybind11_abseil's status bindings, and
# TensorFlow cannot be imported after OR-Tools' math_opt module in the same process ("InitFromTag ...
# already defined"). A worker that ran a cable-network test earlier would fail these notebooks.
NEEDS_OWN_PROCESS = {name for name, needs in optional_requirements.items() if "tensorflow" in needs}
CHECKS = """
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.ioff()
plt.show = plt.pause = lambda *args, **kwargs: None
from topfarm.tests.notebook import Notebook
nb = Notebook(%r)
nb.check_code(); nb.check_links(); nb.remove_empty_end_cell(); nb.check_pip_header()
"""


@pytest.mark.parametrize(
    "notebook",
    grouped_notebooks,
    ids=[os.path.basename(nb.filename) for nb in notebooks],
)
def test_notebooks(notebook):
    if os.path.basename(notebook.filename) in NEEDS_OWN_PROCESS:
        done = subprocess.run([sys.executable, "-c", CHECKS % notebook.filename], capture_output=True, text=True,
                              timeout=1800, check=False)
        assert done.returncode == 0, notebook.filename + " failed\n" + done.stderr[-4000:]
        return
    with patch("matplotlib.pyplot.show", no_show), patch("matplotlib.pyplot.pause", no_pause):
        try:
            notebook.check_code()
            notebook.check_links()
            notebook.remove_empty_end_cell()
            notebook.check_pip_header()
        except Exception as e:
            raise Exception(notebook.filename + " failed") from e
