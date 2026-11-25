import os
from functools import partial

import matplotlib  # fmt: skip
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def run_around_tests():
    plt.ioff()
    yield
    plt.close("all")


def pytest_addoption(parser):
    group = parser.getgroup("notebooks", "documentation notebooks")
    group.addoption("--notebooks", action="store_true",
                    help="check and execute the documentation notebooks (the tests marked notebook), which are "
                         "deselected otherwise; CI executes them only in the docs build (pixi run docs)")
    group.addoption("--executed-notebooks", metavar="DIR",
                    help="also save each executed notebook, figures included, at its path relative to "
                         "docs/notebooks under DIR, for docs/build_html.py; implies --notebooks")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--notebooks") or config.getoption("--executed-notebooks"):
        return
    keep, deselected = [], []
    for item in items:
        if item.get_closest_marker("notebook"):
            deselected.append(item)
        else:
            keep.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = keep


@pytest.fixture
def run_notebook(tmp_path, monkeypatch, request):
    """Run a notebook in a fresh kernel with a temporary working directory."""
    from topfarm.tests.notebook_runner import execute_notebook

    # Prefer the environment's python3 kernelspec over a user's kernelspec.
    monkeypatch.setenv("JUPYTER_PREFER_ENV_PATH", "1")
    return partial(execute_notebook, cwd=tmp_path, save_dir=request.config.getoption("--executed-notebooks"))


def pytest_generate_tests(metafunc):
    os.environ["OPENMDAO_WORKDIR"] = os.path.join(os.path.dirname(__file__), ".testout")
    os.environ["OPENMDAO_REPORTS"] = "0"
