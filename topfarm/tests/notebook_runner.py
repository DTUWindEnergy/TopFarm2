"""Execute documentation notebooks in test kernels, and optionally save them for the docs."""

import os
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

import topfarm

DOCS_NOTEBOOKS = Path(topfarm.__file__).parents[1] / "docs" / "notebooks"

# Disable package installation even if a notebook detects a missing package or version.
PIP_INSTALL = re.compile(r"^(\s*)[%!]\s*pip\s+install\b.*$", re.MULTILINE)

# Runs in the kernel before the notebook's cells
KERNEL_SETUP = """\
def _topfarm_test_setup():
    # Don't pause between XYPlotComp updates
    import topfarm.plotting
    init = topfarm.plotting.XYPlotComp.__init__

    def init_without_delay(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.delay = 0
    topfarm.plotting.XYPlotComp.__init__ = init_without_delay
    # tqdm (used by PyWake) creates a multiprocessing lock by default, which on Python 3.14 starts
    # multiprocessing's resource tracker as a child of the kernel. That child ignores SIGTERM, and
    # ipykernel's shutdown spends ~30 s on it (ipykernel 7.4); a thread lock starts no child
    try:
        import threading
        import tqdm
    except ImportError:
        return
    tqdm.tqdm.set_lock(threading.RLock())


_topfarm_test_setup()
del _topfarm_test_setup
"""

# Runs after KERNEL_SETUP when the executed notebook isn't saved for the docs. Rendering every XYPlotComp
# update to an image about doubled the run time.
NO_FIGURES = "get_ipython().run_line_magic('config', 'InlineBackend.figure_formats = set()')"

# Runs after KERNEL_SETUP when the executed notebook is saved for the docs: what the docs build did when it
# executed the notebooks (docs/conf.py, nbsphinx_execute_arguments). Keras logs through absl's Python
# logger, so loading the load surrogates would put warnings on the pages
DOCS_SETUP = """\
get_ipython().run_line_magic('matplotlib', 'inline')
try:
    import absl.logging
except ImportError:
    pass
else:
    absl.logging.set_verbosity('error')
"""
# Set in the docs build's environment by docs/conf.py and inherited by the kernels: keep TensorFlow's and
# jax's C++ logging off the pages
DOCS_KERNEL_ENV = {"TF_CPP_MIN_LOG_LEVEL": "3", "GLOG_minloglevel": "3", "JAX_PLATFORMS": "cpu"}


def code_cells(nb):
    return [cell for cell in nb.cells if cell.cell_type == "code" and cell.source.strip()]


def execute_notebook(path, cwd, timeout=1800, save_dir=None):
    """Execute the notebook in a new kernel with ``cwd`` as working directory; ``timeout`` is per cell.

    With ``save_dir``, figures are rendered and the executed notebook is saved, as it is in the docs, at
    its path relative to docs/notebooks under ``save_dir``: without the cells added here, with its
    original source, and numbered from 1.

    Raises nbclient's CellExecutionError, which shows the failing cell and its traceback."""
    path = Path(path)
    nb = nbformat.read(path, as_version=4)
    if not code_cells(nb):
        if save_dir:
            _save(nb, path, save_dir)
        return
    original_sources = [(cell, cell.source) for cell in code_cells(nb)]
    for cell in code_cells(nb):
        cell.source = PIP_INSTALL.sub(r"\1pass  # pip install disabled in tests", cell.source)
    setup = [KERNEL_SETUP, DOCS_SETUP if save_dir else NO_FIGURES]
    nb.cells[:0] = [nbformat.v4.new_code_cell(code) for code in setup]
    # Let the kernel, which starts in cwd and runs this interpreter, import the topfarm under test
    # rather than another installed copy
    pythonpath = [str(Path(topfarm.__file__).parents[1]), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in pythonpath if p))
    if save_dir:
        env = {**DOCS_KERNEL_ENV, **env}
    # A fresh kernel isolates incompatible imports such as TensorFlow and OR-Tools' math_opt.
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(cwd)}})
    client.execute(env=env)
    if save_dir:
        del nb.cells[:len(setup)]
        for cell, source in original_sources:
            cell.source = source
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            if cell.execution_count:
                cell.execution_count -= len(setup)
            for output in cell.outputs:
                if output.get("execution_count"):
                    output.execution_count -= len(setup)
        _save(nb, path, save_dir)


def _save(nb, path, save_dir):
    save_to = Path(save_dir) / path.resolve().relative_to(DOCS_NOTEBOOKS)
    save_to.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, save_to)
