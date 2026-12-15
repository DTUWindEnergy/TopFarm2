"""Keep modOpt from switching matplotlib's backend when it is imported.

modOpt calls ``matplotlib.use('TkAgg')`` when ``modopt.core.visualization`` is imported, and every
``import modopt`` loads that module. Importing ``openmdao.api`` (OpenMDAO >= 3.45) imports modOpt
whenever it is installed, so TopFarm's own imports trigger it. In a Jupyter notebook figures then
stop being displayed: OpenMDAO restores the backend's name afterwards, but the switch has already
started IPython's tk event loop and the inline backend's display hook is never registered. Without
a display, the switch makes later figures fail to load the backend.

The guard below makes ``matplotlib.use`` do nothing while that one module runs, so matplotlib keeps
the backend chosen by the user, ``MPLBACKEND``, matplotlibrc or a notebook's ``%matplotlib``. It
only helps when ``topfarm`` is imported before modOpt (directly or through ``openmdao.api``).

Upstream issue: https://github.com/LSDOlab/modopt/issues/11
Remove this module, its call in ``topfarm/__init__.py`` and ``topfarm/tests/test_modopt_compat.py``
once the modOpt version pinned in ``pyproject.toml`` no longer calls ``matplotlib.use`` on import.
"""
import sys
from importlib.machinery import PathFinder

_MODULE = "modopt.core.visualization"


def _ignore_backend_switch(*args, **kwargs):
    pass


class _ModoptBackendGuard:
    """Meta path finder that wraps the loader of ``modopt.core.visualization``."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname != _MODULE:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_module_keeping_backend(module):
            try:
                import matplotlib
            except ImportError:
                return exec_module(module)
            use = matplotlib.use
            matplotlib.use = _ignore_backend_switch
            try:
                exec_module(module)
            finally:
                matplotlib.use = use

        spec.loader.exec_module = exec_module_keeping_backend
        return spec


def install_modopt_backend_guard():
    """Put the guard first on ``sys.meta_path``; calling it again does nothing."""
    if not any(isinstance(finder, _ModoptBackendGuard) for finder in sys.meta_path):
        sys.meta_path.insert(0, _ModoptBackendGuard())
