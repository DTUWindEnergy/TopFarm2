import sys
from importlib import import_module
from importlib.metadata import entry_points

__all__ = [
    "TopFarmProblem",
    "TopFarmGroup",
    "TopFarmParallelGroup",
    "TopFarmBaseGroup",
    "ProblemComponent",
    "TopFarmListRecorder",
    "x_key",
    "y_key",
    "z_key",
    "type_key",
    "cost_key",
    "grid_x_key",
    "grid_y_key",
    "plugins",
]
from ._modopt_compat import install_modopt_backend_guard
from ._version import __version__
from .constants import x_key, y_key, z_key, type_key, cost_key, grid_x_key, grid_y_key

# Before anything can import openmdao.api (the plugins below may): see topfarm/_modopt_compat.py
install_modopt_backend_guard()

# Lazily imported API names (kept out of module-level imports so that plain
# `import topfarm` stays light and does not pull in openmdao).
_API_HOME = {
    "TopFarmProblem": "._topfarm",
    "TopFarmGroup": "._topfarm",
    "TopFarmParallelGroup": "._topfarm",
    "TopFarmBaseGroup": "._topfarm",
    "ProblemComponent": "._topfarm",
    "TopFarmListRecorder": ".recorders",
}


def __getattr__(name):
    home = _API_HOME.get(name)
    if home is not None:
        value = getattr(import_module(home, __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__release__ = __version__

entry_pts = (  # change in the entry_points() API between Python 3.9 and 3.10
    entry_points().get("topfarm.plugins", [])
    if sys.version_info < (3, 10)
    else entry_points().select(group="topfarm.plugins")
)

plugins = {entry_point.name: entry_point.load() for entry_point in entry_pts}
