"""Importing topfarm first keeps modOpt from switching matplotlib's backend (topfarm/_modopt_compat.py).

Checked in a fresh interpreter, since modOpt switches the backend only when it is first imported.
"""
import importlib.util
import subprocess
import sys

import pytest

CHECKS = """
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot
calls = []
use = matplotlib.use
def recording_use(*args, **kwargs):
    calls.append(args)
    return use(*args, **kwargs)
matplotlib.use = recording_use
import topfarm
import openmdao.api
import modopt.core.visualization as visualization
switches = [args for args in calls if args[0].lower() != 'agg']  # OpenMDAO re-sets the backend in use
assert not switches, f'matplotlib.use was called with {switches}'
assert matplotlib.get_backend() == 'agg', matplotlib.get_backend()
assert visualization.plt is not None, 'modopt disabled its plotting'
"""


def test_importing_modopt_after_topfarm_keeps_the_matplotlib_backend():
    if importlib.util.find_spec("modopt") is None:
        pytest.skip("needs modopt")
    result = subprocess.run([sys.executable, "-c", CHECKS], capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stderr
