"""Packages that share a native library must load the same build of it, in any import order.

On Windows a process holds only one DLL per file name. If a PyPI wheel bundles its own copy of a
library that a conda package also links (h5py's hdf5.dll and conda-forge's hdf5.dll, which netCDF4
uses), whichever package is imported second is bound to the first one's copy and can fail with
"DLL load failed" (0xc0000139). PyWake imports netCDF4, and TopFarm imports h5py through OpenMDAO
when modopt is installed, so the order depends on the user's imports. Each order is tested in a
fresh process, since an import order can't be tested in a process that already imported them.
"""
import importlib.util
import subprocess
import sys

import pytest


@pytest.mark.parametrize("modules", [("h5py", "netCDF4"), ("netCDF4", "h5py")], ids=["h5py-first", "netCDF4-first"])
def test_hdf5_packages_import_in_any_order(modules):
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")
    code = "; ".join(f"import {m}" for m in modules)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, f"`{code}` failed:\n{result.stderr}"
