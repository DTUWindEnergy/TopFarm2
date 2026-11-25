"""Build the HTML docs with the notebooks executed by the notebook tests (pixi run docs).

The notebook tests save each executed notebook, outputs and figures included, under
docs/build/executed-notebooks (pixi run notebooks). This copies the docs sources to docs/build/source,
replaces the notebooks there with the executed ones and builds docs/build/html from the copy, so the
notebooks run once, in the tests, and the sources in docs/notebooks stay without outputs.

Sphinx doesn't execute notebooks here (nbsphinx_execute=never). Every notebook must have an executed copy,
except those the notebook tests exclude (topfarm/tests/test_notebooks.py), which are rendered without
outputs. Sphinx warnings fail the build.
"""
import shutil
import subprocess
import sys
from pathlib import Path

from topfarm.tests.test_notebooks import excluded

DOCS = Path(__file__).resolve().parent
BUILD = DOCS / "build"
SOURCE = BUILD / "source"
EXECUTED = BUILD / "executed-notebooks"
IGNORED = ("__pycache__", ".ipynb_checkpoints")


def notebooks(folder):
    return {p.relative_to(folder) for p in folder.rglob("*.ipynb") if not set(p.parts) & set(IGNORED)}


def main():
    executed = notebooks(EXECUTED) if EXECUTED.is_dir() else set()
    missing = sorted(p for p in notebooks(DOCS / "notebooks") - executed if p.name not in excluded)
    if missing:
        print(f"Notebooks without an executed copy in {EXECUTED} (run pixi run notebooks): "
              f"{', '.join(map(str, missing))}", file=sys.stderr)
        return 1
    shutil.rmtree(SOURCE, ignore_errors=True)
    shutil.copytree(DOCS, SOURCE, ignore=lambda folder, names: [
        name for name in names if (Path(folder) == DOCS and name == "build") or name in IGNORED])
    for path in sorted(executed):
        shutil.copyfile(EXECUTED / path, SOURCE / "notebooks" / path)
    command = [sys.executable, "-m", "sphinx", "-j", "auto", "-W", "--keep-going",
               "-D", "nbsphinx_execute=never", str(SOURCE), str(BUILD / "html")]
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())
