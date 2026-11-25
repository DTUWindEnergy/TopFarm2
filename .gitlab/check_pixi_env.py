"""Check that the files of a pixi environment match what pixi installed.

Usage: python -I .gitlab/check_pixi_env.py <environment prefix> [--quick] [--remove-foreign]

CI keeps pixi environments between jobs (see .gitlab-ci.yml). pixi reinstalls an environment whose lock
changed and completes an interrupted install, but it trusts the files of a completed install. This script
checks them, so that a damaged environment can be repaired by reinstalling only the damaged packages.

Every file that a conda package (conda-meta/*.json) or a PyPI package installed by pixi (a dist-info with
INSTALLER "uv-pixi", via its RECORD) lists must exist and have the recorded sha256, or with --quick the
recorded size, where one is recorded. A file that several packages install (e.g. py_wake and modopt both
ship site-packages/docs/conf.py) is fine if it matches any of them. Bytecode (.pyc) is skipped: Python
rewrites it when it is stale. A dist-info that no conda package owns and that pixi didn't install (e.g.
one left by `pip install`) is foreign; --remove-foreign uninstalls it, deleting the files its RECORD lists
that no other package owns.

Prints one line per damaged package, "conda <name>", "pypi <name>" or "foreign <name>", with the reason on
stderr, and exits with 1 if there are any, else 0. `pixi reinstall -e <environment> <name>...` repairs
them (it ignores names that aren't in the environment); a foreign package must be removed first. Only the
standard library is used, so the environment's own interpreter can run this; if it can't, the environment
needs a full reinstall anyway.
"""
import base64
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from email.parser import HeaderParser
from pathlib import Path


def expectations(prefix):
    """Map each installed file to the owners' expectations: (kind, package, sha256 hex or None, size or None)."""
    expected = defaultdict(list)
    conda_files = set()
    for record_path in (prefix / "conda-meta").glob("*.json"):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        # normcase: Windows paths are case-insensitive
        conda_files.update(os.path.normcase(prefix / f) for f in record.get("files", []))
        for entry in record.get("paths_data", {}).get("paths", []):
            # files whose build prefix was replaced by the environment's have their own hash and size
            replaced = entry.get("prefix_placeholder") is not None
            sha = entry.get("sha256_in_prefix") if replaced else entry.get("sha256")
            size = None if replaced else entry.get("size_in_bytes")
            if entry.get("path_type") == "softlink":
                sha = size = None  # existence is enough
            expected[prefix / entry["_path"]].append(("conda", record["name"], sha, size))

    sp = next(prefix.glob("Lib/site-packages" if os.name == "nt" else "lib/python3*/site-packages"))
    foreign = []
    for dist_info in sp.glob("*.dist-info"):
        installer = dist_info / "INSTALLER"
        installer = installer.read_text().strip() if installer.is_file() else None
        if installer != "uv-pixi":
            if os.path.normcase(dist_info / "METADATA") not in conda_files:
                foreign.append((dist_name(dist_info), dist_info, f"{dist_info.name} installed by {installer or 'unknown'}"))
            continue
        name = dist_name(dist_info)
        record = dist_info / "RECORD"
        if not record.is_file():
            foreign.append((name, dist_info, f"{dist_info.name} was installed by pixi but has no RECORD"))
            continue
        with open(record, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                rel, digest, size = (row + ["", ""])[:3]
                sha = None
                if digest.startswith("sha256="):
                    sha = base64.urlsafe_b64decode(digest[7:] + "==").hex()
                expected[Path(os.path.normpath(sp / rel))].append(("pypi", name, sha, int(size) if size else None))
    return expected, foreign


def dist_name(dist_info):
    try:
        with open(dist_info / "METADATA", encoding="utf-8") as f:
            return HeaderParser().parse(f)["Name"]
    except OSError:
        return dist_info.name.removesuffix(".dist-info").rsplit("-", 1)[0]


def remove_foreign(dist_info, expected):
    """Delete the files a foreign dist's RECORD lists that no recorded package owns, then its dist-info."""
    sp = dist_info.parent
    record = dist_info / "RECORD"
    parents = set()
    if record.is_file():
        with open(record, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                path = Path(os.path.normpath(sp / row[0])) if row else None
                if path and path not in expected and not path.is_relative_to(dist_info):
                    path.unlink(missing_ok=True)
                    parents.add(path.parent)
    for path in sorted(dist_info.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    dist_info.rmdir()
    # remove the directories this left empty, deepest first, e.g. a package's __pycache__ and the package
    for parent in sorted(parents, key=lambda p: len(p.parts), reverse=True):
        while parent != sp and parent.is_relative_to(sp) and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    prefix = Path(sys.argv[1]).resolve()
    quick = "--quick" in sys.argv[2:]
    expected, foreign = expectations(prefix)
    damaged = {}  # (kind, package) -> reason
    for path, owners in expected.items():
        if path.suffix == ".pyc":
            continue
        if not (path.is_symlink() or path.exists()):
            reason = f"missing {path.relative_to(prefix)}"
        elif path.is_symlink() or all(sha is None and size is None for _, _, sha, size in owners):
            continue
        elif quick:
            actual = path.stat().st_size
            if any(size is None or size == actual for _, _, _, size in owners):
                continue
            reason = f"size of {path.relative_to(prefix)}"
        else:
            actual = sha256(path)
            if any(sha == actual or (sha is None and size is None) for _, _, sha, size in owners):
                continue
            reason = f"hash of {path.relative_to(prefix)}"
        for kind, package, _, _ in owners:
            damaged.setdefault((kind, package), reason)
    for name, dist_info, reason in foreign:
        damaged[("foreign", name)] = reason
        if "--remove-foreign" in sys.argv[2:]:
            remove_foreign(dist_info, expected)
    for (kind, package), reason in sorted(damaged.items()):
        print(f"{kind} {package}")
        print(f"  {kind} {package}: {reason}", file=sys.stderr)
    return 1 if damaged else 0


if __name__ == "__main__":
    sys.exit(main())
