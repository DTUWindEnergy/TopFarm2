"""Command line:

    python -m topfarm.project validate config.json
    python -m topfarm.project run config.json [--save-dir DIR] [--timeout SECONDS]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path


def parse_arguments(argv):
    parser = argparse.ArgumentParser(prog="python -m topfarm.project", description="Validate or run a config file.")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Check the config and list every problem.")
    validate.add_argument("config")
    run = commands.add_parser("run", help="Optimize the config and save the run.")
    run.add_argument("config")
    run.add_argument("--save-dir", help="Folder for the run (default: a new temporary folder).")
    run.add_argument("--timeout", type=float, help="Stop after this many seconds.")
    return parser.parse_args(argv)


def run_cli(argv=None):
    from .project import TopFarmProject
    from .schema import ConfigError
    from .validation import errors, validate_config

    arguments = parse_arguments(argv)
    try:
        config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Cannot read {arguments.config}: {exc}", file=sys.stderr)
        return 2
    if arguments.command == "validate":
        issues, _ = validate_config(config)
        for issue in issues:
            print(f"{issue.level}: {issue}")
        if not errors(issues):
            print("Config is valid.")
        return 1 if errors(issues) else 0
    try:
        project = TopFarmProject(config)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    save_dir = arguments.save_dir or tempfile.mkdtemp(prefix="topfarm_run_")
    result = project.optimize(save_dir=save_dir, timeout=arguments.timeout)
    print(f"Saved the run to {save_dir}")
    if result.cancelled:
        print("The run timed out; the folder holds the last finished evaluation.")
    print(f"value: {result.value!r}")
    return 1 if result.cancelled else 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
