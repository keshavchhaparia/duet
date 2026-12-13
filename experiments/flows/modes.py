"""Kept so the old command still works: the POC's three-mode runner, now ``duet.flows.harness``.

    PYTHONPATH=. uv run --env-file .env python experiments/flows/modes.py <agent> [runs] [modes] [test ids]
"""

import sys

from duet.flows.harness.cli import main

if __name__ == "__main__":
    args = sys.argv[1:]
    argv = ["run", args[0] if args else "bright_smile_dental_mm"]
    for flag, value in zip(("--runs", "--modes", "--tests"), args[1:]):
        argv += [flag, value]
    sys.exit(main(argv))
