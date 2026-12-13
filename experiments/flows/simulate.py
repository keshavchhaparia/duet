"""Kept so the old command still works: the voice simulator, now ``duet.flows.harness`` in voice mode.

    PYTHONPATH=. uv run --env-file .env python experiments/flows/simulate.py <agent> [runs] [test ids, comma separated]
"""

import sys

from duet.flows.harness.cli import main

if __name__ == "__main__":
    args = sys.argv[1:]
    argv = ["run", args[0] if args else "bright_smile_dental", "--modes", "voice"]
    if len(args) > 1:
        argv += ["--runs", args[1]]
    if len(args) > 2:
        argv += ["--tests", args[2]]
    sys.exit(main(argv))
