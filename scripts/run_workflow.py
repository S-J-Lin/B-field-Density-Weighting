#!/usr/bin/env python3
"""Discoverable dispatcher for the repository's existing workflows.

This file intentionally contains no scientific calculations. Every subcommand
executes an existing script with the current Python interpreter and repository
root as its working directory.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _passthrough(values: list[str]) -> list[str]:
    """Remove the optional ``--`` used to separate dispatcher arguments."""
    return values[1:] if values and values[0] == "--" else values


def _build_command(args: argparse.Namespace) -> list[str]:
    python = sys.executable
    extra = _passthrough(getattr(args, "extra", []))
    if args.workflow == "model":
        return [python, str(ROOT / "package_Bfield_DensityWeight.py"), *extra]
    if args.workflow == "local-mcmc":
        return [python, str(ROOT / "local_mcmc.py"), *extra]
    if args.workflow == "polaris-mpi":
        return [
            args.mpi_launcher,
            "-n",
            str(args.ranks),
            python,
            str(ROOT / "server_mpi_aligned" / "py_MCMC_fitting_MPI_aligned.py"),
            *extra,
        ]
    if args.workflow == "sampling":
        return [python, str(ROOT / "tools" / "compare_polaris_sampling.py"), *extra]
    if args.workflow == "convergence":
        return [python, str(ROOT / "tools" / "run_scientific_convergence.py"), *extra]
    if args.workflow == "benchmark":
        return [python, str(ROOT / "tools" / "benchmark_polarization_performance.py"), *extra]
    if args.workflow == "tests":
        return [python, "-m", "unittest", "discover", "-s", "tests", "-v", *extra]
    raise ValueError(f"unsupported workflow {args.workflow!r}")


def _add_passthrough_parser(subparsers, name: str, help_text: str) -> None:
    parser = subparsers.add_parser(name, help=help_text)
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="arguments passed through after --")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run existing magnetic-field repository workflows unchanged."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the command without executing it",
    )
    subparsers = parser.add_subparsers(dest="workflow", required=True)
    _add_passthrough_parser(subparsers, "model", "generate the default local polarization map")
    _add_passthrough_parser(subparsers, "local-mcmc", "run the fast local HOPS-370 MCMC")
    _add_passthrough_parser(subparsers, "sampling", "compare exported POLARIS sampling")
    _add_passthrough_parser(subparsers, "convergence", "run the scientific convergence study")
    _add_passthrough_parser(subparsers, "benchmark", "benchmark the prepared local context")
    _add_passthrough_parser(subparsers, "tests", "run the scientific test suite")

    mpi = subparsers.add_parser("polaris-mpi", help="run the external-POLARIS MPI MCMC")
    mpi.add_argument("--ranks", type=int, default=4, help="number of MPI ranks (default: 4)")
    mpi.add_argument("--mpi-launcher", default="mpiexec", help="MPI launcher (default: mpiexec)")
    mpi.add_argument("extra", nargs=argparse.REMAINDER, help="arguments passed through after --")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workflow == "polaris-mpi" and args.ranks < 2:
        raise SystemExit("polaris-mpi requires at least 2 MPI ranks")
    command = _build_command(args)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    subprocess.run(command, cwd=ROOT, env=os.environ.copy(), check=True)


if __name__ == "__main__":
    main()
