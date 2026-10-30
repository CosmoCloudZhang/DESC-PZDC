"""Project paths, read from the variables that ``ENV.sh`` exports."""

import datetime
import os
import re
from pathlib import Path

KINDS = ("data", "records", "figures", "staging")
STAGE_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
RUN_PATTERN = re.compile(r"([0-9]{4})([0-9]{2})([0-9]{2})-[0-9]{2}")


def environment_path(name: str) -> Path:
    """Return the path held in an environment variable set by ``ENV.sh``.

    Arguments
    ---------
    name
        Name of the variable, for example ``PZDC_OUTPUT``.

    Returns
    -------
    Path
        The path, exactly as exported.

    Raises
    ------
    RuntimeError
        If the variable is unset or empty, which means ``ENV.sh`` was not sourced.
    """
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"{name} is not set: source ENV.sh first")
    return Path(value)


def code() -> Path:
    """Return the root of the current checkout or card worktree."""
    return environment_path("PZDC_CODE")


def output() -> Path:
    """Return the root of new products on CFS."""
    return environment_path("PZDC_OUTPUT")


def public() -> Path:
    """Return the read-only, SHA-verified public snapshot."""
    return environment_path("PZDC_PUBLIC")


def evaluation() -> Path:
    """Return the pinned evaluator worktree, which is never edited."""
    return environment_path("PZDC_EVALUATION")


def submission() -> Path:
    """Return the worktree that holds the entries' three-file sets."""
    return environment_path("PZDC_SUBMISSION")


def run_folder(kind: str, stage: str, run: str) -> Path:
    """Return the output folder of one run, without creating it.

    Arguments
    ---------
    kind
        One of ``data``, ``records``, ``figures`` or ``staging``.
    stage
        Pipeline stage (for ``staging``, the entry name), in lower-case snake_case.
    run
        Run identifier ``YYYYMMDD-NN``, starting with a valid date.

    Returns
    -------
    Path
        ``$PZDC_OUTPUT/<kind>/<stage>/<run>``.

    Raises
    ------
    ValueError
        If the kind is unknown, or the stage or run identifier is malformed.
    """
    # Validate with ASCII patterns, then check that the date exists
    if kind not in KINDS:
        raise ValueError(f"unknown output kind {kind!r}")
    if STAGE_PATTERN.fullmatch(stage) is None:
        raise ValueError(f"stage {stage!r} is not lower-case snake_case")
    match = RUN_PATTERN.fullmatch(run)
    if match is None:
        raise ValueError(f"run {run!r} is not of the form YYYYMMDD-NN")
    try:
        datetime.date(*(int(part) for part in match.groups()))
    except ValueError as error:
        raise ValueError(f"run {run!r} does not start with a valid date") from error
    
    return output() / kind / stage / run
