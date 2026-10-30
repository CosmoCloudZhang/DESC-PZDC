"""Write the shared, immutable provenance record for a pipeline run."""

import datetime
import hashlib
import json
import socket
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pipeline import paths

STARTED = datetime.datetime.now(datetime.UTC)


def sha256_file(path: Path) -> str:
    """Return a file's SHA256 digest, reading at most 1 MiB at a time.

    Arguments
    ---------
    path
        File to hash.

    Returns
    -------
    str
        The lower-case hexadecimal SHA256 digest.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git_describe(code: Path) -> str:
    """Return the checkout's full Git description, including dirty state.

    Arguments
    ---------
    code
        Root of the checkout whose source produced the run.

    Returns
    -------
    str
        Output of ``git describe --always --dirty --abbrev=40``.

    Raises
    ------
    RuntimeError
        If Git cannot describe the checkout.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(code), "describe", "--always", "--dirty", "--abbrev=40"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"cannot describe Git checkout {code}") from error
    return result.stdout.strip()


def environment_hashes(code: Path) -> dict[str, str]:
    """Hash the regular RAILConda lock files in filename order.

    Arguments
    ---------
    code
        Root of the checkout containing ``environments/railconda``.

    Returns
    -------
    dict[str, str]
        Relative lock-file paths mapped to their SHA256 digests.
    """
    folder = code / "environments" / "railconda"
    return {
        f"environments/railconda/{path.name}": sha256_file(path)
        for path in sorted(folder.iterdir(), key=lambda item: item.name)
        if path.is_file()
    }


def write_record(
    stage: str,
    run: str,
    *,
    command: Sequence[str],
    config: Mapping[str, Any],
    seeds: Mapping[str, int],
    inputs: Iterable[Path],
    outputs: Iterable[Path],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write one run's immutable provenance using the project's shared schema.

    Arguments
    ---------
    stage
        Pipeline stage in lower-case snake_case.
    run
        Run identifier in ``YYYYMMDD-NN`` form.
    command
        Original command arguments, normally ``list(sys.orig_argv)``.
    config
        Configuration used for the run.
    seeds
        Fixed seed values, keyed by their purpose or scenario.
    inputs
        Input files, in the order to record them.
    outputs
        Output files, in the order to record them.
    extra
        Additional run details, or ``None`` for an empty object.

    Returns
    -------
    Path
        The newly written ``record.json`` path.

    Raises
    ------
    FileNotFoundError
        If an input or output is missing, before creating any output folder.
    FileExistsError
        If the run already has a record.
    RuntimeError
        If the source checkout cannot be described by Git.
    """
    # Hash all files before creating the record's output folder
    input_hashes = {str(Path(path).absolute()): sha256_file(path) for path in inputs}
    output_hashes = {str(Path(path).absolute()): sha256_file(path) for path in outputs}
    code = paths.code()
    git = git_describe(code)
    environment = environment_hashes(code)
    record = {
        "stage": stage,
        "run": run,
        "command": list(command),
        "config": dict(config),
        "seeds": dict(seeds),
        "git": git,
        "started": STARTED.isoformat(timespec="seconds"),
        "finished": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": sys.version,
        "inputs": input_hashes,
        "outputs": output_hashes,
        "environment": environment,
        "extra": {} if extra is None else dict(extra),
    }
    target = paths.run_folder("records", stage, run) / "record.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(record, stream, indent=2, default=str)
        stream.write("\n")
    return target
