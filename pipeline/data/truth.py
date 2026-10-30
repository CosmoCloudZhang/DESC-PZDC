"""Write and verify spectroscopic validation files in the harness layout."""

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import paths, records
from pipeline.data import folds, load_config
from pipeline.data.catalog import (
    read_catalog,
    read_test,
    read_training,
    verify_snapshot,
    write_catalog,
)
from pipeline.data.scenarios import scenarios


def validation_catalogs(
    train: Mapping[str, np.ndarray],
    test: Mapping[str, np.ndarray],
    fold: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Select spectroscopic validation rows without changing the test schema.

    Arguments
    ---------
    train, test
        Public training catalogue and unlabelled test schema, in file order.
    fold
        Row-aligned fold codes for the training catalogue.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict[str, np.ndarray]]
        Harness inputs and truth, with original training-row indices as IDs.

    Raises
    ------
    ValueError
        If folds are misaligned or a source column differs from its test dtype.
    """
    redshift = np.asarray(train["redshift"], dtype=np.float64)
    fold = np.asarray(fold)
    if fold.shape != redshift.shape or redshift.ndim != 1:
        raise ValueError("folds and spectroscopic labels must be aligned vectors")
    rows = np.flatnonzero((fold == 1) & np.isfinite(redshift)).astype(np.int64)
    inputs = {}
    for name, template in test.items():
        if name == "object_id":
            inputs[name] = rows.copy()
            continue
        source = np.asarray(train[name])
        if source.dtype != np.asarray(template).dtype:
            raise ValueError(f"training and test dtypes differ for {name}")
        if source.ndim != 1 or len(source) != len(redshift):
            raise ValueError(f"training column is not row-aligned: {name}")
        inputs[name] = source[rows]
    truth = dict(inputs)
    truth["redshift"] = redshift[rows]
    truth["training_row"] = rows.copy()
    return inputs, truth


def _run(run: str, folds_run: str) -> int:
    """Write one immutable validation run after all preflight gates pass.

    Arguments
    ---------
    run
        Evaluation run identifier in ``YYYYMMDD-NN`` form.
    folds_run
        Fold run whose validation folds select the rows; it must verify first.

    Returns
    -------
    int
        0 once every validation file and the record are written.

    Raises
    ------
    RuntimeError
        If the source checkout is dirty, a preflight gate fails or a count differs.
    FileExistsError
        If the run folder or its record already exists.
    """
    # Refuse dirty trees and existing runs, then verify the folds and snapshot
    if records.git_describe(paths.code()).endswith("-dirty"):
        raise RuntimeError("dirty source checkout: commit before writing a run")
    folder = paths.run_folder("data", "evaluation", run)
    record_path = paths.run_folder("records", "evaluation", run) / "record.json"
    if folder.exists() or record_path.exists():
        raise FileExistsError(f"validation run or record already exists: {run}")
    failures = folds.verify(folds_run)
    if failures:
        raise RuntimeError("invalid fold run: " + "; ".join(failures))
    config = load_config()
    verify_snapshot(checksums_sha256=config["snapshot"]["checksums_sha256"])
    # Write each scenario's validation input and truth files
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "validation_input").mkdir()
    (folder / "validation_truth").mkdir()
    all_scenarios = scenarios()
    fold_folder = paths.run_folder("data", "folds", folds_run)
    summary = {}
    outputs = []
    fold_inputs = []
    public_inputs = []
    for s in all_scenarios:
        train = read_training(s)
        test = read_test(s)
        fold_path = fold_folder / f"{s.key}.hdf5"
        result = folds.read_fold_file(fold_path)
        inputs, truth = validation_catalogs(train, test, result.fold)
        rows = inputs["object_id"]
        expected = config["folds"]["expected"][s.v1_name]["n_valid_spec"]
        if len(rows) != expected:
            raise RuntimeError(f"spectroscopic validation count differs: {s.key}")
        input_path = folder / "validation_input" / s.file_name("test")
        truth_path = folder / "validation_truth" / s.file_name("test")
        write_catalog(input_path, inputs)
        write_catalog(truth_path, truth)
        summary[s.key] = {
            "n_rows": int(len(rows)),
            "folds_run": folds_run,
            "rows_sha256": folds.array_sha256(rows, "<i8"),
        }
        public_inputs.extend([s.public_path("training"), s.public_path("test")])
        fold_inputs.append(fold_path)
        outputs.extend([input_path, truth_path])
        print(f"{s.key}: PASS", flush=True)
    # Write summary.json, then the record
    summary_path = folder / "summary.json"
    with summary_path.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    inputs = [
        *public_inputs,
        paths.public() / config["snapshot"]["checksums"],
        paths.code() / "config" / "data.toml",
        *fold_inputs,
        fold_folder / "summary.json",
    ]
    outputs.append(summary_path)
    records.write_record(
        "evaluation", run, command=list(sys.orig_argv),
        config={"data_toml": config}, seeds={}, inputs=inputs, outputs=outputs,
        extra={"folds_run": folds_run},
    )
    return 0


def _same_values(actual: np.ndarray, expected: np.ndarray) -> bool:
    """Compare array values while treating corresponding NaNs as equal.

    Arguments
    ---------
    actual
        Array to compare.
    expected
        Reference array, whose dtype decides whether NaNs compare equal.

    Returns
    -------
    bool
        True if the values are equal, with NaNs equal for float and complex dtypes.
    """
    if expected.dtype.kind in "fc":
        return bool(np.array_equal(actual, expected, equal_nan=True))
    return bool(np.array_equal(actual, expected))


def _catalog_failures(
    inputs: Mapping[str, np.ndarray],
    truth: Mapping[str, np.ndarray],
    expected_inputs: Mapping[str, np.ndarray],
    expected_truth: Mapping[str, np.ndarray],
    expected_count: int,
) -> list[str]:
    """Check validation schemas, dtypes, row identities and exact source values.

    Arguments
    ---------
    inputs, truth
        Validation input and truth catalogues read from the run.
    expected_inputs, expected_truth
        The same catalogues recomputed from the public files and the fold file.
    expected_count
        Configured number of spectroscopic validation rows, ``n_valid_spec``.

    Returns
    -------
    list[str]
        Descriptions of failed checks, or an empty list when all checks pass.
    """
    failures = []
    if list(inputs) != list(expected_inputs):
        failures.append("input keys or their order differ from the test schema")
    if set(truth) != set(expected_truth):
        failures.append("truth keys differ from the required schema")
    for label, actual, expected in (
        ("input", inputs, expected_inputs), ("truth", truth, expected_truth),
    ):
        for name in expected:
            if name not in actual:
                continue
            if actual[name].dtype != expected[name].dtype:
                failures.append(f"{label} dtype differs: {name}")
            if not _same_values(actual[name], expected[name]):
                failures.append(f"{label} values differ: {name}")
            if actual[name].ndim != 1 or len(actual[name]) != expected_count:
                failures.append(f"{label} row count differs: {name}")
    if len(expected_inputs["object_id"]) != expected_count:
        failures.append("source validation count differs from the configured count")
    if "object_id" in inputs:
        rows = inputs["object_id"]
        if rows.ndim != 1 or not np.all(np.diff(rows) > 0):
            failures.append("object_id is not a strictly increasing vector")
        if "training_row" in truth and not np.array_equal(
            rows, truth["training_row"],
        ):
            failures.append("object_id differs from training_row")
    if "redshift" in truth and not np.all(np.isfinite(truth["redshift"])):
        failures.append("truth redshift contains a non-finite value")
    for name in set(inputs) & set(truth):
        if not _same_values(inputs[name], truth[name]):
            failures.append(f"input and truth shared values differ: {name}")
    return failures


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, rejecting arrays and scalar top-level values.

    Arguments
    ---------
    path
        JSON file to read.

    Returns
    -------
    dict[str, Any]
        The parsed top-level object.

    Raises
    ------
    ValueError
        If the top-level JSON value is not an object.
    """
    with path.open() as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def verify(run: str) -> list[str]:
    """Verify validation files and their immutable clean-source record read-only.

    Arguments
    ---------
    run
        Evaluation run identifier in ``YYYYMMDD-NN`` form.

    Returns
    -------
    list[str]
        Descriptions of failed checks, or an empty list when all checks pass.
    """
    # Check the top-level folder layout
    failures = []
    try:
        folder = paths.run_folder("data", "evaluation", run)
        all_scenarios = scenarios()
        config = load_config()
        if {path.name for path in folder.iterdir()} != {
            "validation_input", "validation_truth", "summary.json",
        }:
            failures.append("validation folder has missing or extra entries")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return [f"cannot inspect validation run: {error}"]
    
    # Check both subfolders, then hash every expected output
    names = {s.file_name("test") for s in all_scenarios}
    outputs = []
    for subfolder in ("validation_input", "validation_truth"):
        try:
            if {path.name for path in (folder / subfolder).iterdir()} != names:
                failures.append(f"{subfolder} has missing or extra entries")
        except OSError as error:
            failures.append(f"cannot inspect {subfolder}: {error}")
    for s in all_scenarios:
        outputs.extend([
            folder / "validation_input" / s.file_name("test"),
            folder / "validation_truth" / s.file_name("test"),
        ])
    outputs.append(folder / "summary.json")
    actual_hashes = {}
    for path in outputs:
        try:
            actual_hashes[str(path.absolute())] = records.sha256_file(path)
        except OSError as error:
            failures.append(f"cannot hash {path.name}: {error}")
    # Check the summary's scenario keys
    try:
        summary = _read_json(folder / "summary.json")
        if set(summary) != {s.key for s in all_scenarios}:
            failures.append("summary scenario keys differ from the required set")
    except (OSError, ValueError, TypeError) as error:
        failures.append(f"cannot verify validation summary: {error}")
        summary = {}
    
    # Recompute each scenario's validation files from public data and its folds
    verified_folds = set()
    for s in all_scenarios:
        try:
            entry = summary[s.key]
            if not isinstance(entry, dict):
                raise ValueError("scenario summary is not an object")
            folds_run = entry["folds_run"]
            if not isinstance(folds_run, str):
                raise ValueError("folds_run is not a string")
            fold_folder = paths.run_folder("data", "folds", folds_run)
            if folds_run not in verified_folds:
                failures.extend(
                    f"source folds: {failure}" for failure in folds.verify(folds_run)
                )
                verified_folds.add(folds_run)
            train = read_training(s)
            test = read_test(s)
            result = folds.read_fold_file(fold_folder / f"{s.key}.hdf5")
            expected_inputs, expected_truth = validation_catalogs(
                train, test, result.fold,
            )
            inputs = read_catalog(
                folder / "validation_input" / s.file_name("test"),
            )
            truth = read_catalog(
                folder / "validation_truth" / s.file_name("test"),
            )
            expected_count = config["folds"]["expected"][s.v1_name]["n_valid_spec"]
            failures.extend(
                f"{s.key}: {failure}"
                for failure in _catalog_failures(
                    inputs, truth, expected_inputs, expected_truth, expected_count,
                )
            )
            rows = expected_inputs["object_id"]
            if entry["n_rows"] != expected_count:
                failures.append(f"{s.key}: summary row count differs")
            if entry["rows_sha256"] != folds.array_sha256(rows, "<i8"):
                failures.append(f"{s.key}: summary row hash differs")
        except (
            OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError,
        ) as error:
            failures.append(f"cannot verify {s.key}: {error}")
    
    # Require a clean record that matches the files and the summarised folds
    try:
        record_path = paths.run_folder("records", "evaluation", run) / "record.json"
        record = _read_json(record_path)
        if not isinstance(record["git"], str) or record["git"].endswith("-dirty"):
            failures.append("validation record is not from a clean source checkout")
        if record["stage"] != "evaluation" or record["run"] != run:
            failures.append("validation record stage or run differs")
        expected_paths = {str(path.absolute()) for path in outputs}
        if (
            not isinstance(record["outputs"], dict)
            or set(record["outputs"]) != expected_paths
        ):
            failures.append("validation record output paths differ")
        elif record["outputs"] != actual_hashes:
            failures.append("validation record output hashes do not match the files")
        if (
            not isinstance(record["extra"], dict)
            or verified_folds != {record["extra"]["folds_run"]}
        ):
            failures.append("validation record and summaries name different folds")
    except (OSError, ValueError, KeyError, TypeError) as error:
        failures.append(f"cannot verify validation record: {error}")
    return failures


def main(argv: list[str] | None = None) -> int:
    """Dispatch validation writing or read-only verification with explicit gates.

    Arguments
    ---------
    argv
        Command-line arguments, or ``None`` to use ``sys.argv``.

    Returns
    -------
    int
        Exit status of the run or verification, or 1 after a reported error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run")
    mode.add_argument("--verify")
    parser.add_argument("--folds-run")
    args = parser.parse_args(argv)
    if args.verify is not None and args.folds_run is not None:
        parser.error("--verify must be used alone")
    if args.run is not None and args.folds_run is None:
        parser.error("--run requires --folds-run")
    try:
        if args.verify is not None:
            failures = verify(args.verify)
            print("\n".join(failures) if failures else "PASS")
            return 1 if failures else 0
        return _run(args.run, args.folds_run)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"truth: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
