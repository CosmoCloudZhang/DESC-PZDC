"""Reproduce fixed scenario folds and verify their immutable run products."""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pipeline import paths, records
from pipeline.data import features, load_config
from pipeline.data.catalog import (
    SURVEYS,
    photometry_columns,
    read_test,
    read_training,
    unit_vectors,
    verify_snapshot,
)
from pipeline.data.labels import labels, survey_flags
from pipeline.data.scenarios import GLOBAL_SEED, Scenario, derive_seed, scenarios

FOLDS = {"excluded": -1, "train": 0, "valid": 1, "holdout": 2}
FRACTIONS = {"holdout": 0.20, "valid": 0.16}
DUPLICATE_TOLERANCE_ARCSEC = 1.0e-3


@dataclass
class FoldResult:
    """Row-aligned fold codes, group and stratum labels, exclusions and seed."""
    
    fold: np.ndarray
    group: np.ndarray
    stratum: np.ndarray
    leak: np.ndarray
    seed: int


def chord(tolerance: float) -> float:
    """Convert an angular tolerance in arcseconds to a unit-sphere chord.

    Arguments
    ---------
    tolerance
        Angular separation in arcseconds.

    Returns
    -------
    float
        Straight-line distance between unit vectors at that separation.
    """
    return float(2 * np.sin(np.radians(tolerance / 3600.0) / 2))


def groups(
    train: Mapping[str, np.ndarray],
    tolerance: float = DUPLICATE_TOLERANCE_ARCSEC,
) -> np.ndarray:
    """Group rows connected by an object ID or a positional match.

    Arguments
    ---------
    train
        Training catalogue in its original row order.
    tolerance
        Angular matching radius in arcseconds.

    Returns
    -------
    np.ndarray
        Contiguous int64 component labels from the reference scipy algorithm.
    """
    n = len(train["ra"])
    _, inverse = np.unique(np.asarray(train["object_id"]), return_inverse=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    same = inverse[order][1:] == inverse[order][:-1]
    rows = [order[1:][same]]
    cols = [order[:-1][same]]
    pairs = cKDTree(unit_vectors(train["ra"], train["dec"])).query_pairs(
        chord(tolerance), output_type="ndarray",
    )
    if len(pairs):
        rows.append(pairs[:, 0])
        cols.append(pairs[:, 1])
    row = np.concatenate(rows)
    col = np.concatenate(cols)
    graph = coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def groups_exact(train: Mapping[str, np.ndarray]) -> np.ndarray:
    """Group rows by object ID and exact positions using NumPy alone.

    Arguments
    ---------
    train
        Training catalogue in its original row order.

    Returns
    -------
    np.ndarray
        Contiguous int64 labels, ordered by the first row in each group.

    Raises
    ------
    RuntimeError
        If minimum-label propagation has not converged after N iterations.
    """
    n = len(train["ra"])
    _, by_id = np.unique(np.asarray(train["object_id"]), return_inverse=True)
    by_id = by_id.ravel()
    position = np.stack(
        [np.asarray(train["ra"], np.float64), np.asarray(train["dec"], np.float64)],
        axis=1,
    )
    _, by_position = np.unique(position, axis=0, return_inverse=True)
    by_position = by_position.ravel()
    label = np.arange(n, dtype=np.int64)
    for _ in range(n):
        smallest = np.full(by_id.max() + 1, n, np.int64)
        np.minimum.at(smallest, by_id, label)
        new = smallest[by_id]
        smallest = np.full(by_position.max() + 1, n, np.int64)
        np.minimum.at(smallest, by_position, new)
        new = smallest[by_position]
        if np.array_equal(new, label):
            break
        label = new
    else:
        raise RuntimeError("exact grouping did not converge")
    return np.unique(label, return_inverse=True)[1].ravel().astype(np.int64)


def strata(train: Mapping[str, np.ndarray], simulation: str) -> np.ndarray:
    """Label source, first supplied survey flag and full-file i quintile strata.

    Arguments
    ---------
    train
        Training catalogue in its original row order.
    simulation
        Simulation name used for the many-band redshift range.

    Returns
    -------
    np.ndarray
        Contiguous labels of the distinct source, flag and quintile combinations.
    """
    _, source, _ = labels(train, simulation, "specmany")
    _, flags = survey_flags(train)
    primary = np.where(flags.any(axis=1), np.argmax(flags, axis=1), -1)
    magnitude = np.asarray(train["mag_i_lsst"], dtype=np.float64)
    quintile = np.searchsorted(
        np.quantile(magnitude, [0.2, 0.4, 0.6, 0.8]), magnitude,
    )
    return np.unique(
        np.stack([source, primary, quintile], axis=1), axis=0, return_inverse=True,
    )[1].ravel()


def duplicate_mask(
    train: Mapping[str, np.ndarray],
    test: Mapping[str, np.ndarray],
    tolerance: float = DUPLICATE_TOLERANCE_ARCSEC,
) -> np.ndarray:
    """Find test duplicates by the reference positional and float32 photo join.

    Arguments
    ---------
    train, test
        Training and unlabelled test catalogues.
    tolerance
        Angular matching radius in arcseconds.

    Returns
    -------
    np.ndarray
        Boolean mask of training rows to exclude, without transferring labels.
    """
    tree = cKDTree(unit_vectors(test["ra"], test["dec"]))
    distance, index = tree.query(
        unit_vectors(train["ra"], train["dec"]), k=1,
        distance_upper_bound=chord(tolerance),
    )
    mask = np.isfinite(distance)
    candidate = np.where(mask)[0]
    for column in photometry_columns():
        a = train[column][candidate].astype(np.float32)
        b = test[column][index[candidate]].astype(np.float32)
        mask[candidate[~((a == b) | (np.isnan(a) & np.isnan(b)))]] = False
    return mask


def exact_key(catalog: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return canonical float32 bit keys for positions and nine magnitudes.

    Arguments
    ---------
    catalog
        Catalogue with ``ra``, ``dec`` and the nine magnitude columns.

    Returns
    -------
    np.ndarray
        An ``(N, 11)`` ``<u4`` array with a single NaN and a single zero pattern.
    """
    key = np.stack(
        [
            np.asarray(catalog[name]).astype(np.float32)
            for name in ("ra", "dec", *photometry_columns())
        ],
        axis=1,
    )
    key[np.isnan(key)] = np.float32("nan")
    key[key == 0] = np.float32(0.0)
    return np.ascontiguousarray(key).view("<u4")


def duplicate_mask_exact(
    train: Mapping[str, np.ndarray], test: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Find exact canonical-key duplicates using the shipped NumPy algorithm.

    Arguments
    ---------
    train, test
        Training and unlabelled test catalogues.

    Returns
    -------
    np.ndarray
        Boolean mask of training rows whose exact key occurs in the test catalogue.
    """
    a = exact_key(train)
    b = exact_key(test)
    _, inverse = np.unique(
        np.concatenate([a, b]), axis=0, return_inverse=True,
    )
    inverse = inverse.ravel()
    in_test = np.zeros(inverse.max() + 1, dtype=bool)
    in_test[inverse[len(a):]] = True
    return in_test[inverse[:len(a)]]


def assign(
    train: Mapping[str, np.ndarray], test: Mapping[str, np.ndarray], s: Scenario,
) -> FoldResult:
    """Assign deterministic group-stratified folds, then exclude test duplicates.

    Arguments
    ---------
    train, test
        Original public training and unlabelled test catalogues.
    s
        Task, simulation and depth identifying the deterministic split seed.

    Returns
    -------
    FoldResult
        Row-aligned results, preserving all rows and the reference algorithm.
    """
    # Derive the split seed and find test duplicates
    seed = derive_seed("split", s.task, s.simulation, s.depth)
    generator = np.random.default_rng(seed)
    leak = duplicate_mask(train, test)
    # Group connected rows and give each group its first row's stratum
    group = groups(train)
    stratum = strata(train, s.simulation)
    first = np.unique(group, return_index=True)[1]
    group_stratum = stratum[first]
    size = np.bincount(group)
    group_fold = np.full(len(first), FOLDS["train"], dtype=np.int8)
    # Cut each stratum's shuffled groups at cumulative row fractions
    for label in np.unique(group_stratum):
        members = np.where(group_stratum == label)[0]
        members = members[generator.permutation(len(members))]
        cumulative = np.cumsum(size[members]) / np.sum(size[members])
        group_fold[members[cumulative <= FRACTIONS["holdout"]]] = FOLDS["holdout"]
        valid = (cumulative > FRACTIONS["holdout"]) & (
            cumulative <= FRACTIONS["holdout"] + FRACTIONS["valid"]
        )
        group_fold[members[valid]] = FOLDS["valid"]
    # Give rows their group's fold, then exclude test duplicates
    fold = group_fold[group]
    fold[leak] = FOLDS["excluded"]
    return FoldResult(
        fold, group.astype(np.int64), stratum.astype(np.int64), leak, seed,
    )


def array_sha256(a: np.ndarray, dtype: str) -> str:
    """Hash contiguous array bytes after conversion to the specified dtype.

    Arguments
    ---------
    a
        Array to hash.
    dtype
        NumPy dtype string fixing the byte order and width, for example ``<i8``.

    Returns
    -------
    str
        The lower-case hexadecimal SHA256 digest.
    """
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(a, dtype=dtype)).tobytes(),
    ).hexdigest()


def write_fold_file(path: Path, r: FoldResult) -> None:
    """Write the fixed dataset and attribute order with default HDF5 options.

    Arguments
    ---------
    path
        New fold-file path; its parent folder must already exist.
    r
        Row-aligned fold results.

    Raises
    ------
    FileExistsError
        If the destination already exists.
    """
    if path.exists():
        raise FileExistsError(path)
    with h5py.File(path, "w") as file:
        file.create_dataset("fold", data=r.fold)
        file.create_dataset("group", data=r.group)
        file.create_dataset("stratum", data=r.stratum)
        file.create_dataset("leak", data=r.leak)
        file.attrs["seed"] = int(r.seed)
        file.attrs["folds"] = json.dumps(FOLDS)
        file.attrs["fractions"] = json.dumps(FRACTIONS)


def read_fold_file(path: Path) -> FoldResult:
    """Read a fold file's row-aligned arrays and recorded split seed.

    Arguments
    ---------
    path
        Fold file written by ``write_fold_file``.

    Returns
    -------
    FoldResult
        The stored fold, group, stratum and leak arrays with the split seed.
    """
    with h5py.File(path, "r") as file:
        return FoldResult(
            file["fold"][...], file["group"][...], file["stratum"][...],
            file["leak"][...], int(file.attrs["seed"]),
        )


def summary_entry(
    r: FoldResult, train: Mapping[str, np.ndarray], simulation: str,
) -> dict[str, int]:
    """Return only the reference counts, in the fixed 17-key summary order.

    Arguments
    ---------
    r
        Row-aligned fold results.
    train
        Training catalogue the folds were assigned to.
    simulation
        Simulation name used for the many-band redshift range.

    Returns
    -------
    dict[str, int]
        Seed, row, leak and group counts, then per-fold label-source counts.
    """
    _, source, _ = labels(train, simulation, "specmany")
    summary = {
        "seed": int(r.seed),
        "n_rows": int(len(r.fold)),
        "n_leak": int(np.sum(r.leak)),
        "n_groups": int(len(np.unique(r.group))),
        "n_multi_row_groups": int(np.sum(np.bincount(r.group) > 1)),
    }
    for name, code in FOLDS.items():
        rows = r.fold == code
        summary[f"n_{name}"] = int(np.sum(rows))
        summary[f"n_{name}_spec"] = int(np.sum(rows & (source == 0)))
        summary[f"n_{name}_manyband"] = int(np.sum(rows & (source == 1)))
    return summary


def _feature_values(
    train: Mapping[str, np.ndarray], test: Mapping[str, np.ndarray],
    s: Scenario, survey: str, expected: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute the card's feature hashes and per-band limiting counts.

    Arguments
    ---------
    train, test
        Public training and unlabelled test catalogues.
    s
        Scenario whose depth selects the shared limits.
    survey
        Either ``rubin`` or ``rubin_roman``.
    expected
        Expected feature values; a ``test_f16`` entry also requests the test hash.

    Returns
    -------
    dict[str, Any]
        Feature and error hashes, per-band limited counts and any test hash.
    """
    f, e, _, _ = features.feature_table(train, s.depth, survey)
    magnitude, error = features.photometry(train, SURVEYS[survey])
    _, _, limited = features.fill(magnitude, error, s.depth, SURVEYS[survey])
    values = {
        "f16": features.feature_hash(f),
        "e16": features.feature_hash(e),
        "n_limited": limited.sum(axis=0).tolist(),
    }
    if "test_f16" in expected:
        test_f, _ = features.som_features(test, s.depth, survey)
        values["test_f16"] = features.feature_hash(test_f)
    return values


def _check_scenario(
    s: Scenario, train: Mapping[str, np.ndarray], test: Mapping[str, np.ndarray],
    r: FoldResult, path: Path, config: Mapping[str, Any],
) -> tuple[dict[str, int], dict[str, Any]]:
    """Compare one result with every card count, hash and exact-algorithm check.

    Arguments
    ---------
    s
        Scenario that was assigned.
    train, test
        Public training and unlabelled test catalogues of the scenario.
    r
        Row-aligned fold results from ``assign``.
    path
        Fold file just written for the scenario.
    config
        Parsed ``config/data.toml`` holding the expected values.

    Returns
    -------
    tuple[dict[str, int], dict[str, Any]]
        The scenario's summary entry and its ``checks.json`` entry.
    """
    summary = summary_entry(r, train, s.simulation)
    expected = config["folds"]["expected"][s.v1_name]
    exact_leak = duplicate_mask_exact(train, test)
    exact_group = groups_exact(train)
    values = {
        **summary,
        "n_strata": int(len(np.unique(r.stratum))),
        "fold_sha256": array_sha256(r.fold, "<i1"),
        "leak_sha256": array_sha256(r.leak, "|u1"),
        "group_sha256": array_sha256(r.group, "<i8"),
        "stratum_sha256": array_sha256(r.stratum, "<i8"),
        "file_sha256": records.sha256_file(path),
        "n_duplicate_exact": int(np.sum(exact_leak)),
        "n_duplicate_exact_differing": int(np.sum(exact_leak != r.leak)),
        "n_groups_exact_differing": int(np.sum(exact_group != r.group)),
    }
    checks = {
        "seed": r.seed == expected["seed"],
        "counts": all(summary[name] == expected[name] for name in summary),
        "n_strata": values["n_strata"] == expected["n_strata"],
    }
    for name in (
        "fold_sha256", "leak_sha256", "group_sha256", "stratum_sha256", "file_sha256",
    ):
        checks[name] = values[name] == expected[name]
    checks["duplicate_exact_equal"] = bool(np.array_equal(exact_leak, r.leak))
    checks["groups_exact_equal"] = bool(np.array_equal(exact_group, r.group))
    expected_features = config["features"]["expected"].get(s.v1_name, {})
    for survey, feature_expected in expected_features.items():
        feature_values = _feature_values(train, test, s, survey, feature_expected)
        values[f"features_{survey}"] = feature_values
        checks[f"features_{survey}"] = feature_values == feature_expected
    return summary, {"key": s.key, "seed": r.seed, "values": values, "checks": checks}


def _run(run: str) -> int:
    """Write and record one clean-tree reproduction run without overwriting.

    Arguments
    ---------
    run
        Fold run identifier in ``YYYYMMDD-NN`` form.

    Returns
    -------
    int
        0 if every check passes, 2 if only the exact checks fail, otherwise 1.

    Raises
    ------
    RuntimeError
        If the source checkout is dirty or a preflight gate fails.
    FileExistsError
        If the run folder or its record already exists.
    """
    # Refuse dirty trees and existing runs, then verify the public snapshot
    if records.git_describe(paths.code()).endswith("-dirty"):
        raise RuntimeError("dirty source checkout: commit before writing a run")
    folder = paths.run_folder("data", "folds", run)
    record = paths.run_folder("records", "folds", run) / "record.json"
    if folder.exists() or record.exists():
        raise FileExistsError(f"fold run or record already exists: {run}")
    config = load_config()
    verify_snapshot(checksums_sha256=config["snapshot"]["checksums_sha256"])
    folder.mkdir(parents=True, exist_ok=False)
    # Reproduce, write and check each scenario
    summary = {}
    scenario_checks = {}
    inputs = []
    outputs = []
    for s in scenarios():
        train = read_training(s)
        test = read_test(s)
        r = assign(train, test, s)
        path = folder / f"{s.key}.hdf5"
        write_fold_file(path, r)
        summary[s.v1_name], scenario_checks[s.v1_name] = _check_scenario(
            s, train, test, r, path, config,
        )
        result = scenario_checks[s.v1_name]
        failed = [name for name, passed in result["checks"].items() if not passed]
        detail = ", ".join(failed) if failed else "PASS"
        if not result["checks"]["duplicate_exact_equal"]:
            different = result["values"]["n_duplicate_exact_differing"]
            detail += f"; duplicate differing rows={different}"
        if not result["checks"]["groups_exact_equal"]:
            different = result["values"]["n_groups_exact_differing"]
            detail += f"; group differing rows={different}"
        print(f"{s.key}: {detail}", flush=True)
        inputs.extend([s.public_path("training"), s.public_path("test")])
        outputs.append(path)
    # Write summary.json and checks.json, then the record
    summary_path = folder / "summary.json"
    with summary_path.open("x") as stream:
        json.dump(summary, stream, indent=2)
    summary_hash = records.sha256_file(summary_path)
    exact_names = {"duplicate_exact_equal", "groups_exact_equal"}
    exact = all(
        result["checks"][name]
        for result in scenario_checks.values() for name in exact_names
    )
    reproduced = summary_hash == config["folds"]["summary_sha256"] and all(
        passed
        for result in scenario_checks.values()
        for name, passed in result["checks"].items() if name not in exact_names
    )
    passed = reproduced and exact
    checks_path = folder / "checks.json"
    checks = {
        "run": run, "passed": passed, "exact_equivalence": exact,
        "summary_sha256": summary_hash, "scenarios": scenario_checks,
    }
    with checks_path.open("x") as stream:
        json.dump(checks, stream, indent=2)
        stream.write("\n")
    if summary_hash != config["folds"]["summary_sha256"]:
        print("summary_sha256: FAIL", flush=True)
    inputs.extend([
        paths.public() / config["snapshot"]["checksums"],
        paths.code() / "config" / "data.toml",
    ])
    outputs.extend([summary_path, checks_path])
    records.write_record(
        "folds", run, command=list(sys.orig_argv),
        config={
            "data_toml": config, "folds": FOLDS, "fractions": FRACTIONS,
            "duplicate_tolerance_arcsec": DUPLICATE_TOLERANCE_ARCSEC,
            "global_seed": GLOBAL_SEED,
        },
        seeds={name: result["seed"] for name, result in scenario_checks.items()},
        inputs=inputs, outputs=outputs,
        extra={"passed": passed, "exact_equivalence": exact},
    )
    return 0 if passed else (1 if not reproduced else 2)


def verify(run: str) -> list[str]:
    """Verify the exact fold products and their clean-source record read-only.

    Arguments
    ---------
    run
        Fold run identifier in ``YYYYMMDD-NN`` form.

    Returns
    -------
    list[str]
        Descriptions of failures, or an empty list when all checks pass.
    """
    # Check that the folder holds exactly the expected files
    failures = []
    try:
        config = load_config()
        folder = paths.run_folder("data", "folds", run)
        all_scenarios = scenarios()
        expected = {
            f"{s.key}.hdf5": config["folds"]["expected"][s.v1_name]["file_sha256"]
            for s in all_scenarios
        }
        expected["summary.json"] = config["folds"]["summary_sha256"]
        expected_names = {*expected, "checks.json"}
        if {path.name for path in folder.iterdir()} != expected_names:
            failures.append("fold folder does not contain exactly the expected files")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return [f"cannot inspect fold run: {error}"]
    
    # Hash every file and check each configured digest
    actual_hashes = {}
    for name in expected_names:
        path = folder / name
        try:
            digest = records.sha256_file(path)
            actual_hashes[str(path.absolute())] = digest
            if name in expected and digest != expected[name]:
                failures.append(f"hash mismatch: {name}")
        except OSError as error:
            failures.append(f"cannot hash {name}: {error}")
    # Require checks.json to report complete exact reproduction
    try:
        with (folder / "checks.json").open() as stream:
            checks = json.load(stream)
        if checks["passed"] is not True or checks["exact_equivalence"] is not True:
            failures.append("checks.json does not report complete exact reproduction")
    except (OSError, ValueError, KeyError, TypeError) as error:
        failures.append(f"cannot verify checks.json: {error}")
    # Require a clean-source record whose output hashes equal the files
    try:
        record_path = paths.run_folder("records", "folds", run) / "record.json"
        with record_path.open() as stream:
            record = json.load(stream)
        if not isinstance(record["git"], str) or record["git"].endswith("-dirty"):
            failures.append("fold record is not from a clean source checkout")
        expected_paths = {str((folder / name).absolute()) for name in expected_names}
        if (
            not isinstance(record["outputs"], dict)
            or set(record["outputs"]) != expected_paths
        ):
            failures.append("fold record output paths differ from the expected files")
        elif record["outputs"] != actual_hashes:
            failures.append("fold record output hashes do not match the files")
    except (OSError, ValueError, KeyError, TypeError) as error:
        failures.append(f"cannot verify fold record: {error}")
    return failures


def main(argv: list[str] | None = None) -> int:
    """Dispatch one fold reproduction run or one read-only verification.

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
    args = parser.parse_args(argv)
    try:
        if args.verify is not None:
            failures = verify(args.verify)
            print("\n".join(failures) if failures else "PASS")
            return 1 if failures else 0
        return _run(args.run)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"folds: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
