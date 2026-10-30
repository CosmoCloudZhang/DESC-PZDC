"""Deterministic somoclu maps and their immutable photometry-only records."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from pipeline import paths, records
from pipeline.data import catalog, load_config
from pipeline.data.features import som_features
from pipeline.data.scenarios import scenarios
from pipeline.submission import runtime

ROWS = COLUMNS = 32
SOMOCLU_MAP = {
    "kerneltype": 0, "maptype": "toroid", "gridtype": "rectangular",
    "compactsupport": False, "neighborhood": "gaussian", "std_coeff": 0.5,
    "initialization": None, "verbose": 0,
}
SOMOCLU_TRAIN = {
    "epochs": 100, "radius0": 0, "radiusN": 1, "radiuscooling": "linear",
    "scale0": 0.1, "scaleN": 0.01, "scalecooling": "linear",
}


def coordinates(rows: int, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Somoclu-layout grid coordinates.

    Arguments
    ---------
    rows, columns
        Map dimensions.

    Returns
    -------
    tuple
        Row and column indices for flattened cells.
    """
    index = np.arange(rows * columns)
    return index // columns, index % columns


def pca_initialise(feature: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """Initialise the map by the sign-fixed deterministic PCA rule.

    Arguments
    ---------
    feature
        Finite training feature matrix.
    rows, columns
        Map dimensions.

    Returns
    -------
    ndarray
        Initial cell vectors in row-major order.
    """
    mean = np.mean(feature, axis=0)
    _, singular, vector = np.linalg.svd(feature - mean, full_matrices=False)
    largest = np.argmax(np.abs(vector), axis=1)
    vector = vector * np.sign(vector[np.arange(len(vector)), largest])[:, None]
    variance = singular ** 2 / (len(feature) - 1)
    component = vector[:2] * variance[:2, None]
    row, column = coordinates(rows, columns)
    coord = (np.stack([
        row / (rows - 1.0), column / (columns - 1.0)
    ], axis=1) - 0.5) * 2.0
    return mean[None, :] + coord @ component


def save(path: Path, som: dict, **arrays: np.ndarray) -> Path:
    """Save a map and optional arrays without object pickles.

    Arguments
    ---------
    path, som
        Destination and map dictionary with its codebook.
    arrays
        Additional named arrays.

    Returns
    -------
    Path
        Destination path.
    """
    meta = {key: value for key, value in som.items() if key != "codebook"}
    np.savez(path, codebook=som["codebook"], meta=np.array(json.dumps(meta)), **arrays)
    return path


def load(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Load a map and its extra arrays with pickle loading disabled.

    Arguments
    ---------
    path
        Map archive.

    Returns
    -------
    tuple
        Map dictionary and extra arrays.
    """
    with np.load(path, allow_pickle=False) as file:
        som = json.loads(str(file["meta"]))
        som["codebook"] = file["codebook"]
        arrays = {
            key: file[key] for key in file.files if key not in ("codebook", "meta")
        }
    return som, arrays


def _array_sha256(array: np.ndarray) -> str:
    """Hash codebook values as C-ordered little-endian float64 bytes."""
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes("C")).hexdigest()


def train_som(feature: np.ndarray) -> tuple[dict, np.ndarray]:
    """Train the fixed rectangular toroidal map with somoclu.

    Arguments
    ---------
    feature
        Float64 test-photometry features.

    Returns
    -------
    tuple
        Map dictionary and somoclu's flattened best-matching cells.
    """
    import somoclu
    
    feature = np.asarray(feature, dtype=np.float64)
    initial = pca_initialise(feature, ROWS, COLUMNS).astype(np.float32).copy()
    initial_sha256 = _array_sha256(initial)
    model = somoclu.Somoclu(
        n_columns=COLUMNS, n_rows=ROWS, initialcodebook=initial, **SOMOCLU_MAP
    )
    started = time.perf_counter()
    model.train(data=np.ascontiguousarray(feature, dtype=np.float32), **SOMOCLU_TRAIN)
    elapsed = time.perf_counter() - started
    codebook = np.asarray(model.codebook, np.float64).reshape(ROWS * COLUMNS, 6)
    cell = model.bmus[:, 1].astype(np.int64) * COLUMNS + model.bmus[:, 0]
    return {
        "codebook": codebook, "rows": ROWS, "columns": COLUMNS,
        "gridtype": "rectangular", "maptype": "toroid",
        "cell_index": "row*columns+column", "somoclu_map": SOMOCLU_MAP,
        "somoclu_train": SOMOCLU_TRAIN,
        "somoclu_version": importlib.metadata.version("somoclu"),
        "n_train": int(len(feature)), "initial_sha256": initial_sha256,
        "codebook_sha256": _array_sha256(codebook), "train_seconds": elapsed,
        "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
    }, cell


def runtime_som(som: dict) -> dict:
    """Build exactly the portable SOM dictionary accepted by runtime.train.

    Arguments
    ---------
    som
        Map dictionary returned by load or training.

    Returns
    -------
    dict
        Runtime map and its canonical codebook checksum.
    """
    return {
        "codebook": np.asarray(som["codebook"], dtype=np.float64),
        "rows": som["rows"], "columns": som["columns"],
        "gridtype": som["gridtype"], "maptype": som["maptype"],
        "features": som["features"], "depth": som["depth"],
        "limits": som["limits"], "n_train": som["n_train"],
        "codebook_sha256": _array_sha256(som["codebook"]),
    }


def _write_json(path: Path, value: dict) -> None:
    """Create one JSON file with finite values and no overwrite."""
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def train_run(run: str) -> None:
    """Train all sixteen maps from a clean tree into a new run.

    Arguments
    ---------
    run
        Card-pinned run identifier.

    Raises
    ------
    RuntimeError
        If source is dirty, features disagree, or any SOM agreement check fails.
    FileExistsError
        If either output run folder exists.
    """
    git = records.git_describe(paths.code())
    root = paths.run_folder("data", "som", run)
    record_root = paths.run_folder("records", "som", run)
    if git.endswith("-dirty"):
        raise RuntimeError("som train refuses a dirty tree")
    if root.exists() or record_root.exists():
        raise FileExistsError("som run folder already exists")
    catalog.verify_snapshot(
        checksums_sha256=load_config()["snapshot"]["checksums_sha256"]
    )
    root.mkdir(parents=True, exist_ok=False)
    summary = {"git": git, "scenarios": {}, "repeat_identical": False}
    inputs = []
    outputs = []
    for index, scenario in enumerate(scenarios()):
        test = catalog.read_test(scenario)
        feature, names = som_features(test, scenario.depth, "rubin")
        other, other_names = runtime.features(test, scenario.depth)
        if (
            not np.array_equal(feature, other) or names != other_names
            or runtime.infer_depth(test) != scenario.depth or len(feature) != 20000
        ):
            raise RuntimeError(f"{scenario.key}: runtime feature contract differs")
        som, somoclu_cell = train_som(feature)
        cell, distance = runtime.som_assign(som["codebook"], feature)
        if not np.array_equal(cell, somoclu_cell):
            raise RuntimeError(f"{scenario.key}: somoclu assignment differs")
        occupancy = np.bincount(cell, minlength=ROWS * COLUMNS)
        som.update({
            "scenario": scenario.key, "v1_name": scenario.v1_name,
            "task": scenario.task, "simulation": scenario.simulation,
            "depth": scenario.depth, "survey": "rubin", "features": names,
            "limits": dict(runtime.LIMITS_M1[scenario.depth]),
            "test_file": str(scenario.public_path("test")),
            "test_sha256": records.sha256_file(scenario.public_path("test")),
            "quantisation_error": float(distance.mean()),
            "occupancy": {
                "empty": int(np.count_nonzero(occupancy == 0)),
                "min": int(occupancy.min()), "median": float(np.median(occupancy)),
                "max": int(occupancy.max()),
            },
            "somoclu_agreement": int(np.count_nonzero(cell == somoclu_cell)),
            "somoclu_mismatch": int(np.count_nonzero(cell != somoclu_cell)),
        })
        initial = pca_initialise(feature, ROWS, COLUMNS).astype(np.float32).copy()
        target = root / f"{scenario.key}.npz"
        save(target, som, initial_codebook=initial, target_cell=cell,
             target_distance=distance)
        summary["scenarios"][scenario.key] = {
            key: value for key, value in som.items() if key != "codebook"
        }
        inputs.append(scenario.public_path("test"))
        outputs.append(target)
        if index == 0:
            repeated, repeated_cell = train_som(feature)
            if (
                repeated["codebook_sha256"] != som["codebook_sha256"]
                or not np.array_equal(repeated_cell, somoclu_cell)
            ):
                raise RuntimeError("repeat SOM training differs")
            summary["repeat_identical"] = True
            summary["repeat_codebook_sha256"] = repeated["codebook_sha256"]
    target = root / "summary.json"
    _write_json(target, summary)
    outputs.append(target)
    records.write_record(
        "som", run, command=list(sys.orig_argv),
        config={"rows": ROWS, "columns": COLUMNS, "map": SOMOCLU_MAP,
                "train": SOMOCLU_TRAIN},
        seeds={}, inputs=inputs, outputs=outputs,
    )


def check(run: str) -> list[str]:
    """Verify all SOM files, metadata and immutable output hashes.

    Arguments
    ---------
    run
        Run identifier to verify without writing.

    Returns
    -------
    list[str]
        Failures, with no diagnostic values disclosed.
    """
    root = paths.run_folder("data", "som", run)
    failures = []
    try:
        summary = json.loads((root / "summary.json").read_text())
        record = json.loads((paths.run_folder("records", "som", run)
                             / "record.json").read_text())
        expected = {f"{s.key}.npz" for s in scenarios()} | {"summary.json"}
        if {p.name for p in root.iterdir()} != expected:
            failures.append("som file set")
        if (
            summary["git"].endswith("-dirty") or record["git"] != summary["git"]
            or not summary["repeat_identical"] or record["seeds"] != {}
            or len(record["inputs"]) != 16 or len(record["outputs"]) != 17
            or set(summary["scenarios"]) != {s.key for s in scenarios()}
        ):
            failures.append("som provenance or repeat")
        for filename, digest in record["inputs"].items():
            if records.sha256_file(Path(filename)) != digest:
                failures.append("som input checksum")
        for filename, digest in record["outputs"].items():
            if records.sha256_file(Path(filename)) != digest:
                failures.append("som output checksum")
        for index, scenario in enumerate(scenarios()):
            som, arrays = load(root / f"{scenario.key}.npz")
            portable = runtime_som(som)
            runtime._validate_som(portable, scenario.depth)
            expected_meta = {
                "scenario": scenario.key, "v1_name": scenario.v1_name,
                "task": scenario.task, "simulation": scenario.simulation,
                "depth": scenario.depth, "survey": "rubin",
                "rows": ROWS, "columns": COLUMNS, "gridtype": "rectangular",
                "maptype": "toroid", "cell_index": "row*columns+column",
                "features": list(runtime.FEATURE_NAMES),
                "limits": runtime.LIMITS_M1[scenario.depth],
                "somoclu_map": SOMOCLU_MAP, "somoclu_train": SOMOCLU_TRAIN,
                "n_train": 20000, "somoclu_agreement": 20000,
                "somoclu_mismatch": 0,
                "test_file": str(scenario.public_path("test")),
                "test_sha256": records.sha256_file(scenario.public_path("test")),
                "codebook_sha256": portable["codebook_sha256"],
            }
            if any(som.get(key) != value for key, value in expected_meta.items()):
                failures.append(f"{scenario.key}: metadata")
            if summary["scenarios"][scenario.key] != {
                key: value for key, value in som.items() if key != "codebook"
            }:
                failures.append(f"{scenario.key}: summary")
            if (
                arrays["initial_codebook"].shape != (1024, 6)
                or _array_sha256(arrays["initial_codebook"]) != som["initial_sha256"]
                or arrays["target_cell"].shape != (20000,)
                or arrays["target_distance"].shape != (20000,)
                or not np.isfinite(arrays["target_distance"]).all()
                or np.any(arrays["target_distance"] < 0)
                or np.any(arrays["target_cell"] < 0)
                or np.any(arrays["target_cell"] >= 1024)
                or not np.isfinite(som["quantisation_error"])
                or not np.isfinite(som["train_seconds"])
                or not som["somoclu_version"] or som["omp_threads"] != 4
            ):
                failures.append(f"{scenario.key}: arrays or diagnostics")
            occupancy = np.bincount(arrays["target_cell"], minlength=1024)
            expected_occupancy = {
                "empty": int(np.count_nonzero(occupancy == 0)),
                "min": int(occupancy.min()), "median": float(np.median(occupancy)),
                "max": int(occupancy.max()),
            }
            if som["occupancy"] != expected_occupancy:
                failures.append(f"{scenario.key}: occupancy")
            if (
                index == 0
                and summary["repeat_codebook_sha256"] != som["codebook_sha256"]
            ):
                failures.append("som repeat checksum")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        failures.append("som missing or invalid product")
    return failures


def main(argv: list[str] | None = None) -> int:
    """Dispatch SOM training or its read-only verification command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "check"))
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "train":
            train_run(args.run)
            print("som training complete")
            return 0
        failures = check(args.run)
        if failures:
            for failure in failures:
                print(f"som check failed: {failure}", file=sys.stderr)
            return 1
        print("som check OK: 16 maps")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"som {args.action} refused: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
