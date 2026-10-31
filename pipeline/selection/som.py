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


def settings(run: str) -> dict:
    """Read the immutable dimensions and grouping for one registered run.

    Arguments
    ---------
    run
        Run identifier listed in config/som.toml.

    Returns
    -------
    dict
        Integer rows, columns and n_groups values.

    Raises
    ------
    ValueError
        If the run is unknown or its dimensions or grouping are invalid.
    """
    import tomllib
    
    with (paths.code() / "config" / "som.toml").open("rb") as stream:
        runs = tomllib.load(stream)["runs"]
    if run not in runs:
        raise ValueError("unknown SOM run")
    result = {name: runs[run][name] for name in ("rows", "columns", "n_groups")}
    if (
        any(isinstance(value, bool) or not isinstance(value, int)
            for value in result.values())
        or result["rows"] <= 0 or result["columns"] <= 0
        or not 0 <= result["n_groups"] <= result["rows"] * result["columns"]
    ):
        raise ValueError("invalid SOM run dimensions or grouping")
    return {name: int(value) for name, value in result.items()}


def torus_adjacency(rows: int, columns: int) -> object:
    """Build symmetric four-neighbour torus connectivity without self-links.

    Arguments
    ---------
    rows, columns
        Positive rectangular map dimensions.

    Returns
    -------
    csr_matrix
        Int8 adjacency indexed by row * columns + column.

    Raises
    ------
    ValueError
        If either dimension is not a positive integer.
    """
    from scipy.sparse import csr_matrix
    
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
           or value <= 0 for value in (rows, columns)):
        raise ValueError("invalid torus dimensions")
    cell = np.arange(rows * columns)
    row, column = cell // columns, cell % columns
    neighbour = np.stack([
        ((row - 1) % rows) * columns + column,
        ((row + 1) % rows) * columns + column,
        row * columns + (column - 1) % columns,
        row * columns + (column + 1) % columns,
    ], axis=1).ravel()
    origin = np.repeat(cell, 4)
    keep = origin != neighbour
    adjacency = csr_matrix(
        (np.ones(np.count_nonzero(keep), dtype=np.int8),
         (origin[keep], neighbour[keep])),
        shape=(rows * columns, rows * columns), dtype=np.int8,
    )
    adjacency.data[:] = 1
    return adjacency


def _group_sha256(group: np.ndarray) -> str:
    """Hash group labels as C-ordered little-endian int64 bytes."""
    return hashlib.sha256(np.asarray(group, dtype="<i8").tobytes("C")).hexdigest()


def _group_counts(
    group: np.ndarray, rows: int, columns: int, n_groups: int,
) -> np.ndarray:
    """Require exactly the specified non-empty connected int64 groups.

    Arguments
    ---------
    group
        One group index per cell in row-major map order.
    rows, columns, n_groups
        Map dimensions and required group count.

    Returns
    -------
    ndarray
        Number of cells in every verified group.

    Raises
    ------
    RuntimeError
        If labels, non-empty group count or torus connectivity differ.
    """
    from scipy.sparse.csgraph import connected_components
    
    group = np.asarray(group)
    if (
        group.dtype != np.dtype(np.int64) or group.shape != (rows * columns,)
        or np.any(group < 0) or np.any(group >= n_groups)
    ):
        raise RuntimeError("invalid SOM group array")
    counts = np.bincount(group, minlength=n_groups)
    if len(counts) != n_groups or np.any(counts == 0):
        raise RuntimeError("SOM groups are not all non-empty")
    adjacency = torus_adjacency(rows, columns)
    for label in range(n_groups):
        cells = np.flatnonzero(group == label)
        if connected_components(adjacency[cells][:, cells], directed=False)[0] != 1:
            raise RuntimeError("SOM group is not connected")
    return counts


def group_cells(
    codebook: np.ndarray, rows: int, columns: int, n_groups: int,
) -> np.ndarray:
    """Cluster codebook cells into canonical connected Ward groups.

    Arguments
    ---------
    codebook
        Finite cell vectors with six feature columns.
    rows, columns, n_groups
        Map dimensions and required number of contiguous groups.

    Returns
    -------
    ndarray
        Int64 labels ordered by each group's smallest cell index.

    Raises
    ------
    ValueError
        If codebook dimensions, values or the group count are invalid.
    RuntimeError
        If clustering does not produce the required connected groups.
    """
    from sklearn.cluster import AgglomerativeClustering
    
    try:
        codebook = np.asarray(codebook, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid SOM grouping codebook") from error
    if (
        any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or value <= 0 for value in (rows, columns))
        or isinstance(n_groups, bool) or not isinstance(n_groups, (int, np.integer))
        or not 1 <= n_groups <= rows * columns
        or codebook.shape != (rows * columns, 6) or not np.isfinite(codebook).all()
    ):
        raise ValueError("invalid SOM grouping dimensions or codebook")
    labels = AgglomerativeClustering(
        n_clusters=n_groups, linkage="ward",
        connectivity=torus_adjacency(rows, columns),
    ).fit(codebook).labels_
    first = np.full(n_groups, rows * columns)
    np.minimum.at(first, labels, np.arange(rows * columns))
    rank = np.empty(n_groups, np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(n_groups)
    group = rank[labels]
    _group_counts(group, rows, columns, n_groups)
    return group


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


def train_som(
    feature: np.ndarray, rows: int = ROWS, columns: int = COLUMNS,
) -> tuple[dict, np.ndarray]:
    """Train the fixed rectangular toroidal map with somoclu.

    Arguments
    ---------
    feature
        Float64 test-photometry features.
    rows, columns
        Rectangular map dimensions, defaulting to the unchanged c05 grid.

    Returns
    -------
    tuple
        Map dictionary and somoclu's flattened best-matching cells.
    """
    import somoclu
    
    feature = np.asarray(feature, dtype=np.float64)
    initial = pca_initialise(feature, rows, columns).astype(np.float32).copy()
    initial_sha256 = _array_sha256(initial)
    model = somoclu.Somoclu(
        n_columns=columns, n_rows=rows, initialcodebook=initial, **SOMOCLU_MAP
    )
    started = time.perf_counter()
    model.train(data=np.ascontiguousarray(feature, dtype=np.float32), **SOMOCLU_TRAIN)
    elapsed = time.perf_counter() - started
    codebook = np.asarray(model.codebook, np.float64).reshape(rows * columns, 6)
    cell = model.bmus[:, 1].astype(np.int64) * columns + model.bmus[:, 0]
    return {
        "codebook": codebook, "rows": rows, "columns": columns,
        "gridtype": "rectangular", "maptype": "toroid",
        "cell_index": "row*columns+column", "somoclu_map": SOMOCLU_MAP,
        "somoclu_train": SOMOCLU_TRAIN,
        "somoclu_version": importlib.metadata.version("somoclu"),
        "n_train": int(len(feature)), "initial_sha256": initial_sha256,
        "codebook_sha256": _array_sha256(codebook), "train_seconds": elapsed,
        "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
    }, cell


def runtime_som(som: dict, group: np.ndarray | None = None) -> dict:
    """Build exactly the portable SOM dictionary accepted by runtime.train.

    Arguments
    ---------
    som
        Map dictionary returned by load or training.
    group
        Optional cell-group array loaded alongside a grouped map.

    Returns
    -------
    dict
        Runtime map and its canonical codebook and optional group checksums.
    """
    result = {
        "codebook": np.asarray(som["codebook"], dtype=np.float64),
        "rows": som["rows"], "columns": som["columns"],
        "gridtype": som["gridtype"], "maptype": som["maptype"],
        "features": som["features"], "depth": som["depth"],
        "limits": som["limits"], "n_train": som["n_train"],
        "codebook_sha256": _array_sha256(som["codebook"]),
    }
    if group is not None:
        group = np.asarray(group, dtype=np.int64)
        result.update({
            "group": group, "n_groups": int(np.unique(group).size),
            "group_sha256": _group_sha256(group),
        })
    return result


def _somoclu_agreement(
    codebook: np.ndarray, feature: np.ndarray, cell: np.ndarray,
    distance: np.ndarray, somoclu_cell: np.ndarray, *, near_ties: bool,
) -> tuple[int, float]:
    """Require exact agreement or only the registered float64 near-ties.

    Arguments
    ---------
    codebook, feature
        Float64 map vectors and feature rows.
    cell, distance
        NumPy assignments and Euclidean distances from runtime.som_assign.
    somoclu_cell
        Somoclu's flattened best-matching cell per row.
    near_ties
        Whether the grouped run's fixed relative tolerance is permitted.

    Returns
    -------
    tuple
        Mismatched row count and largest relative distance excess.

    Raises
    ------
    RuntimeError
        If assignments are invalid or a mismatch exceeds the permitted rule.
    """
    somoclu_cell = np.asarray(somoclu_cell)
    if (
        somoclu_cell.shape != cell.shape
        or not np.issubdtype(somoclu_cell.dtype, np.integer)
        or np.any(somoclu_cell < 0) or np.any(somoclu_cell >= len(codebook))
    ):
        raise RuntimeError("invalid somoclu assignments")
    mismatch = cell != somoclu_cell
    n_mismatch = int(np.count_nonzero(mismatch))
    if not n_mismatch:
        return 0, 0.0
    if not near_ties:
        raise RuntimeError("somoclu assignment differs")
    selected = feature[mismatch]
    vectors = codebook[somoclu_cell[mismatch]]
    d2 = (selected[:, 0] - vectors[:, 0]) ** 2
    for index in range(1, codebook.shape[1]):
        d2 += (selected[:, index] - vectors[:, index]) ** 2
    somoclu_distance = np.sqrt(d2)
    assigned_distance = distance[mismatch]
    denominator = np.maximum(assigned_distance, 1e-12)
    excess = somoclu_distance - assigned_distance
    if (
        not np.isfinite(excess).all()
        or np.any(excess > 1e-4 * denominator)
    ):
        raise RuntimeError("somoclu mismatch exceeds the near-tie tolerance")
    return n_mismatch, float(np.max(excess / denominator))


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
    s = settings(run)
    rows, columns, n_groups = s["rows"], s["columns"], s["n_groups"]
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
        som, somoclu_cell = train_som(feature, rows, columns)
        cell, distance = runtime.som_assign(som["codebook"], feature)
        n_mismatch, near_tie_max = _somoclu_agreement(
            som["codebook"], feature, cell, distance, somoclu_cell,
            near_ties=n_groups > 0,
        )
        occupancy = np.bincount(cell, minlength=rows * columns)
        som.update({
            "scenario": scenario.key, "v1_name": scenario.v1_name,
            "task": scenario.task, "simulation": scenario.simulation,
            "depth": scenario.depth, "survey": "rubin", "features": names,
            "limits": dict(runtime.LIMITS_M1[scenario.depth]),
            "test_file": str(scenario.public_path("test")),
            "test_sha256": records.sha256_file(scenario.public_path("test")),
            "quantisation_error": float(distance.mean()), "n_groups": n_groups,
            "occupancy": {
                "empty": int(np.count_nonzero(occupancy == 0)),
                "min": int(occupancy.min()), "median": float(np.median(occupancy)),
                "max": int(occupancy.max()),
            },
            "somoclu_agreement": int(len(cell) - n_mismatch),
            "somoclu_mismatch": n_mismatch,
        })
        initial = pca_initialise(feature, rows, columns).astype(np.float32).copy()
        arrays = {
            "initial_codebook": initial, "target_cell": cell,
            "target_distance": distance,
        }
        if n_groups > 0:
            group = group_cells(som["codebook"], rows, columns, n_groups)
            cells_per_group = np.bincount(group, minlength=n_groups)
            group_occupancy = np.bincount(group[cell], minlength=n_groups)
            som.update({
                "group_method": (
                    "sklearn AgglomerativeClustering, ward, "
                    "torus 4-neighbour connectivity"
                ),
                "sklearn_version": importlib.metadata.version("scikit-learn"),
                "group_sha256": _group_sha256(group),
                "cells_per_group": {
                    "min": int(cells_per_group.min()),
                    "median": float(np.median(cells_per_group)),
                    "max": int(cells_per_group.max()),
                },
                "group_occupancy": {
                    "empty": int(np.count_nonzero(group_occupancy == 0)),
                    "min": int(group_occupancy.min()),
                    "median": float(np.median(group_occupancy)),
                    "max": int(group_occupancy.max()),
                },
                "somoclu_near_tie_max": near_tie_max,
            })
            arrays.update({"group": group, "somoclu_cell": somoclu_cell})
        target = root / f"{scenario.key}.npz"
        save(target, som, **arrays)
        summary["scenarios"][scenario.key] = {
            key: value for key, value in som.items() if key != "codebook"
        }
        inputs.append(scenario.public_path("test"))
        outputs.append(target)
        if index == 0:
            repeated, repeated_cell = train_som(feature, rows, columns)
            if (
                repeated["codebook_sha256"] != som["codebook_sha256"]
                or not np.array_equal(repeated_cell, somoclu_cell)
            ):
                raise RuntimeError("repeat SOM training differs")
            summary["repeat_identical"] = True
            summary["repeat_codebook_sha256"] = repeated["codebook_sha256"]
            if n_groups > 0:
                repeated_group = group_cells(
                    repeated["codebook"], rows, columns, n_groups
                )
                repeated_sha256 = _group_sha256(repeated_group)
                if repeated_sha256 != som["group_sha256"]:
                    raise RuntimeError("repeat SOM grouping differs")
                summary["repeat_group_sha256"] = repeated_sha256
    target = root / "summary.json"
    _write_json(target, summary)
    outputs.append(target)
    records.write_record(
        "som", run, command=list(sys.orig_argv),
        config={"rows": rows, "columns": columns, "n_groups": n_groups,
                "map": SOMOCLU_MAP, "train": SOMOCLU_TRAIN},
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
        s = settings(run)
        rows, columns, n_groups = s["rows"], s["columns"], s["n_groups"]
        n_cells = rows * columns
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
            group = arrays["group"] if n_groups > 0 else None
            portable = runtime_som(som, group=group)
            runtime._validate_som(portable, scenario.depth)
            expected_meta = {
                "scenario": scenario.key, "v1_name": scenario.v1_name,
                "task": scenario.task, "simulation": scenario.simulation,
                "depth": scenario.depth, "survey": "rubin",
                "rows": rows, "columns": columns, "gridtype": "rectangular",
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
            if n_groups > 0:
                cells_per_group = _group_counts(group, rows, columns, n_groups)
                test = catalog.read_test(scenario)
                feature, names = som_features(test, scenario.depth, "rubin")
                other, other_names = runtime.features(test, scenario.depth)
                if (
                    not np.array_equal(feature, other) or names != other_names
                    or runtime.infer_depth(test) != scenario.depth
                    or len(feature) != 20000
                ):
                    failures.append(f"{scenario.key}: runtime feature contract")
                cell, distance = runtime.som_assign(som["codebook"], feature)
                if (
                    not np.array_equal(cell, arrays["target_cell"])
                    or not np.array_equal(distance, arrays["target_distance"])
                ):
                    failures.append(f"{scenario.key}: target assignments")
                n_mismatch, near_tie_max = _somoclu_agreement(
                    som["codebook"], feature, cell, distance, arrays["somoclu_cell"],
                    near_ties=True,
                )
                group_occupancy = np.bincount(group[cell], minlength=n_groups)
                expected_meta.update({
                    "n_groups": n_groups,
                    "group_method": (
                        "sklearn AgglomerativeClustering, ward, "
                        "torus 4-neighbour connectivity"
                    ),
                    "sklearn_version": importlib.metadata.version("scikit-learn"),
                    "group_sha256": portable["group_sha256"],
                    "cells_per_group": {
                        "min": int(cells_per_group.min()),
                        "median": float(np.median(cells_per_group)),
                        "max": int(cells_per_group.max()),
                    },
                    "group_occupancy": {
                        "empty": int(np.count_nonzero(group_occupancy == 0)),
                        "min": int(group_occupancy.min()),
                        "median": float(np.median(group_occupancy)),
                        "max": int(group_occupancy.max()),
                    },
                    "somoclu_agreement": int(len(cell) - n_mismatch),
                    "somoclu_mismatch": n_mismatch,
                    "somoclu_near_tie_max": near_tie_max,
                })
                if portable["n_groups"] != n_groups:
                    failures.append(f"{scenario.key}: group count")
                if (
                    index == 0
                    and summary["repeat_group_sha256"] != som["group_sha256"]
                ):
                    failures.append("som repeat group checksum")
            if any(som.get(key) != value for key, value in expected_meta.items()):
                failures.append(f"{scenario.key}: metadata")
            if summary["scenarios"][scenario.key] != {
                key: value for key, value in som.items() if key != "codebook"
            }:
                failures.append(f"{scenario.key}: summary")
            if (
                arrays["initial_codebook"].shape != (n_cells, 6)
                or _array_sha256(arrays["initial_codebook"]) != som["initial_sha256"]
                or arrays["target_cell"].shape != (20000,)
                or arrays["target_distance"].shape != (20000,)
                or not np.isfinite(arrays["target_distance"]).all()
                or np.any(arrays["target_distance"] < 0)
                or np.any(arrays["target_cell"] < 0)
                or np.any(arrays["target_cell"] >= n_cells)
                or not np.isfinite(som["quantisation_error"])
                or not np.isfinite(som["train_seconds"])
                or not som["somoclu_version"]
                or som["omp_threads"] != (8 if n_groups > 0 else 4)
            ):
                failures.append(f"{scenario.key}: arrays or diagnostics")
            occupancy = np.bincount(arrays["target_cell"], minlength=n_cells)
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
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError):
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
