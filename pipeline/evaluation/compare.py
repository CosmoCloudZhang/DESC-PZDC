"""Validation-only R0/R1 fits, paired bootstrap and immutable comparison records."""

import argparse
import copy
import hashlib
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

import numpy as np

from pipeline import paths, records
from pipeline.data import catalog, folds, truth
from pipeline.data.scenarios import Scenario, derive_seed, parse, scenarios
from pipeline.selection import reweight
from pipeline.selection import som as som_module
from pipeline.submission import checks, runtime

RECIPES = ("R0", "R1")
N_SEEDS = 3
OUTLIER_THRESHOLD = 0.2
CLIP_SIGMA = 3.0
BIWEIGHT_C = 9.0
N_BOOTSTRAP = 1000
INTERVAL = (2.5, 97.5)
WEIGHTINGS = ("weighted", "unweighted")
METRICS = ("outlier", "biweight", "pit_ks")
RULES: dict[str, dict] = {
    "20261031-01": {
        "recipes": ["R0", "R1"], "n_seeds": 3, "outlier_threshold": 0.2,
        "clip_sigma": 3.0, "biweight_c": 9.0, "n_bootstrap": 1000,
        "interval": [2.5, 97.5], "r1_cap": 5, "r1_manyband_weight": 0.5,
        "weightings": ["weighted", "unweighted"],
        "metrics": ["outlier", "biweight", "pit_ks"],
        "task_set_aggregation": "mean over its scenarios",
        "promotion": "at least two improve and none worsens; weighted only",
    },
    "20261031-02": {
        "recipes": ["R0", "R1"], "n_seeds": 3, "clip_sigma": 3.0,
        "biweight_location_c": 6.0, "biweight_scale_c": 9.0,
        "abs_outlier_threshold": 0.2, "n_bootstrap": 1000,
        "interval": [2.5, 97.5], "r1_cap": 5, "r1_manyband_weight": 0.5,
        "som_rows": 100, "som_columns": 100, "som_groups": 1000,
        "som_units": "groups", "weightings": ["weighted", "unweighted"],
        "metrics": ["abs_bias", "scatter", "abs_outlier", "pit_ks"],
        "secondary_metrics": ["outlier_3sigma", "pit_cvm"],
        "task_set_aggregation": "mean over its scenarios",
        "promotion": (
            "at least two of four primary metrics improve and none worsens; "
            "weighted only"
        ),
    },
}
EXPECTED = {
    "taskset_1_cardinal_1yr": {
        "n_fold0": 63603,
        "n_all": 63603,
        "n_valid": 15910,
        "seeds": [
            1427346963,
            1427346964,
            1427346965
        ],
        "bootstrap_seed": 438101677
    },
    "taskset_1_cardinal_10yr": {
        "n_fold0": 63585,
        "n_all": 63585,
        "n_valid": 15902,
        "seeds": [
            143292132,
            143292133,
            143292134
        ],
        "bootstrap_seed": 1555493143
    },
    "taskset_1_flagship_1yr": {
        "n_fold0": 63622,
        "n_all": 63622,
        "n_valid": 15898,
        "seeds": [
            721006556,
            721006557,
            721006558
        ],
        "bootstrap_seed": 1301759144
    },
    "taskset_1_flagship_10yr": {
        "n_fold0": 63641,
        "n_all": 63641,
        "n_valid": 15906,
        "seeds": [
            2101979283,
            2101979284,
            2101979285
        ],
        "bootstrap_seed": 877988029
    },
    "taskset_2_cardinal_1yr": {
        "n_fold0": 63944,
        "n_all": 63944,
        "n_valid": 15973,
        "seeds": [
            1038108654,
            1038108655,
            1038108656
        ],
        "bootstrap_seed": 1344199215
    },
    "taskset_2_cardinal_10yr": {
        "n_fold0": 63941,
        "n_all": 63941,
        "n_valid": 15977,
        "seeds": [
            692681181,
            692681182,
            692681183
        ],
        "bootstrap_seed": 2142670036
    },
    "taskset_2_flagship_1yr": {
        "n_fold0": 63949,
        "n_all": 63949,
        "n_valid": 15985,
        "seeds": [
            331768247,
            331768248,
            331768249
        ],
        "bootstrap_seed": 60373035
    },
    "taskset_2_flagship_10yr": {
        "n_fold0": 63958,
        "n_all": 63958,
        "n_valid": 15992,
        "seeds": [
            503884685,
            503884686,
            503884687
        ],
        "bootstrap_seed": 1465164922
    },
    "taskset_3_cardinal_1yr": {
        "n_fold0": 63926,
        "n_all": 63726,
        "n_valid": 10369,
        "seeds": [
            648870345,
            648870346,
            648870347
        ],
        "bootstrap_seed": 102813106
    },
    "taskset_3_cardinal_10yr": {
        "n_fold0": 63950,
        "n_all": 63749,
        "n_valid": 10132,
        "seeds": [
            1242070230,
            1242070231,
            1242070232
        ],
        "bootstrap_seed": 582363282
    },
    "taskset_3_flagship_1yr": {
        "n_fold0": 63948,
        "n_all": 63729,
        "n_valid": 7588,
        "seeds": [
            2090013585,
            2090013586,
            2090013587
        ],
        "bootstrap_seed": 966470573
    },
    "taskset_3_flagship_10yr": {
        "n_fold0": 63958,
        "n_all": 63715,
        "n_valid": 7267,
        "seeds": [
            1053273734,
            1053273735,
            1053273736
        ],
        "bootstrap_seed": 2052341815
    },
    "taskset_4_cardinal_1yr": {
        "n_fold0": 63931,
        "n_all": 63757,
        "n_valid": 10581,
        "seeds": [
            259632036,
            259632037,
            259632038
        ],
        "bootstrap_seed": 1008910644
    },
    "taskset_4_cardinal_10yr": {
        "n_fold0": 63936,
        "n_all": 63756,
        "n_valid": 10329,
        "seeds": [
            1791459279,
            1791459280,
            1791459281
        ],
        "bootstrap_seed": 1169540175
    },
    "taskset_4_flagship_1yr": {
        "n_fold0": 63956,
        "n_all": 63743,
        "n_valid": 7488,
        "seeds": [
            1700775276,
            1700775277,
            1700775278
        ],
        "bootstrap_seed": 1872568111
    },
    "taskset_4_flagship_10yr": {
        "n_fold0": 63958,
        "n_all": 63722,
        "n_valid": 7303,
        "seeds": [
            1602662783,
            1602662784,
            1602662785
        ],
        "bootstrap_seed": 492035061
    }
}


def _positive(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate one metric sample and select its positive-weight rows."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if (
        x.ndim != 1 or w.shape != x.shape or not np.isfinite(w).all()
        or np.any(w < 0) or not np.any(w > 0)
        or not np.isfinite(x[w > 0]).all()
    ):
        raise ValueError("invalid weighted metric sample")
    return x[w > 0], w[w > 0]


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    """Return the replication-consistent weighted median.

    Arguments
    ---------
    x, w
        Sample values and non-negative weights, ignoring zero-weight rows.

    Returns
    -------
    float
        Mean of the left and right observations at half the cumulative mass.
    """
    x, w = _positive(x, w)
    order = np.argsort(x, kind="stable")
    x = x[order]
    cumulative = np.cumsum(w[order])
    half = 0.5 * cumulative[-1]
    left = np.searchsorted(cumulative, half, side="left")
    right = np.searchsorted(cumulative, half, side="right")
    return float(0.5 * (x[left] + x[right]))


def sigma_clip(e: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Iteratively clip weighted errors without returning removed rows.

    Arguments
    ---------
    e, w
        Normalised redshift errors and non-negative weights.

    Returns
    -------
    ndarray
        Boolean kept-row mask in the original sample order.
    """
    _positive(e, w)
    e = np.asarray(e, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    keep = w > 0
    while True:
        selected = e[keep]
        weight = w[keep]
        mean = np.sum(weight * selected) / np.sum(weight)
        scale = np.sqrt(np.sum(weight * (selected - mean) ** 2) / np.sum(weight))
        following = keep & (e >= mean - CLIP_SIGMA * scale)
        following &= e <= mean + CLIP_SIGMA * scale
        if np.array_equal(following, keep):
            return keep
        keep = following


def biweight_scale(
    x: np.ndarray, w: np.ndarray, c: float = BIWEIGHT_C,
) -> float:
    """Compute the fixed weighted biweight scale.

    Arguments
    ---------
    x, w
        Values and non-negative replication weights.
    c
        Fixed biweight tuning constant.

    Returns
    -------
    float
        Biweight scale, or zero for zero median absolute deviation.
    """
    x, w = _positive(x, w)
    centre = weighted_median(x, w)
    mad = weighted_median(np.abs(x - centre), w)
    if mad == 0:
        return 0.0
    u = (x - centre) / (c * mad)
    inside = np.abs(u) < 1
    u = u[inside]
    difference = x[inside] - centre
    weight = w[inside]
    numerator = np.sum(w) * np.sum(weight * difference ** 2 * (1 - u ** 2) ** 4)
    denominator = np.sum(weight * (1 - u ** 2) * (1 - 5 * u ** 2))
    value = float(np.sqrt(numerator / denominator ** 2))
    if not np.isfinite(value):
        raise ValueError("non-finite biweight scale")
    return value


def outlier_rate(e: np.ndarray, w: np.ndarray) -> float:
    """Compute the weighted rate above the fixed absolute-error threshold.

    Arguments
    ---------
    e, w
        Normalised redshift errors and non-negative weights.

    Returns
    -------
    float
        Weighted outlier fraction.
    """
    e, w = _positive(e, w)
    return float(np.sum(w[np.abs(e) > OUTLIER_THRESHOLD]) / np.sum(w))


def pit_values(estimate_file: Path, z: np.ndarray) -> np.ndarray:
    """Read the written qp estimate and evaluate its CDF at validation truth.

    Arguments
    ---------
    estimate_file
        Estimate produced by runtime.write_estimate.
    z
        Spectroscopic validation redshifts in file order.

    Returns
    -------
    ndarray
        Finite PIT values from the written ensemble.

    Raises
    ------
    ValueError
        If any PIT value is non-finite.
    """
    import qp
    
    value = np.squeeze(qp.read(str(estimate_file)).cdf(np.vstack(z)))
    if not np.isfinite(value).all():
        raise ValueError("non-finite PIT values")
    return np.atleast_1d(value)


def pit_ks(pit: np.ndarray, w: np.ndarray) -> float:
    """Compute the weighted two-sided PIT Kolmogorov-Smirnov statistic.

    Arguments
    ---------
    pit, w
        PIT values and non-negative replication weights.

    Returns
    -------
    float
        Largest left or right empirical-CDF distance from uniformity.
    """
    pit, w = _positive(pit, w)
    order = np.argsort(pit, kind="stable")
    pit = pit[order]
    w = w[order]
    cumulative = np.cumsum(w) / np.sum(w)
    return float(max(
        np.max(cumulative - pit), np.max(pit - (cumulative - w / w.sum()))
    ))


def metric_values(e: np.ndarray, pit: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Evaluate outlier, clipped-biweight and PIT metrics in their fixed order.

    Arguments
    ---------
    e, pit, w
        Normalised errors, PIT values and common non-negative weights.

    Returns
    -------
    ndarray
        Three finite metric values, each smaller when better.
    """
    keep = sigma_clip(e, w)
    return np.asarray([
        outlier_rate(e, w), biweight_scale(np.asarray(e)[keep], np.asarray(w)[keep]),
        pit_ks(pit, w),
    ], dtype=np.float64)


def biweight_location(
    x: np.ndarray, w: np.ndarray, c: float = 6.0,
) -> float:
    """Compute the replication-consistent weighted biweight location.

    Arguments
    ---------
    x, w
        Sample values and non-negative weights, ignoring zero-weight rows.
    c
        Fixed biweight location tuning constant.

    Returns
    -------
    float
        Biweight location, or the weighted median for zero absolute deviation.
    """
    x, w = _positive(x, w)
    centre = weighted_median(x, w)
    mad = weighted_median(np.abs(x - centre), w)
    if mad == 0:
        return centre
    u = (x - centre) / (c * mad)
    inside = np.abs(u) < 1
    kernel = (1 - u[inside] ** 2) ** 2
    return float(
        centre + np.sum(w[inside] * (x[inside] - centre) * kernel)
        / np.sum(w[inside] * kernel)
    )


def pit_cvm(pit: np.ndarray, w: np.ndarray) -> float:
    """Integrate the weighted empirical PIT CDF against uniformity.

    Arguments
    ---------
    pit, w
        PIT values and non-negative replication weights, ignoring zero weights.

    Returns
    -------
    float
        Total mass times the integrated squared CDF difference.
    """
    pit, w = _positive(pit, w)
    order = np.argsort(pit, kind="stable")
    total = np.sum(w)
    x = np.concatenate(([0.0], pit[order], [1.0]))
    cumulative = np.concatenate(([0.0], np.cumsum(w[order]) / total))
    return float(total * np.sum(
        ((x[1:] - cumulative) ** 3 - (x[:-1] - cumulative) ** 3) / 3
    ))


def metric_values_v2(
    e: np.ndarray, pit: np.ndarray, w: np.ndarray,
) -> np.ndarray:
    """Evaluate the four primary and two secondary organisers' metrics.

    Arguments
    ---------
    e, pit, w
        Normalised errors, PIT values and common non-negative weights.

    Returns
    -------
    ndarray
        Six values in the grouped run's fixed primary-then-secondary order.
    """
    e = np.asarray(e, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    keep = sigma_clip(e, w)
    scatter = biweight_scale(e[keep], w[keep])
    positive_e, positive_w = _positive(e, w)
    return np.asarray([
        abs(biweight_location(e[keep], w[keep])), scatter,
        outlier_rate(e, w), pit_ks(pit, w),
        np.sum(positive_w[np.abs(positive_e) > 3 * scatter]) / np.sum(positive_w),
        pit_cvm(pit, w),
    ], dtype=np.float64)


def bootstrap_counts(n: int, seed: int, n_bootstrap: int) -> np.ndarray:
    """Draw the fixed paired-bootstrap object counts.

    Arguments
    ---------
    n
        Number of validation objects.
    seed
        Scenario bootstrap seed.
    n_bootstrap
        Number of paired replicates.

    Returns
    -------
    ndarray
        Int64 counts with one n-object resample per row.
    """
    if n <= 0 or n_bootstrap <= 0:
        raise ValueError("bootstrap dimensions must be positive")
    generator = np.random.default_rng(seed)
    return np.stack([
        np.bincount(generator.integers(0, n, size=n), minlength=n)
        for _ in range(n_bootstrap)
    ]).astype(np.int64, copy=False)


def promotion(
    improve: list[bool], worsen: list[bool], n_primary: int = 3,
) -> bool:
    """Apply the fixed promotion truth rule to primary metrics only.

    Arguments
    ---------
    improve, worsen
        Interval-based improvement and worsening flags for primary metrics.
    n_primary
        Number of primary metrics required by the comparison rule.

    Returns
    -------
    bool
        Whether at least two improve and none worsens.
    """
    if len(improve) != n_primary or len(worsen) != n_primary:
        raise ValueError("promotion requires exactly the primary metric flags")
    return bool(sum(improve) >= 2 and not any(worsen))


def _json_value(value: object) -> object:
    """Convert arrays and NumPy scalars to the public JSON value types."""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("unsupported comparison JSON value")


def _write_json(path: Path, value: dict) -> None:
    """Create one finite JSON output without overwriting a previous file."""
    with path.open("x") as stream:
        json.dump(_json_value(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def _save_npz(path: Path, **arrays: np.ndarray) -> None:
    """Create one numeric/Unicode NumPy archive without overwriting."""
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def _rows_sha256(rows: np.ndarray) -> str:
    """Hash training-file row indices as C-ordered little-endian int64 bytes."""
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes("C")).hexdigest()


def fit_scenario(
    train: dict[str, np.ndarray], test: dict[str, np.ndarray], fold: np.ndarray,
    validation_input: Path, validation_truth: Path, som: dict, task: int,
    seeds: list[int], destination: Path, *, group: np.ndarray | None = None,
) -> dict:
    """Fit both recipes using only fold zero and write validation estimates.

    Arguments
    ---------
    train, test, fold
        Public catalogues and the fixed training-row fold array.
    validation_input, validation_truth
        Harness-layout spectroscopic validation input and truth paths.
    som
        Scenario SOM dictionary returned by som.load.
    task, seeds
        Task set and every pre-registered model seed to run.
    destination
        New per-scenario fit directory.
    group
        Optional canonical cell-group array for grouped R1 resampling.

    Returns
    -------
    dict
        Complete fit summary with only JSON-compatible values.

    Raises
    ------
    RuntimeError
        If a written estimate fails its gate or fold-zero duplicates are removed.
    FileExistsError
        If the destination already exists.
    """
    import qp
    
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    valid = catalog.read_catalog(validation_input)
    truth_catalog = catalog.read_catalog(validation_truth)
    z = np.asarray(truth_catalog["redshift"], dtype=np.float64)
    if (
        not np.isfinite(z).all()
        or not np.array_equal(valid["object_id"], truth_catalog["object_id"])
    ):
        raise RuntimeError("validation input and truth differ")
    fold = np.asarray(fold)
    train0 = {name: column[fold == 0] for name, column in train.items()}
    training_hash = _rows_sha256(np.flatnonzero(fold == 0))
    portable = som_module.runtime_som(som, group=group)
    simulation = runtime.infer_simulation(train0)
    _, labelled = runtime.labels(
        train0, runtime.LABEL_POLICY[task], runtime.REDSHIFT_MAX.get(simulation, 3.0)
    )
    n_all = int(np.count_nonzero(labelled))
    paired_rows = {}
    summary = {
        "git": records.git_describe(paths.code()),
        "job_id": os.environ.get("SLURM_JOB_ID", ""), "host": socket.gethostname(),
        "task": int(task), "n_valid": int(len(z)),
        "training_rows_sha256": training_hash, "fits": [],
    }
    for k, seed in enumerate(seeds):
        for recipe in RECIPES:
            started = time.perf_counter()
            model = runtime.train(
                train0, test, task, recipe=recipe, seed=seed,
                som=portable if recipe == "R1" else None,
            )
            train_seconds = time.perf_counter() - started
            accounting = model["rows"]
            fzb = model["fzb"]
            if (
                model["seed"] != int(seed) or accounting["n_duplicate"] != 0
                or accounting["n_input"] != int(np.count_nonzero(fold == 0))
                or fzb["n_all"] != n_all
                or fzb["n_fit"] != accounting["n_fit"]
                or fzb["n_tune"] != accounting["n_tune"]
                or fzb["n_fit"] + fzb["n_tune"] != n_all
            ):
                raise RuntimeError("fit seed or training-row accounting differs")
            if recipe == "R0":
                paired_rows[k] = (accounting["n_fit"], accounting["n_tune"])
            else:
                if group is not None and (
                    model["r1"].get("units") != "groups"
                    or model["r1"].get("n_units") != portable["n_groups"]
                ):
                    raise RuntimeError("R1 grouped units differ from its map")
                if paired_rows[k] != (accounting["n_fit"], accounting["n_tune"]):
                    raise RuntimeError("paired inner split counts differ")
                for part in ("fit", "tune"):
                    diag = model["r1"][part]
                    if (
                        diag["size"] != accounting[f"n_{part}"]
                        or diag["max_multiplicity"] > runtime.R1_CAP
                    ):
                        raise RuntimeError("R1 part size or multiplicity differs")
            started = time.perf_counter()
            pdfs, _, object_id = runtime.estimate(model, valid)
            estimate_file = destination / f"{recipe}_s{k}.hdf5"
            runtime.write_estimate(estimate_file, pdfs, object_id)
            estimate_seconds = time.perf_counter() - started
            gate = checks.check_estimate(
                estimate_file, validation_input, expected_rows=len(z)
            )
            if not gate["ok"]:
                raise RuntimeError("written validation estimate failed its gate")
            ensemble = qp.read(str(estimate_file))
            zmode = np.asarray(ensemble.ancil["zmode"]).squeeze()
            object_id = np.asarray(ensemble.ancil["object_id"])
            pit = pit_values(estimate_file, z)
            _save_npz(
                destination / f"{recipe}_s{k}.npz", zmode=zmode,
                pit=pit, object_id=object_id,
            )
            row = {
                "recipe": recipe, "k": int(k), "seed": int(seed),
                "model_seed": int(model["seed"]),
                "n_fold0": int(model["rows"]["n_input"]),
                "n_duplicates_removed": int(model["rows"]["n_duplicate"]),
                "n_rows_fit": int(model["rows"]["n_fit"]),
                "n_rows_tune": int(model["rows"]["n_tune"]),
                "n_fit": int(model["fzb"]["n_fit"]),
                "n_tune": int(model["fzb"]["n_tune"]),
                "n_all": int(model["fzb"]["n_all"]), "n_valid": int(len(z)),
                "training_rows_sha256": training_hash,
                "best_basis_count": int(len(model["fzb"]["best_basis"])),
                "bump_threshold": float(model["fzb"]["bump_threshold"]),
                "sharpen_alpha": float(model["fzb"]["sharpen_alpha"]),
                "r1": model.get("r1", {}), "train_seconds": train_seconds,
                "estimate_seconds": estimate_seconds,
                "estimate_sha256": records.sha256_file(estimate_file),
                "check_estimate": gate,
            }
            summary["fits"].append(row)
    summary = _json_value(summary)
    _write_json(destination / "summary.json", summary)
    return summary


def _rule(run: str, n_bootstrap: int = N_BOOTSTRAP) -> dict:
    """Copy one pre-registered rule without sharing mutable registry values.

    Arguments
    ---------
    run
        Listed comparison run identifier.
    n_bootstrap
        Fixed production count, or a synthetic test's smaller replicate count.

    Returns
    -------
    dict
        Independent rule dictionary with the requested replicate count.

    Raises
    ------
    ValueError
        If the run has no pre-registered rule.
    """
    if run not in RULES:
        raise ValueError("unknown comparison run")
    rule = copy.deepcopy(RULES[run])
    rule["n_bootstrap"] = n_bootstrap
    return rule


def _table(
    delta: np.ndarray, replicates: np.ndarray, used: bool, rule: dict,
) -> dict:
    """Summarise all intervals while promoting from primary metrics only."""
    names = rule["metrics"] + rule.get("secondary_metrics", [])
    n_primary = len(rule["metrics"])
    lower, upper = np.percentile(replicates, rule["interval"], axis=0)
    improve = upper < 0
    worsen = lower > 0
    metrics = {}
    for index, name in enumerate(names):
        metrics[name] = {
            "delta": float(delta[index]), "lower": float(lower[index]),
            "upper": float(upper[index]), "improve": bool(improve[index]),
            "worsen": bool(worsen[index]),
        }
        if index >= n_primary:
            metrics[name]["primary"] = False
    return {
        "metrics": metrics,
        "promote": promotion(
            improve[:n_primary].tolist(), worsen[:n_primary].tolist(), n_primary,
        ),
        "used_for_promotion": used,
        "note": "primary" if used else "not used for promotion",
    }


def verdict_from(
    fits_root: Path, weights_inputs: dict[str, dict[str, Path]], destination: Path,
    n_bootstrap: int = N_BOOTSTRAP, *, run: str = "20261031-01",
) -> dict:
    """Write paired-bootstrap metrics and the fixed task-set decision tables.

    Arguments
    ---------
    fits_root
        Root containing completed per-scenario fit directories.
    weights_inputs
        Per-key test, validation_input, validation_truth and som file paths.
    destination
        Comparison directory containing no prior weighting or verdict outputs.
    n_bootstrap
        Fixed replicate count, or a test's smaller synthetic count.
    run
        Comparison rule identifier, defaulting to c05 for existing callers.

    Returns
    -------
    dict
        Task-set tables, with unweighted tables marked unused for promotion.

    Raises
    ------
    FileExistsError
        If any verdict output already exists.
    RuntimeError
        If a fit's stored validation objects or seeds are inconsistent.
    """
    rule = _rule(run, n_bootstrap)
    names = rule["metrics"] + rule.get("secondary_metrics", [])
    grouped = rule.get("som_units") == "groups"
    evaluate = metric_values_v2 if grouped else metric_values
    fits_root = Path(fits_root)
    destination = Path(destination)
    targets = [destination / name for name in (
        "weights", "bootstrap", "metrics.json", "verdict.json"
    )]
    if any(path.exists() for path in targets):
        raise FileExistsError("comparison verdict output already exists")
    destination.mkdir(parents=True, exist_ok=True)
    targets[0].mkdir(exist_ok=False)
    targets[1].mkdir(exist_ok=False)
    metric_output = {
        "recipes": list(RECIPES), "weightings": list(WEIGHTINGS),
        "metrics": list(names), "scenarios": {},
    }
    scenario_output = {}
    differences = {}
    bootstrap_differences = {}
    selected = [s for s in scenarios() if s.key in weights_inputs]
    if not selected or {s.key for s in selected} != set(weights_inputs):
        raise ValueError("comparison contains unknown or no scenarios")
    for scenario in selected:
        key = scenario.key
        inputs = weights_inputs[key]
        test = catalog.read_catalog(inputs["test"])
        valid = catalog.read_catalog(inputs["validation_input"])
        truth_catalog = catalog.read_catalog(inputs["validation_truth"])
        z = np.asarray(truth_catalog["redshift"], dtype=np.float64)
        if (
            not np.isfinite(z).all()
            or not np.array_equal(valid["object_id"], truth_catalog["object_id"])
        ):
            raise RuntimeError("validation input and truth differ")
        som, arrays = som_module.load(inputs["som"])
        group = arrays["group"] if grouped else None
        portable = som_module.runtime_som(som, group=group)
        if grouped:
            portable = runtime._validate_som(portable, scenario.depth)
        codebook = portable["codebook"]
        n_units = portable["n_groups"] if grouped else som["rows"] * som["columns"]
        test_cell = runtime.som_assign(
            codebook, runtime.features(test, scenario.depth)[0]
        )[0]
        valid_cell = runtime.som_assign(
            codebook, runtime.features(valid, scenario.depth)[0]
        )[0]
        test_unit = group[test_cell] if grouped else test_cell
        valid_unit = group[valid_cell] if grouped else valid_cell
        q = runtime.target_fraction(test_unit, n_units)
        p_valid = np.bincount(valid_unit, minlength=n_units) / len(valid_unit)
        weight, info = reweight.importance_weights(q, valid_unit)
        unit_arrays = {"valid_unit": valid_unit} if grouped else {}
        _save_npz(
            targets[0] / f"{key}.npz", q=q, valid_cell=valid_cell,
            p_valid=p_valid, weight=weight, info=np.array(json.dumps(info)),
            **unit_arrays,
        )
        summary = json.loads((fits_root / key / "summary.json").read_text())
        r0 = sorted(
            (row for row in summary["fits"] if row["recipe"] == "R0"),
            key=lambda row: row["k"],
        )
        seeds = [row["seed"] for row in r0]
        if not seeds or [row["k"] for row in r0] != list(range(len(seeds))):
            raise RuntimeError("comparison seed set is incomplete")
        rows = {(row["recipe"], row["k"]): row for row in summary["fits"]}
        if set(rows) != {(recipe, k) for recipe in RECIPES for k in range(len(seeds))}:
            raise RuntimeError("comparison fit set is incomplete")
        counts = bootstrap_counts(
            len(z), derive_seed("bootstrap", scenario.task, scenario.simulation,
                                scenario.depth), n_bootstrap,
        )
        point = np.empty((2, len(seeds), 2, len(names)), dtype=np.float64)
        bootstrap = np.empty(
            (n_bootstrap, 2, len(seeds), 2, len(names)), dtype=np.float64,
        )
        for recipe_index, recipe in enumerate(RECIPES):
            for k, seed in enumerate(seeds):
                if rows[(recipe, k)]["seed"] != seed:
                    raise RuntimeError("paired recipes have different model seeds")
                with np.load(fits_root / key / f"{recipe}_s{k}.npz",
                             allow_pickle=False) as file:
                    object_id = file["object_id"]
                    zmode = file["zmode"]
                    pit = file["pit"]
                if not np.array_equal(object_id, valid["object_id"]):
                    raise RuntimeError("fit object order differs from validation")
                error = (zmode - z) / (1 + z)
                for weighting_index, base in enumerate((weight, np.ones(len(z)))):
                    point[recipe_index, k, weighting_index] = evaluate(
                        error, pit, base
                    )
                    for b, count in enumerate(counts):
                        bootstrap[b, recipe_index, k, weighting_index] = evaluate(
                            error, pit, base * count
                        )
        delta = np.mean(point[1] - point[0], axis=0)
        delta_bootstrap = np.mean(bootstrap[:, 1] - bootstrap[:, 0], axis=1)
        _save_npz(
            targets[1] / f"{key}.npz", values=bootstrap, difference=delta_bootstrap,
            bootstrap_seed=np.array(derive_seed(
                "bootstrap", scenario.task, scenario.simulation, scenario.depth
            ), dtype=np.int64),
            counts_sha256=np.array(_rows_sha256(counts)),
            seeds=np.asarray(seeds, dtype=np.int64), recipes=np.asarray(RECIPES),
            weightings=np.asarray(WEIGHTINGS), metrics=np.asarray(names),
        )
        del counts
        r1 = [rows[("R1", k)]["r1"] for k in range(len(seeds))]
        metric_output["scenarios"][key] = {
            "seeds": seeds, "values": point.tolist(), "validation": info, "r1": r1,
        }
        scenario_output[key] = {
            name: _table(delta[index], delta_bootstrap[:, index], index == 0, rule)
            for index, name in enumerate(WEIGHTINGS)
        }
        scenario_output[key].update({"validation": info, "r1": r1})
        differences[key] = delta
        bootstrap_differences[key] = delta_bootstrap
    task_sets = {}
    for task in sorted({scenario.task for scenario in selected}):
        keys = [scenario.key for scenario in selected if scenario.task == task]
        delta = np.mean([differences[key] for key in keys], axis=0)
        replicate = np.mean([bootstrap_differences[key] for key in keys], axis=0)
        task_sets[str(task)] = {
            name: _table(delta[index], replicate[:, index], index == 0, rule)
            for index, name in enumerate(WEIGHTINGS)
        }
        task_sets[str(task)]["promote"] = task_sets[str(task)]["weighted"]["promote"]
        task_sets[str(task)]["scenarios"] = keys
        if grouped:
            task_sets[str(task)]["coverage"] = float(np.mean([
                1 - scenario_output[key]["validation"]["unsupported_mass"]
                for key in keys
            ]))
    _write_json(targets[2], metric_output)
    _write_json(targets[3], {
        "rule": rule, "task_sets": task_sets,
        "scenarios": scenario_output,
    })
    return task_sets


def _fit_failures(folder: Path, expected: dict, rule: dict) -> list[str]:
    """Check every observable per-fit gate against fixed or synthetic counts."""
    import qp
    
    failures = []
    summary = json.loads((folder / "summary.json").read_text())
    seeds = expected["seeds"]
    if (
        not isinstance(summary["git"], str) or not summary["git"]
        or summary["n_valid"] != expected["n_valid"]
        or summary["training_rows_sha256"] != expected["training_rows_sha256"]
        or len(summary["fits"]) != 2 * len(seeds)
        or ("git" in expected and summary["git"] != expected["git"])
    ):
        failures.append("fit summary provenance or counts")
    expected_files = {"summary.json"} | {
        f"{recipe}_s{k}.{extension}"
        for recipe in RECIPES for k in range(len(seeds))
        for extension in ("hdf5", "npz")
    }
    if {path.name for path in folder.iterdir()} != expected_files:
        failures.append("fit file set")
    rows = {(row["recipe"], row["k"]): row for row in summary["fits"]}
    if set(rows) != {(recipe, k) for recipe in RECIPES for k in range(len(seeds))}:
        failures.append("fit recipe and seed set")
        return failures
    valid = catalog.read_catalog(Path(expected["validation_input"]))
    truth_catalog = catalog.read_catalog(Path(expected["validation_truth"]))
    z = np.asarray(truth_catalog["redshift"], dtype=np.float64)
    if (
        len(z) != expected["n_valid"] or not np.isfinite(z).all()
        or not np.array_equal(valid["object_id"], truth_catalog["object_id"])
    ):
        failures.append("validation input and truth")
    for k, seed in enumerate(seeds):
        for recipe in RECIPES:
            row = rows[(recipe, k)]
            if any(row[field] != value for field, value in {
                "seed": seed, "model_seed": seed, "n_fold0": expected["n_fold0"],
                "n_all": expected["n_all"], "n_valid": expected["n_valid"],
                "n_duplicates_removed": 0,
                "training_rows_sha256": expected["training_rows_sha256"],
            }.items()):
                failures.append("fit fixed counts, seed or training rows")
            if (
                row["n_fit"] != row["n_rows_fit"]
                or row["n_tune"] != row["n_rows_tune"]
                or row["n_fit"] + row["n_tune"] != row["n_all"]
                or row["n_rows_fit"] <= 0 or row["n_rows_tune"] <= 0
                or not 1 <= row["best_basis_count"] <= runtime.FZB_CONFIG["max_basis"]
                or not all(np.isfinite(row[name]) and row[name] >= 0
                           for name in ("train_seconds", "estimate_seconds"))
                or row["bump_threshold"] not in np.linspace(*runtime.FZB_CONFIG["bump"])
                or row["sharpen_alpha"] not in np.linspace(
                    *runtime.FZB_CONFIG["sharpen"]
                )
            ):
                failures.append("fit accounting or tuning fields")
            if recipe == "R1":
                r0 = rows[("R0", k)]
                if any(row[name] != r0[name] for name in ("n_rows_fit", "n_rows_tune")):
                    failures.append("paired inner split counts")
                if row["r1"]["cap"] != 5 or row["r1"]["lambda"] != 0.5:
                    failures.append("R1 fixed policy")
                if rule.get("som_units") == "groups" and (
                    row["r1"].get("units") != "groups"
                    or row["r1"].get("n_units")
                    != expected.get("n_units", rule["som_groups"])
                ):
                    failures.append("R1 grouped units")
                for part in ("fit", "tune"):
                    diag = row["r1"][part]
                    size = row[f"n_rows_{part}"]
                    required_diagnostics = {
                        "n_candidates", "size", "cap", "lambda", "seed",
                        "unsupported_mass", "unsupported_cells", "moved_mass",
                        "n_capped", "ess_weights", "ess", "ess_fraction", "unique",
                        "unique_fraction", "max_multiplicity", "cell_tv_distance",
                        "neff_ge_1", "neff_ge_5", "spec_share_after",
                        "manyband_share_after",
                    }
                    if (
                        set(diag) != required_diagnostics
                        or diag["size"] != size or diag["n_candidates"] != size
                        or diag["cap"] != 5 or diag["lambda"] != 0.5
                        or diag["seed"] != runtime.derive_seed("r1", seed, part)
                        or not 1 <= diag["max_multiplicity"] <= 5
                        or not all(type(value) in (int, float) and np.isfinite(value)
                                   for value in diag.values())
                    ):
                        failures.append("R1 part size, cap, seed or diagnostics")
            elif row["r1"] != {}:
                failures.append("R0 has R1 diagnostics")
            estimate_file = folder / f"{recipe}_s{k}.hdf5"
            gate = checks.check_estimate(
                estimate_file, Path(expected["validation_input"]),
                expected_rows=expected["n_valid"],
            )
            if (
                not gate["ok"] or gate != row["check_estimate"]
                or records.sha256_file(estimate_file) != row["estimate_sha256"]
            ):
                failures.append("written estimate gate or hash")
            ensemble = qp.read(str(estimate_file))
            with np.load(folder / f"{recipe}_s{k}.npz", allow_pickle=False) as file:
                if set(file.files) != {"zmode", "pit", "object_id"}:
                    failures.append("fit array keys")
                zmode, pit, object_id = file["zmode"], file["pit"], file["object_id"]
            if (
                any(value.shape != (expected["n_valid"],)
                    for value in (zmode, pit, object_id))
                or not np.isfinite(zmode).all() or not np.isfinite(pit).all()
                or np.any(pit < 0) or np.any(pit > 1)
                or not np.array_equal(object_id, valid["object_id"])
                or not np.array_equal(object_id, ensemble.ancil["object_id"])
                or not np.array_equal(zmode, np.squeeze(ensemble.ancil["zmode"]))
                or not np.array_equal(pit, pit_values(estimate_file, z))
            ):
                failures.append("fit arrays differ from the written estimate")
    return failures


def check_files(
    root: Path, expected: dict[str, dict], *, run: str = "20261031-01",
) -> list[str]:
    """Check all observable comparison products against explicit expected counts.

    Arguments
    ---------
    root
        Comparison directory containing fits, weights, bootstrap and JSON tables.
    expected
        Per-scenario counts, seeds, row hash and paths; synthetic grouped tests
        also supply their explicit n_units instead of the production count.
    run
        Comparison rule identifier, defaulting to c05 for existing callers.

    Returns
    -------
    list[str]
        Failure labels without disclosing any metric or diagnostic value.
    """
    root = Path(root)
    failures = []
    try:
        rule = _rule(run)
        names = rule["metrics"] + rule.get("secondary_metrics", [])
        grouped = rule.get("som_units") == "groups"
        evaluate = metric_values_v2 if grouped else metric_values
        if {path.name for path in (root / "fits").iterdir()} != set(expected):
            failures.append("comparison scenario fit set")
        commits = set()
        for key, counts in expected.items():
            try:
                failures.extend(f"{key}: {item}" for item in _fit_failures(
                    root / "fits" / key, counts, rule
                ))
                summary = json.loads((root / "fits" / key / "summary.json").read_text())
                commits.add(summary["git"])
            except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                failures.append(f"{key}: missing or invalid fit products")
        if len(commits) != 1:
            failures.append("comparison fit commits differ")
        metrics = json.loads((root / "metrics.json").read_text())
        verdict = json.loads((root / "verdict.json").read_text())
        if (
            metrics["recipes"] != list(RECIPES)
            or metrics["weightings"] != list(WEIGHTINGS)
            or metrics["metrics"] != list(names)
            or set(metrics["scenarios"]) != set(expected)
            or set(verdict["scenarios"]) != set(expected)
            or {path.name for path in (root / "weights").iterdir()}
            != {f"{key}.npz" for key in expected}
            or {path.name for path in (root / "bootstrap").iterdir()}
            != {f"{key}.npz" for key in expected}
        ):
            failures.append("comparison metric, weight or bootstrap sets")
        scenario_delta = {}
        scenario_replicates = {}
        for key, counts in expected.items():
            try:
                with np.load(root / "weights" / f"{key}.npz",
                             allow_pickle=False) as file:
                    required_arrays = {
                        "q", "valid_cell", "p_valid", "weight", "info"
                    }
                    if grouped:
                        required_arrays.add("valid_unit")
                    if set(file.files) != required_arrays:
                        failures.append(f"{key}: weight array keys")
                    q, cell = file["q"], file["valid_cell"]
                    unit = file["valid_unit"] if grouped else cell
                    p_valid, weight = file["p_valid"], file["weight"]
                    info = json.loads(str(file["info"]))
                if grouped and (
                    len(q) != counts.get("n_units", rule["som_groups"])
                    or unit.shape != (counts["n_valid"],)
                    or not np.issubdtype(unit.dtype, np.integer)
                    or np.any(unit < 0) or np.any(unit >= len(q))
                ):
                    failures.append(f"{key}: group unit count or assignments")
                if (
                    q.ndim != 1 or not len(q) or p_valid.shape != q.shape
                    or cell.shape != (counts["n_valid"],)
                    or weight.shape != (counts["n_valid"],)
                    or not np.isfinite(q).all() or np.any(q < 0)
                    or not np.isclose(q.sum(), 1.0)
                    or not np.isfinite(weight).all() or np.any(weight < 0)
                    or not np.isclose(weight.mean(), 1.0)
                    or not np.array_equal(p_valid, np.bincount(
                        unit, minlength=len(q)
                    ) / len(unit))
                ):
                    failures.append(f"{key}: weight shape, support or normalisation")
                generated_weight, generated_info = reweight.importance_weights(q, unit)
                if (
                    not np.array_equal(weight, generated_weight)
                    or info != generated_info
                ):
                    failures.append(f"{key}: weighting rule or diagnostics")
                point = np.asarray(
                    metrics["scenarios"][key]["values"], dtype=np.float64
                )
                if (
                    point.shape != (2, len(counts["seeds"]), 2, len(names))
                    or not np.isfinite(point).all()
                    or metrics["scenarios"][key]["seeds"] != counts["seeds"]
                    or metrics["scenarios"][key]["validation"] != info
                ):
                    failures.append(f"{key}: metric dimensions or finite values")
                with np.load(root / "bootstrap" / f"{key}.npz",
                             allow_pickle=False) as file:
                    bootstrap = file["values"]
                    difference = file["difference"]
                    bootstrap_seed = int(file["bootstrap_seed"])
                    counts_sha256 = str(file["counts_sha256"])
                    if (
                        tuple(file["recipes"]) != RECIPES
                        or tuple(file["weightings"]) != WEIGHTINGS
                        or tuple(file["metrics"]) != tuple(names)
                        or not np.array_equal(file["seeds"], counts["seeds"])
                    ):
                        failures.append(f"{key}: bootstrap axes or seeds")
                if (
                    bootstrap.shape != (counts["n_bootstrap"], 2,
                                        len(counts["seeds"]), 2, len(names))
                    or not np.isfinite(bootstrap).all()
                    or bootstrap_seed != counts["bootstrap_seed"]
                    or difference.shape != (counts["n_bootstrap"], 2, len(names))
                    or not np.array_equal(
                        difference, np.mean(bootstrap[:, 1] - bootstrap[:, 0], axis=1)
                    )
                    or counts_sha256 != _rows_sha256(bootstrap_counts(
                        counts["n_valid"], counts["bootstrap_seed"],
                        counts["n_bootstrap"]
                    ))
                ):
                    failures.append(f"{key}: bootstrap dimensions, pairing or draws")
                valid = catalog.read_catalog(Path(counts["validation_input"]))
                z = np.asarray(catalog.read_catalog(
                    Path(counts["validation_truth"])
                )["redshift"], dtype=np.float64)
                for recipe_index, recipe in enumerate(RECIPES):
                    for k in range(len(counts["seeds"])):
                        with np.load(root / "fits" / key / f"{recipe}_s{k}.npz",
                                     allow_pickle=False) as file:
                            error = (file["zmode"] - z) / (1 + z)
                            pit = file["pit"]
                        for weighting_index, base in enumerate((
                            weight, np.ones(len(z))
                        )):
                            if not np.allclose(
                                point[recipe_index, k, weighting_index],
                                evaluate(error, pit, base), rtol=1e-12, atol=1e-14,
                            ):
                                failures.append(
                                    f"{key}: point metrics differ from files"
                                )
                if "som" in counts and "test" in counts:
                    trained, arrays = som_module.load(Path(counts["som"]))
                    group = arrays["group"] if grouped else None
                    portable = som_module.runtime_som(trained, group=group)
                    depth = parse(key).depth
                    if grouped:
                        portable = runtime._validate_som(portable, depth)
                    codebook = portable["codebook"]
                    test = catalog.read_catalog(Path(counts["test"]))
                    test_cell = runtime.som_assign(
                        codebook, runtime.features(test, depth)[0]
                    )[0]
                    expected_cell = runtime.som_assign(
                        codebook, runtime.features(valid, depth)[0]
                    )[0]
                    test_unit = group[test_cell] if grouped else test_cell
                    expected_unit = group[expected_cell] if grouped else expected_cell
                    n_units = portable["n_groups"] if grouped else len(q)
                    expected_q = runtime.target_fraction(test_unit, n_units)
                    if (
                        not np.array_equal(q, expected_q)
                        or not np.array_equal(cell, expected_cell)
                        or (grouped and not np.array_equal(unit, expected_unit))
                    ):
                        failures.append(f"{key}: weight units differ from inputs")
                delta = np.mean(point[1] - point[0], axis=0)
                for weighting_index, name in enumerate(WEIGHTINGS):
                    if verdict["scenarios"][key][name] != _table(
                        delta[weighting_index], difference[:, weighting_index],
                        weighting_index == 0, rule,
                    ):
                        failures.append(f"{key}: scenario interval flags or rule")
                summary = json.loads((root / "fits" / key / "summary.json").read_text())
                r1 = [row["r1"] for row in sorted(
                    (row for row in summary["fits"] if row["recipe"] == "R1"),
                    key=lambda row: row["k"],
                )]
                if (
                    verdict["scenarios"][key]["validation"] != info
                    or verdict["scenarios"][key]["r1"] != r1
                    or metrics["scenarios"][key]["r1"] != r1
                ):
                    failures.append(f"{key}: verdict validation or R1 diagnostics")
                scenario_delta[key] = delta
                scenario_replicates[key] = difference
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError):
                failures.append(f"{key}: missing or invalid comparison products")
        tasks = sorted({parse(key).task for key in expected})
        if set(verdict["task_sets"]) != {str(task) for task in tasks}:
            failures.append("comparison task-set verdict set")
        for task in tasks:
            keys = [s.key for s in scenarios() if s.task == task and s.key in expected]
            if any(key not in scenario_delta for key in keys):
                continue
            delta = np.mean([scenario_delta[key] for key in keys], axis=0)
            replicate = np.mean([scenario_replicates[key] for key in keys], axis=0)
            table = verdict["task_sets"][str(task)]
            if (
                table["scenarios"] != keys
                or table["promote"] != table["weighted"]["promote"]
            ):
                failures.append("task-set membership or primary verdict")
            for index, name in enumerate(WEIGHTINGS):
                if table[name] != _table(
                    delta[index], replicate[:, index], index == 0, rule,
                ):
                    failures.append("task-set interval flags or promotion rule")
            if grouped and table["coverage"] != float(np.mean([
                1 - metrics["scenarios"][key]["validation"]["unsupported_mass"]
                for key in keys
            ])):
                failures.append("task-set coverage")
        replicate_counts = {item["n_bootstrap"] for item in expected.values()}
        if (
            len(replicate_counts) != 1
            or verdict["rule"] != _rule(run, replicate_counts.pop())
        ):
            failures.append("comparison rule constants")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError):
        failures.append("comparison missing or invalid products")
    return failures


def _clean_git() -> str:
    """Refuse a dirty source tree before a real run writes anything."""
    git = records.git_describe(paths.code())
    if git.endswith("-dirty"):
        raise RuntimeError("comparison refuses a dirty tree")
    return git


def _input_paths(scenario: Scenario, folds_run: str, evaluation_run: str,
                 som_run: str) -> dict[str, Path]:
    """Construct only the card-authorized canonical scenario input paths."""
    evaluation = paths.run_folder("data", "evaluation", evaluation_run)
    return {
        "training": scenario.public_path("training"),
        "test": scenario.public_path("test"),
        "fold": paths.run_folder("data", "folds", folds_run) / f"{scenario.key}.hdf5",
        "validation_input": (
            evaluation / "validation_input" / scenario.file_name("test")
        ),
        "validation_truth": (
            evaluation / "validation_truth" / scenario.file_name("test")
        ),
        "som": paths.run_folder("data", "som", som_run) / f"{scenario.key}.npz",
    }


def _seed_table() -> dict[str, dict]:
    """Copy the immutable card table and confirm its derived seeds agree."""
    result = {}
    if set(EXPECTED) != {s.key for s in scenarios()}:
        raise RuntimeError("fixed comparison scenario table differs")
    for scenario in scenarios():
        item = dict(EXPECTED[scenario.key])
        seeds = [derive_seed("comparison", scenario.task, scenario.simulation,
                             scenario.depth, k) for k in range(N_SEEDS)]
        bootstrap_seed = derive_seed(
            "bootstrap", scenario.task, scenario.simulation, scenario.depth
        )
        if item["seeds"] != seeds or item["bootstrap_seed"] != bootstrap_seed:
            raise RuntimeError(
                "fixed comparison seeds differ from the project algorithm"
            )
        item["seeds"] = list(item["seeds"])
        item["n_bootstrap"] = N_BOOTSTRAP
        result[scenario.key] = item
    return result


def prepare(run: str, folds_run: str, evaluation_run: str, som_run: str) -> dict:
    """Validate prerequisites and create a clean, immutable comparison plan.

    Arguments
    ---------
    run, folds_run, evaluation_run, som_run
        Card-pinned identifiers for the new comparison and its input runs.

    Returns
    -------
    dict
        Clean commit, fixed rule, seed/count table and hashed input paths.

    Raises
    ------
    FileExistsError
        If the comparison data or record run already exists.
    RuntimeError
        If source, prerequisites or a fixed validation count fails its gate.
    """
    root = paths.run_folder("data", "comparison", run)
    record_root = paths.run_folder("records", "comparison", run)
    if root.exists() or record_root.exists():
        raise FileExistsError("comparison run folder already exists")
    rule = _rule(run)
    if som_module.settings(som_run) != {
        "rows": rule.get("som_rows", 32),
        "columns": rule.get("som_columns", 32),
        "n_groups": rule.get("som_groups", 0),
    }:
        raise RuntimeError("comparison SOM settings differ from its rule")
    git = _clean_git()
    for stage, verify, input_run in (
        ("folds", folds.verify, folds_run),
        ("evaluation", truth.verify, evaluation_run),
        ("som", som_module.check, som_run),
    ):
        if verify(input_run):
            raise RuntimeError(f"comparison prerequisite {stage} failed")
    expected = _seed_table()
    plan = {
        "git": git, "run": run, "rule": rule, "folds_run": folds_run,
        "evaluation_run": evaluation_run, "som_run": som_run, "scenarios": {},
    }
    for scenario in scenarios():
        counts = expected[scenario.key]
        inputs = _input_paths(scenario, folds_run, evaluation_run, som_run)
        fold = folds.read_fold_file(inputs["fold"]).fold
        valid = catalog.read_catalog(inputs["validation_input"])
        truth_catalog = catalog.read_catalog(inputs["validation_truth"])
        object_id = np.asarray(valid["object_id"])
        z = np.asarray(truth_catalog["redshift"], dtype=np.float64)
        if (
            not np.issubdtype(object_id.dtype, np.integer)
            or object_id.shape != (counts["n_valid"],) or z.shape != object_id.shape
            or not np.array_equal(object_id, truth_catalog["object_id"])
            or np.any(object_id < 0) or np.any(object_id >= len(fold))
            or not np.all(fold[object_id] == 1) or not np.isfinite(z).all()
            or np.count_nonzero(fold == 0) != counts["n_fold0"]
        ):
            raise RuntimeError("comparison validation or fold-zero count differs")
        plan["scenarios"][scenario.key] = dict(
            counts, inputs={name: str(path) for name, path in inputs.items()},
            sha256={name: records.sha256_file(path) for name, path in inputs.items()},
            training_rows_sha256=_rows_sha256(np.flatnonzero(fold == 0)),
        )
    root.mkdir(parents=True, exist_ok=False)
    _write_json(root / "plan.json", plan)
    return plan


def _load_plan(run: str, require_clean: bool) -> tuple[Path, dict]:
    """Read a plan only after checking its canonical paths, table and commit."""
    root = paths.run_folder("data", "comparison", run)
    plan = json.loads((root / "plan.json").read_text())
    expected = _seed_table()
    if (
        plan["run"] != run or plan["rule"] != _rule(run)
        or not isinstance(plan["git"], str) or not plan["git"]
        or plan["git"].endswith("-dirty")
        or set(plan["scenarios"]) != set(expected)
    ):
        raise RuntimeError("comparison plan constants or provenance differ")
    if require_clean and _clean_git() != plan["git"]:
        raise RuntimeError("comparison source commit differs from its plan")
    for scenario in scenarios():
        item = plan["scenarios"][scenario.key]
        inputs = _input_paths(
            scenario, plan["folds_run"], plan["evaluation_run"], plan["som_run"]
        )
        if (
            any(item[name] != value for name, value in expected[scenario.key].items())
            or item["inputs"] != {name: str(path) for name, path in inputs.items()}
            or set(item["sha256"]) != set(inputs)
            or not re.fullmatch("[0-9a-f]{64}", item["training_rows_sha256"])
        ):
            raise RuntimeError("comparison plan inputs, seeds or counts differ")
    return root, plan


def _verify_plan_inputs(plan: dict, keys: list[str] | None = None) -> None:
    """Verify the hashes of the original files before a real fit or verdict."""
    selected = list(plan["scenarios"]) if keys is None else keys
    for key in selected:
        item = plan["scenarios"][key]
        for role, filename in item["inputs"].items():
            if records.sha256_file(Path(filename)) != item["sha256"][role]:
                raise RuntimeError("comparison input checksum differs from its plan")


def _production_expected(plan: dict) -> dict[str, dict]:
    """Add canonical paths and independently checked fold-zero row hashes."""
    expected = _seed_table()
    for key, counts in expected.items():
        item = plan["scenarios"][key]
        inputs = item["inputs"]
        fold = folds.read_fold_file(Path(inputs["fold"])).fold
        selected = np.flatnonzero(fold == 0)
        training_hash = _rows_sha256(selected)
        if (
            len(selected) != counts["n_fold0"]
            or training_hash != item["training_rows_sha256"]
        ):
            raise RuntimeError("comparison fold-zero rows differ from its plan")
        counts.update({
            "training_rows_sha256": training_hash, "git": plan["git"],
            "validation_input": inputs["validation_input"],
            "validation_truth": inputs["validation_truth"],
            "test": inputs["test"], "som": inputs["som"],
        })
        if plan["rule"].get("som_units") == "groups":
            counts["n_units"] = plan["rule"]["som_groups"]
    return expected


def fit(run: str, index: int) -> dict:
    """Execute one planned array task from the exact clean source commit.

    Arguments
    ---------
    run
        Prepared comparison identifier.
    index
        Index in the canonical sixteen-scenario ordering.

    Returns
    -------
    dict
        Completed per-scenario fit summary.
    """
    root, plan = _load_plan(run, require_clean=True)
    ordered = scenarios()
    if index < 0 or index >= len(ordered):
        raise ValueError("comparison scenario index is outside the plan")
    scenario = ordered[index]
    key = scenario.key
    destination = root / "fits" / key
    if destination.exists():
        raise FileExistsError("comparison fit directory already exists")
    _verify_plan_inputs(plan, [key])
    item = plan["scenarios"][key]
    fold = folds.read_fold_file(Path(item["inputs"]["fold"])).fold
    if (
        np.count_nonzero(fold == 0) != item["n_fold0"]
        or _rows_sha256(np.flatnonzero(fold == 0)) != item["training_rows_sha256"]
    ):
        raise RuntimeError("comparison fold-zero rows differ")
    train = catalog.read_training(scenario)
    test = catalog.read_test(scenario)
    train0 = {name: column[fold == 0] for name, column in train.items()}
    _, labelled = runtime.labels(
        train0, runtime.LABEL_POLICY[scenario.task],
        runtime.REDSHIFT_MAX[scenario.simulation],
    )
    if np.count_nonzero(labelled) != item["n_all"]:
        raise RuntimeError("comparison labelled fold-zero count differs")
    if np.any(runtime.duplicate_mask(train0, test)):
        raise RuntimeError("comparison fold-zero rows contain test duplicates")
    som, arrays = som_module.load(Path(item["inputs"]["som"]))
    grouped = plan["rule"].get("som_units") == "groups"
    group = arrays["group"] if grouped else None
    summary = fit_scenario(
        train, test, fold, Path(item["inputs"]["validation_input"]),
        Path(item["inputs"]["validation_truth"]), som, scenario.task,
        item["seeds"], destination, group=group,
    )
    expected = dict(item, git=plan["git"],
                    validation_input=item["inputs"]["validation_input"],
                    validation_truth=item["inputs"]["validation_truth"])
    if grouped:
        expected["n_units"] = plan["rule"]["som_groups"]
    if _fit_failures(destination, expected, plan["rule"]):
        raise RuntimeError("comparison completed fit failed its count or file gate")
    return summary


def _record_inputs(plan: dict) -> list[Path]:
    """List each original input path recorded by the immutable plan."""
    return [
        Path(filename) for item in plan["scenarios"].values()
        for filename in item["inputs"].values()
    ]


def verdict(run: str) -> dict:
    """Score all complete fits and record the verdict on CFS without printing it.

    Arguments
    ---------
    run
        Prepared comparison identifier with every fit completed.

    Returns
    -------
    dict
        Task-set tables also stored in the immutable record's extra.verdict.
    """
    root, plan = _load_plan(run, require_clean=True)
    if paths.run_folder("records", "comparison", run).exists():
        raise FileExistsError("comparison record run already exists")
    if {path.name for path in (root / "fits").iterdir()} != set(plan["scenarios"]):
        raise RuntimeError("comparison requires all sixteen complete scenarios")
    _verify_plan_inputs(plan)
    expected = _production_expected(plan)
    for key, item in expected.items():
        if _fit_failures(root / "fits" / key, item, plan["rule"]):
            raise RuntimeError("comparison requires complete fits from its plan commit")
    weights_inputs = {
        key: {name: Path(item["inputs"][name]) for name in (
            "test", "validation_input", "validation_truth", "som"
        )}
        for key, item in plan["scenarios"].items()
    }
    task_sets = verdict_from(root / "fits", weights_inputs, root, run=run)
    if check_files(root, expected, run=run):
        raise RuntimeError("comparison verdict failed its product gate")
    seed_record = {}
    for key, item in plan["scenarios"].items():
        for k, seed in enumerate(item["seeds"]):
            seed_record[f"{key}.model.{k}"] = seed
        seed_record[f"{key}.bootstrap"] = item["bootstrap_seed"]
    records.write_record(
        "comparison", run, command=list(sys.orig_argv),
        config=dict(plan["rule"], folds_run=plan["folds_run"],
                    evaluation_run=plan["evaluation_run"], som_run=plan["som_run"]),
        seeds=seed_record, inputs=_record_inputs(plan),
        outputs=sorted(path for path in root.rglob("*") if path.is_file()),
        extra={"verdict": task_sets},
    )
    return task_sets


def check(run: str) -> list[str]:
    """Check the fixed production table, plan, fits and final immutable record.

    Arguments
    ---------
    run
        Comparison identifier to verify without writing.

    Returns
    -------
    list[str]
        Failure labels that contain no metric values or verdict.
    """
    failures = []
    try:
        root, plan = _load_plan(run, require_clean=False)
        _verify_plan_inputs(plan)
        expected = _production_expected(plan)
        failures.extend(check_files(root, expected, run=run))
        if {path.name for path in root.iterdir()} != {
            "plan.json", "fits", "weights", "bootstrap", "metrics.json", "verdict.json"
        }:
            failures.append("comparison top-level output set")
        record_file = paths.run_folder("records", "comparison", run) / "record.json"
        record = json.loads(record_file.read_text())
        verdict_data = json.loads((root / "verdict.json").read_text())
        if (
            set(record) != {
                "stage", "run", "command", "config", "seeds", "git", "started",
                "finished", "host", "python", "inputs", "outputs",
                "environment", "extra",
            }
            or record["stage"] != "comparison" or record["run"] != run
            or record["git"] != plan["git"] or record["git"].endswith("-dirty")
            or record["extra"]["verdict"] != verdict_data["task_sets"]
            or record["environment"] != records.environment_hashes(paths.code())
        ):
            failures.append("comparison immutable record provenance or verdict")
        outputs = {str(path.absolute()) for path in root.rglob("*") if path.is_file()}
        if set(record["outputs"]) != outputs:
            failures.append("comparison recorded output file set")
        inputs = {str(path.absolute()): records.sha256_file(path)
                  for path in _record_inputs(plan)}
        if record["inputs"] != inputs:
            failures.append("comparison recorded input hashes")
        for filename, digest in record["outputs"].items():
            if filename not in outputs or records.sha256_file(Path(filename)) != digest:
                failures.append("comparison recorded output checksum")
        seed_record = {}
        for key, item in plan["scenarios"].items():
            seed_record.update({f"{key}.model.{k}": seed
                                for k, seed in enumerate(item["seeds"])})
            seed_record[f"{key}.bootstrap"] = item["bootstrap_seed"]
        if record["seeds"] != seed_record:
            failures.append("comparison recorded seeds")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError):
        failures.append("comparison missing or invalid plan or record")
    return failures


def reproduce_r0(staging_run: str, work: Path) -> list[dict]:
    """Re-estimate the two prescribed staged R0 models and compare written files.

    Arguments
    ---------
    staging_run
        Existing som_augmentation staging identifier.
    work
        New card-authorized reproduce-r0 scratch directory.

    Returns
    -------
    list[dict]
        Estimate and pair gates for both prescribed cases.

    Raises
    ------
    RuntimeError
        If either estimate or pair gate fails.
    ValueError
        If the work path is outside the card's allowed scratch names.
    """
    staging = paths.run_folder("staging", "som_augmentation", staging_run)
    if not (staging / "VERSION").is_file():
        raise FileNotFoundError("c03 staging VERSION is absent")
    base = Path("/pscratch/sd/y/yhzhang/DESC-PZDC/work/c05_r1_track")
    work = Path(work)
    if work.parent != base or not re.fullmatch(r"reproduce-r0-[1-9][0-9]*", work.name):
        raise ValueError("R0 reproduction work path is outside the card")
    cases = [parse(key) for key in (
        "taskset_1_cardinal_1yr", "taskset_4_flagship_10yr"
    )]
    work.mkdir(exist_ok=False)
    results = []
    for scenario in cases:
        prefix = f"pz_challenge_taskset_{scenario.task}_{scenario.simulation}_pz_"
        model_file = staging / f"{prefix}model_{scenario.depth}.pkl"
        premade_file = staging / f"{prefix}estimate_{scenario.depth}.hdf5"
        output_file = work / premade_file.name
        model = runtime.load_model(model_file)
        test = catalog.read_test(scenario)
        pdfs, _, object_id = runtime.estimate(model, test)
        runtime.write_estimate(output_file, pdfs, object_id)
        estimate_gate = checks.check_estimate(output_file, scenario.public_path("test"))
        pair_gate = checks.check_pair(premade_file, output_file, atol=1e-6)
        results.append({"scenario": scenario.key, "estimate": estimate_gate,
                        "pair": pair_gate})
        if not estimate_gate["ok"] or not pair_gate["ok"]:
            raise RuntimeError("R0 reproduction estimate or pair gate failed")
        print(f"R0 reproduce {scenario.key}: bitwise {pair_gate['bitwise']}")
    _write_json(work / "checks.json", {"cases": results})
    print("R0 reproduce: 2/2 within atol 1e-6")
    return results


def compare_r0(run: str, reference_run: str) -> bool:
    """Read the two runs' forty-eight R0 estimates and report their pair gates.

    Arguments
    ---------
    run, reference_run
        New and reference comparison identifiers whose fits are read only.

    Returns
    -------
    bool
        Whether every pair agrees within the fixed absolute tolerance.
    """
    root = paths.run_folder("data", "comparison", run) / "fits"
    reference = paths.run_folder("data", "comparison", reference_run) / "fits"
    passed = 0
    bitwise = 0
    for scenario in scenarios():
        for k in range(N_SEEDS):
            filename = f"R0_s{k}.hdf5"
            gate = checks.check_pair(
                reference / scenario.key / filename,
                root / scenario.key / filename, atol=1e-6,
            )
            passed += int(gate["ok"])
            bitwise += int(gate["bitwise"])
    print(f"R0 cross-check: {passed}/48 within atol 1e-6, {bitwise} bitwise")
    return passed == 48


def main(argv: list[str] | None = None) -> int:
    """Dispatch real comparison actions while keeping metrics out of log lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "verdict", "check",
                                           "reproduce-r0", "compare-r0"))
    parser.add_argument("--run")
    parser.add_argument("--folds-run")
    parser.add_argument("--evaluation-run")
    parser.add_argument("--som-run")
    parser.add_argument("--index", type=int)
    parser.add_argument("--staging-run")
    parser.add_argument("--reference-run")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "reproduce-r0":
            if args.staging_run is None or args.work is None:
                raise ValueError("reproduce-r0 requires staging-run and work")
            reproduce_r0(args.staging_run, args.work)
            return 0
        if args.run is None:
            raise ValueError("comparison action requires run")
        if args.action == "compare-r0":
            if args.reference_run is None:
                raise ValueError("compare-r0 requires reference-run")
            return 0 if compare_r0(args.run, args.reference_run) else 1
        if args.action == "prepare":
            if any(value is None for value in (
                args.folds_run, args.evaluation_run, args.som_run
            )):
                raise ValueError("prepare requires its three input runs")
            prepare(args.run, args.folds_run, args.evaluation_run, args.som_run)
            print("comparison preparation complete")
        elif args.action == "fit":
            if args.index is None:
                raise ValueError("fit requires index")
            fit(args.run, args.index)
            print("comparison scenario fit complete")
        elif args.action == "verdict":
            verdict(args.run)
            print("comparison verdict recorded")
        else:
            failures = check(args.run)
            if failures:
                for failure in failures:
                    print(f"comparison check failed: {failure}", file=sys.stderr)
                return 1
            print("comparison check OK: 16 scenarios, 96 fits")
        return 0
    except (
        OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError
    ) as error:
        print(
            f"comparison {args.action} failed ({type(error).__name__})", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
