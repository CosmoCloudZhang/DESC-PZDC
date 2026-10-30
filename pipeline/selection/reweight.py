"""SOM importance weights and the original recipe's coverage diagnostics."""

import numpy as np


def importance_weights(
    q: np.ndarray, valid_cell: np.ndarray,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Weight validation objects by supported target occupancy.

    Arguments
    ---------
    q
        Target fractions in every SOM cell.
    valid_cell
        Integer SOM cell index of each validation object.

    Returns
    -------
    tuple
        Float64 weights with mean one and coverage and weight diagnostics.

    Raises
    ------
    ValueError
        If occupancy or cell indices are invalid or no target mass is supported.
    """
    q = np.asarray(q, dtype=np.float64)
    valid_cell = np.asarray(valid_cell)
    if (
        q.ndim != 1 or not len(q) or not np.isfinite(q).all()
        or np.any(q < 0) or not q.sum() > 0
        or valid_cell.ndim != 1 or not len(valid_cell)
        or not np.issubdtype(valid_cell.dtype, np.integer)
        or np.any(valid_cell < 0) or np.any(valid_cell >= len(q))
    ):
        raise ValueError("invalid target fractions or validation cells")
    valid_cell = valid_cell.astype(np.int64, copy=False)
    p_valid = np.bincount(valid_cell, minlength=len(q)) / len(valid_cell)
    weight = q[valid_cell] / p_valid[valid_cell]
    mean = float(np.mean(weight))
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("no target mass is supported by validation objects")
    weight /= mean
    unsupported = p_valid == 0
    ess = float(np.sum(weight) ** 2 / np.sum(weight ** 2))
    info = {
        "unsupported_mass": float(np.sum(q[unsupported])),
        "unsupported_cells": int(np.sum((q > 0) & unsupported)),
        "zero_weight_fraction": float(np.mean(weight == 0)),
        "ess": ess,
        "ess_fraction": ess / len(valid_cell),
        "max_weight": float(np.max(weight)),
    }
    return weight, info


def quality(source: np.ndarray, lam: float = 0.5) -> np.ndarray:
    """Assign the fixed quality weight to each supplied label source.

    Arguments
    ---------
    source
        Label-source codes: zero for spectroscopy and one for many-band labels.
    lam
        Many-band quality weight.

    Returns
    -------
    ndarray
        Spectroscopic weight one, many-band weight lam and zero otherwise.
    """
    source = np.asarray(source)
    return np.where(source == 0, 1.0, np.where(source == 1, lam, 0.0))


def effective_count(
    cell: np.ndarray, quality_weight: np.ndarray, size: int,
) -> np.ndarray:
    """Sum candidate quality weights in each SOM cell.

    Arguments
    ---------
    cell
        Candidate cell indices.
    quality_weight
        Quality weight of each candidate.
    size
        Number of SOM cells.

    Returns
    -------
    ndarray
        Float64 effective reference count in every cell.
    """
    return np.bincount(cell, weights=quality_weight, minlength=size).astype(np.float64)


def coverage(
    q: np.ndarray, neff: np.ndarray,
    thresholds: tuple[float, ...] = (1.0, 5.0),
) -> dict[str, float]:
    """Measure target mass above each effective reference-count threshold.

    Arguments
    ---------
    q
        Target fractions for every SOM cell.
    neff
        Effective reference count in the same cell order.
    thresholds
        Effective-count thresholds used by the original diagnostics.

    Returns
    -------
    dict
        Covered target mass under the original neff_ge threshold labels.
    """
    return {
        f"neff_ge_{threshold:g}": float(np.sum(q[neff >= threshold]))
        for threshold in thresholds
    }


def original(
    q: np.ndarray, ref_cell: np.ndarray, ref_source: np.ndarray, lam: float = 0.5,
) -> dict:
    """Describe unweighted R0 reference coverage with the original v1 schema.

    Arguments
    ---------
    q
        Target fractions per SOM cell.
    ref_cell, ref_source
        Candidate cell indices and supplied label-source codes.
    lam
        Many-band quality weight.

    Returns
    -------
    dict
        Original coverage, unsupported mass, source shares and occupancy distance.
    """
    cells = len(q)
    size = len(ref_cell)
    neff = effective_count(ref_cell, quality(ref_source, lam), cells)
    supported = neff > 0
    realised = np.bincount(ref_cell, minlength=cells) / size
    rows = np.bincount(np.asarray(ref_source, dtype=np.int64), minlength=2)
    diagnostics = {
        "policy": "NONE", "lambda": lam, "n_min": None, "kappa": None,
        "n_budget": int(size), "n_reference_candidates": int(size),
        "n_mock_candidates": 0,
        "unsupported_mass": float(np.sum(q[~supported])),
        "unsupported_cells": int(np.sum((q > 0) & ~supported)),
        "fallback_mass": 0.0, "clipped_mass": 0.0,
        "requested_mock_mass": 0.0, "mock_fraction": 0.0,
        "mock_fraction_rows": 0.0,
        "ess_weights": float(size), "ess": float(size), "ess_fraction": 1.0,
        "unique": int(size), "unique_fraction": 1.0,
        "unique_reference_fraction": 1.0, "max_multiplicity": 1,
        "cell_tv_distance": float(0.5 * np.sum(np.abs(realised - q))),
        "target_mass_in_reference_free_cells": float(np.sum(q[~supported])),
        "reference_mass_in_target_free_cells": float(np.sum(realised[q == 0])),
        "source_share_after": {
            "spec": float(rows[0] / size),
            "manyband": float(rows[1] / size),
            "mock": 0.0,
        },
    }
    diagnostics.update(coverage(q, neff))
    return diagnostics
