"""Shared magnitude filling and SOM feature construction."""

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np

from pipeline.data import load_config
from pipeline.data.catalog import SURVEYS, error_column, magnitude_column

ONE_SIGMA_ERROR = 2.5 * np.log10(2.0)


def limits(depth: str) -> dict[str, float]:
    """Return the fixed one-sigma magnitude limits for an observing depth.

    Arguments
    ---------
    depth
        Observing depth, either 1yr or 10yr.

    Returns
    -------
    dict[str, float]
        Band names mapped to the unchanged limits recorded in the card.
    """
    return dict(load_config()["limits"]["m1"][depth])


def photometry(
    catalog: Mapping[str, np.ndarray], bands: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Collect native photometry as float64 arrays in the requested band order.

    Arguments
    ---------
    catalog
        Catalogue columns in their original row order.
    bands
        Ordered survey bands.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Magnitude and magnitude-error arrays, each with shape (N, B).
    """
    magnitude = np.column_stack(
        [
            np.asarray(catalog[magnitude_column(band)], dtype=np.float64)
            for band in bands
        ]
    )
    error = np.column_stack(
        [np.asarray(catalog[error_column(band)], dtype=np.float64) for band in bands]
    )
    return magnitude, error


def fill(
    magnitude: np.ndarray,
    error: np.ndarray,
    depth: str,
    bands: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill non-detections and faint magnitudes with the shared limits.

    Arguments
    ---------
    magnitude
        Raw magnitude array with shape (N, B).
    error
        Corresponding magnitude-error array.
    depth
        Observing depth that selects the fixed limits.
    bands
        Ordered survey bands corresponding to the columns.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Filled float64 magnitudes and errors, plus the boolean limited mask.
    """
    depth_limits = limits(depth)
    limit = np.array([depth_limits[band] for band in bands])[None, :]
    magnitude = np.array(magnitude, dtype=np.float64, copy=True)
    error = np.array(error, dtype=np.float64, copy=True)
    limited = ~np.isfinite(magnitude) | (magnitude > limit)
    magnitude = np.where(limited, limit, magnitude)
    error = np.where(limited | ~np.isfinite(error), ONE_SIGMA_ERROR, error)
    return magnitude, error, limited


def som_features(
    catalog: Mapping[str, np.ndarray], depth: str, survey: str = "rubin"
) -> tuple[np.ndarray, list[str]]:
    """Build filled i-band magnitude and adjacent colours for a SOM.

    Arguments
    ---------
    catalog
        Catalogue columns in their original row order.
    depth
        Observing depth that selects the shared limits.
    survey
        Either rubin or rubin_roman.

    Returns
    -------
    tuple[np.ndarray, list[str]]
        Feature values and names, beginning with mag_i.
    """
    bands = SURVEYS[survey]
    magnitude, error = photometry(catalog, bands)
    magnitude, _, _ = fill(magnitude, error, depth, bands)
    index = bands.index("i")
    features = np.concatenate(
        [magnitude[:, index:index + 1], magnitude[:, :-1] - magnitude[:, 1:]],
        axis=1,
    )
    names = ["mag_i", *[f"{a}-{b}" for a, b in zip(bands[:-1], bands[1:])]]
    return features, names


def feature_table(
    catalog: Mapping[str, np.ndarray], depth: str, survey: str
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Build filled features, propagated errors and per-row limiting counts.

    Arguments
    ---------
    catalog
        Catalogue columns in their original row order.
    depth
        Observing depth that selects the shared limits.
    survey
        Either rubin or rubin_roman.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[str], np.ndarray]
        Features, feature errors, names and int8 limiting counts per row.

    Raises
    ------
    ValueError
        If any feature value or propagated error is non-finite.
    """
    bands = SURVEYS[survey]
    magnitude, error = photometry(catalog, bands)
    magnitude, error, limited = fill(magnitude, error, depth, bands)
    index = bands.index("i")
    features = np.concatenate(
        [magnitude[:, index:index + 1], magnitude[:, :-1] - magnitude[:, 1:]],
        axis=1,
    )
    errors = np.concatenate(
        [
            error[:, index:index + 1],
            np.sqrt(error[:, :-1] ** 2 + error[:, 1:] ** 2),
        ],
        axis=1,
    )
    names = ["feat_mag_i", *[f"feat_{a}_{b}" for a, b in zip(bands[:-1], bands[1:])]]
    n_limited = limited.sum(axis=1).astype(np.int8)
    if not np.isfinite(features).all() or not np.isfinite(errors).all():
        raise ValueError("non-finite feature values or errors")
    return features, errors, names, n_limited


def feature_hash(x: np.ndarray) -> str:
    """Return the first sixteen SHA256 hex characters of float64 features.

    Arguments
    ---------
    x
        Feature or error array in the original public-file row order.

    Returns
    -------
    str
        The short digest of contiguous little-endian float64 bytes.
    """
    digest = hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes())
    return digest.hexdigest()[:16]
