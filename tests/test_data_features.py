"""Check the one shared fill and feature definitions on synthetic arrays."""

import hashlib

import numpy as np
import pytest

from pipeline.data.catalog import (
    LSST_BANDS,
    ROMAN_BANDS,
    SURVEYS,
    error_column,
    magnitude_column,
)
from pipeline.data.features import (
    ONE_SIGMA_ERROR,
    feature_hash,
    feature_table,
    fill,
    limits,
    photometry,
    som_features,
)


def test_fill_limits_and_errors() -> None:
    """NaN and fainter magnitudes use m1 and the fixed one-sigma error."""
    bands = LSST_BANDS
    depth_limits = limits("1yr")
    magnitude = np.array(
        [
            [np.nan, 24.0, 23.0, 22.0, 21.0, 20.0],
            [30.0, depth_limits["g"], 23.0, 22.0, 21.0, 20.0],
        ],
        dtype=np.float64,
    )
    error = np.full((2, 6), 0.1)
    error[0, 1] = np.nan
    original_magnitude = magnitude.copy()
    original_error = error.copy()
    filled, errors, limited = fill(magnitude, error, "1yr", bands)
    assert ONE_SIGMA_ERROR == 0.752574989159953
    assert filled.dtype == errors.dtype == np.float64
    assert limited.dtype == bool
    np.testing.assert_array_equal(filled[:, 0], [depth_limits["u"]] * 2)
    np.testing.assert_array_equal(errors[:, 0], [ONE_SIGMA_ERROR] * 2)
    assert errors[0, 1] == ONE_SIGMA_ERROR
    assert filled[0, 1] == magnitude[0, 1]
    assert filled[1, 1] == depth_limits["g"]
    assert not limited[:, 1:].any()
    np.testing.assert_array_equal(limited[:, 0], [True, True])
    np.testing.assert_array_equal(magnitude, original_magnitude)
    np.testing.assert_array_equal(error, original_error)


def test_fill_promotes_and_handles_infinity() -> None:
    """Filling promotes native float32 and replaces every non-finite input."""
    magnitude = np.array([[np.inf, -np.inf, np.nan]], dtype=np.float32)
    error = np.array([[np.inf, -np.inf, np.nan]], dtype=np.float32)
    filled, errors, limited = fill(magnitude, error, "10yr", ("u", "g", "r"))
    np.testing.assert_array_equal(
        filled, [[limits("10yr")[band] for band in ("u", "g", "r")]]
    )
    np.testing.assert_array_equal(errors, np.full((1, 3), ONE_SIGMA_ERROR))
    assert limited.all()
    assert filled.dtype == errors.dtype == np.float64


def synthetic_catalog() -> dict[str, np.ndarray]:
    """Build two rows with one missing magnitude in the first band."""
    catalog = {}
    for index, band in enumerate(LSST_BANDS + ROMAN_BANDS):
        catalog[magnitude_column(band)] = np.array(
            [19.0 + 0.1 * index, 20.0 + 0.1 * index]
        )
        catalog[error_column(band)] = np.array([0.1, 0.2])
    catalog[magnitude_column("u")][0] = np.nan
    return catalog


@pytest.mark.parametrize("survey", ["rubin", "rubin_roman"])
def test_feature_values_errors_names_and_counts(survey: str) -> None:
    """Both surveys use filled i magnitude, adjacent colours and their errors."""
    catalog = synthetic_catalog()
    bands = SURVEYS[survey]
    magnitude, error = photometry(catalog, bands)
    filled, filled_error, limited = fill(magnitude, error, "1yr", bands)
    features, errors, names, n_limited = feature_table(catalog, "1yr", survey)
    som, som_names = som_features(catalog, "1yr", survey)
    assert features.shape == errors.shape == (2, len(bands))
    assert features.dtype == errors.dtype == np.float64
    assert n_limited.dtype == np.int8
    np.testing.assert_array_equal(n_limited, [1, 0])
    np.testing.assert_array_equal(n_limited, limited.sum(axis=1))
    np.testing.assert_array_equal(som, features)
    assert som_names == [
        "mag_i", *[f"{a}-{b}" for a, b in zip(bands[:-1], bands[1:])]
    ]
    assert names == [f"feat_{name.replace('-', '_')}" for name in som_names]
    np.testing.assert_array_equal(features[:, 0], filled[:, bands.index("i")])
    np.testing.assert_array_equal(features[:, 1:], filled[:, :-1] - filled[:, 1:])
    np.testing.assert_array_equal(errors[:, 0], filled_error[:, bands.index("i")])
    np.testing.assert_array_equal(
        errors[:, 1:], np.sqrt(filled_error[:, :-1] ** 2 + filled_error[:, 1:] ** 2)
    )
    if survey == "rubin":
        default_features, default_names = som_features(catalog, "1yr")
        np.testing.assert_array_equal(default_features, som)
        assert default_names == som_names


def test_feature_table_rejects_nonfinite_errors() -> None:
    """Overflowed propagated errors are rejected before features are used."""
    catalog = synthetic_catalog()
    catalog[error_column("g")] = np.full(2, 1.0e308)
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="non-finite"):
            feature_table(catalog, "1yr", "rubin")


def test_feature_hash_layout() -> None:
    """Hashes use contiguous little-endian float64 bytes for every input layout."""
    values = np.arange(12, dtype=np.float32).reshape(3, 4).T
    expected = hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()[:16]
    assert feature_hash(values) == expected
    assert feature_hash(np.asfortranarray(values, dtype=">f8")) == expected
