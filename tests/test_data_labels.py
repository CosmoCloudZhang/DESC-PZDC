"""Check label policies and flag-based quality on synthetic rows."""

import numpy as np
import pytest

from pipeline.data.catalog import SURVEY_FLAGS
from pipeline.data.labels import (
    LABEL_POLICY,
    MANYBAND_WEIGHT,
    POLICIES,
    REDSHIFT_MAX,
    SOURCE_MANYBAND,
    SOURCE_NONE,
    SOURCE_SPEC,
    labels,
    policies,
    quality_weight,
    survey_flags,
)


def test_spec_and_specmany() -> None:
    """Spectroscopy takes precedence and out-of-range many-band rows stay empty."""
    train = {
        "redshift": np.array([0.2, np.nan, np.nan, np.nan, np.nan, np.inf, np.nan]),
        "redshift_manyband": np.array([1.0, 0.7, 2.35, 2.3501, -0.1, np.nan, 3.0]),
    }
    redshift, source, keep = labels(train, "cardinal", "spec")
    assert redshift.dtype == np.float64
    assert source.dtype == np.int8
    assert keep.dtype == bool
    np.testing.assert_array_equal(source, [0, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(
        keep, [True, False, False, False, False, False, False]
    )
    np.testing.assert_array_equal(
        redshift, [0.2, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    )
    redshift, source, keep = labels(train, "cardinal", "specmany")
    np.testing.assert_array_equal(source, [0, 1, 1, -1, -1, -1, -1])
    np.testing.assert_array_equal(
        redshift, [0.2, 0.7, 2.35, np.nan, np.nan, np.nan, np.nan]
    )
    np.testing.assert_array_equal(keep, source >= 0)
    redshift, source, _ = labels(train, "flagship", "specmany")
    assert source[-1] == SOURCE_MANYBAND
    assert redshift[-1] == REDSHIFT_MAX["flagship"]
    assert source[3] == SOURCE_MANYBAND
    assert source[4] == SOURCE_NONE


def test_missing_manyband_and_unknown_policy() -> None:
    """Specmany works on T1/T2 columns and rejects an unknown policy."""
    train = {"redshift": np.array([0.0, np.nan, 1.5], dtype=np.float32)}
    for actual, expected in zip(
        labels(train, "cardinal", "specmany"),
        labels(train, "cardinal", "spec"),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        labels(train, "cardinal", "other")
    assert POLICIES == ("spec", "specmany")
    assert LABEL_POLICY == {1: "spec", 2: "spec", 3: "specmany", 4: "specmany"}
    assert policies(1) == policies(2) == ("spec",)
    assert policies(3) == policies(4) == POLICIES
    with pytest.raises(ValueError):
        policies(5)


def test_weights_and_flags() -> None:
    """Quality weights use source codes and absent flags are false."""
    sources = np.array([SOURCE_NONE, SOURCE_SPEC, SOURCE_MANYBAND, 9], np.int8)
    assert MANYBAND_WEIGHT == 0.5
    np.testing.assert_array_equal(quality_weight(sources), [0.0, 1.0, 0.5, 0.0])
    np.testing.assert_array_equal(quality_weight(sources, lam=0.25), [0, 1, 0.25, 0])
    train = {
        "redshift": np.array([0.1, np.nan, 0.2]),
        "DESI_BGS": np.array([1.0, 0.5, np.nan]),
        "COSMOS": np.array([0.0, 0.6, 1.0]),
    }
    names, flags = survey_flags(train)
    assert names == list(SURVEY_FLAGS)
    assert flags.shape == (3, 7)
    assert flags.dtype == bool
    np.testing.assert_array_equal(
        flags[:, names.index("DESI_BGS")], [True, False, False]
    )
    np.testing.assert_array_equal(flags[:, names.index("COSMOS")], [False, True, True])
    assert not flags[:, names.index("DEEP2_LSST")].any()
    _, absent = survey_flags({"redshift": train["redshift"]})
    assert not absent.any()
