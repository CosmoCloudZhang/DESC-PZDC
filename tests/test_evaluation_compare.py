"""Official metric definitions and the complete synthetic comparison path."""

import hashlib
import itertools
from pathlib import Path

import h5py
import numpy as np
import pytest

from pipeline.data.scenarios import derive_seed
from pipeline.evaluation import compare
from pipeline.selection import som
from pipeline.submission import runtime


def _official(e: np.ndarray, pit: np.ndarray) -> np.ndarray:
    """Evaluate the official unweighted definitions on synthetic objects."""
    from astropy.stats import biweight_scale
    from scipy.stats import kstest, sigmaclip
    
    return np.array([
        np.mean(np.abs(e) > 0.2),
        biweight_scale(sigmaclip(e, 3, 3)[0]),
        kstest(pit, "uniform").statistic,
    ])


def test_unit_weights_official_definitions() -> None:
    """All three metrics agree with the official unit-weight formulas."""
    rng = np.random.default_rng(301)
    e = np.concatenate([rng.normal(0.0, 0.05, 300), [-0.7, 0.8, 0.5, -0.4]])
    pit = rng.uniform(0.0, 1.0, len(e))
    actual = compare.metric_values(e, pit, np.ones(len(e)))
    expected = _official(e, pit)
    np.testing.assert_allclose(actual[:2], expected[:2], rtol=1e-10)
    np.testing.assert_allclose(actual[2], expected[2], rtol=1e-12)
    assert compare.weighted_median(e, np.ones(len(e))) == np.median(e)


def test_integer_weights_replicated_sample() -> None:
    """Integer weighting equals physically repeating every validation object."""
    rng = np.random.default_rng(302)
    e = np.concatenate([rng.normal(0, 0.08, 300), [-0.8, 0.9, -0.6, 0.7]])
    pit = np.round(rng.uniform(0, 1, len(e)), 2)
    weight = rng.integers(0, 5, len(e))
    actual = compare.metric_values(e, pit, weight)
    expected = _official(np.repeat(e, weight), np.repeat(pit, weight))
    np.testing.assert_allclose(actual[:2], expected[:2], rtol=1e-10)
    np.testing.assert_allclose(actual[2], expected[2], rtol=1e-12)
    assert compare.weighted_median(e, weight) == np.median(np.repeat(e, weight))


def test_pit_values_from_written_estimate(tmp_path: Path) -> None:
    """PIT is read from the written qp file and respects its support."""
    destination = tmp_path / "estimate.hdf5"
    runtime.write_estimate(destination, np.ones((4, 301)), np.arange(4))
    pit = compare.pit_values(destination, np.array([-0.1, 0.4, 2.1, 3.1]))
    assert np.isfinite(pit).all()
    assert np.all((pit >= 0) & (pit <= 1))
    assert pit[0] == 0 and pit[-1] == 1


def test_bootstrap_reproducible() -> None:
    """Bootstrap counts repeat the fixed paired object draws."""
    first = compare.bootstrap_counts(30, 303, 20)
    second = compare.bootstrap_counts(30, 303, 20)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (20, 30) and np.issubdtype(first.dtype, np.integer)
    np.testing.assert_array_equal(first.sum(axis=1), np.full(20, 30))
    assert not np.array_equal(first[0], first[1])


def test_promotion_truth_table() -> None:
    """At least two improvements and no worsening are both necessary."""
    for flags in itertools.product((False, True), repeat=6):
        improve = flags[:3]
        worsen = flags[3:]
        expected = sum(improve) >= 2 and not any(worsen)
        assert compare.promotion(improve, worsen) is expected


def test_prepare_refuses_existing_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """An existing run is rejected before any verification can write."""
    monkeypatch.setenv("PZDC_OUTPUT", str(tmp_path))
    monkeypatch.setattr(compare.records, "git_describe", lambda _: "test-clean")
    root = tmp_path / "data" / "comparison" / "20261031-01"
    root.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        compare.prepare("20261031-01", "20261031-01", "20261031-01", "20261031-01")
    assert list(root.iterdir()) == []


def _catalog(rows: int, seed: int) -> dict[str, np.ndarray]:
    """Create every public photometry column from independent synthetic rows."""
    rng = np.random.default_rng(seed)
    result = {
        "ra": rng.uniform(0, 360, rows), "dec": rng.uniform(-50, 10, rows),
        "object_id": np.arange(rows, dtype=np.int64),
    }
    for band in (*runtime.BANDS, "Y", "J", "H"):
        survey = "lsst" if band in runtime.BANDS else "roman"
        result[f"mag_{band}_{survey}"] = rng.uniform(20.0, 26.0, rows)
        result[f"mag_{band}_{survey}_err"] = np.full(rows, 0.04)
    result["mag_i_lsst"][:100] = 22.5
    result["mag_i_lsst_err"][:100] = runtime.DEPTH_REFERENCE["10yr"]
    return result


def _write_catalog(path: Path, value: dict[str, np.ndarray]) -> None:
    """Create one harness-layout file below the test's temporary folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as stream:
        for name, column in value.items():
            stream.create_dataset(name, data=column)


def _small_som(test: dict[str, np.ndarray]) -> dict:
    """Train the required four-by-four somoclu map on toy test photometry."""
    import somoclu
    
    feature, names = runtime.features(test, "10yr")
    model = somoclu.Somoclu(
        n_columns=4, n_rows=4,
        initialcodebook=som.pca_initialise(feature, 4, 4).astype(np.float32).copy(),
        **som.SOMOCLU_MAP,
    )
    model.train(
        data=np.ascontiguousarray(feature, dtype=np.float32),
        **dict(som.SOMOCLU_TRAIN, epochs=5),
    )
    return {
        "codebook": np.asarray(model.codebook, dtype=np.float64).reshape(16, 6),
        "rows": 4, "columns": 4, "gridtype": "rectangular", "maptype": "toroid",
        "features": names, "depth": "10yr", "n_train": len(feature),
        "limits": dict(runtime.LIMITS_M1["10yr"]),
    }


def test_synthetic_fit_verdict_and_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Actual fits, persisted gates, bootstrap and checker share one schema."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    monkeypatch.chdir(tmp_path)
    train = _catalog(2000, 311)
    test = _catalog(500, 312)
    redshift = np.random.default_rng(313).uniform(0.05, 2.3, 2000)
    train["redshift"] = redshift.copy()
    train["redshift"][:1700:3] = np.nan
    train["redshift_manyband"] = redshift.copy()
    train["DESI_BGS"] = np.ones(2000, dtype=bool)
    fold = np.zeros(2000, dtype=np.int8)
    fold[1700:] = 1
    valid = {name: train[name][1700:] for name in test}
    truth = dict(valid, redshift=train["redshift"][1700:],
                 training_row=valid["object_id"])
    filename = "pz_challenge_taskset_3_cardinal_test_10yr.hdf5"
    valid_input = tmp_path / "validation_input" / filename
    valid_truth = tmp_path / "validation_truth" / filename
    test_file = tmp_path / "public" / filename
    _write_catalog(valid_input, valid)
    _write_catalog(valid_truth, truth)
    _write_catalog(test_file, test)
    trained = _small_som(test)
    som_file = som.save(tmp_path / "som.npz", trained)
    root = tmp_path / "comparison"
    key = "taskset_3_cardinal_10yr"
    summary = compare.fit_scenario(
        train, test, fold, valid_input, valid_truth, trained, 3, [1234],
        root / "fits" / key,
    )
    assert summary
    inputs = {key: {
        "test": test_file, "validation_input": valid_input,
        "validation_truth": valid_truth, "som": som_file,
    }}
    table = compare.verdict_from(root / "fits", inputs, root, n_bootstrap=20)
    assert table
    expected = {key: {
        "n_fold0": 1700, "n_all": 1700, "n_valid": 300, "seeds": [1234],
        "bootstrap_seed": derive_seed("bootstrap", 3, "cardinal", "10yr"),
        "n_bootstrap": 20,
        "training_rows_sha256": hashlib.sha256(
            np.asarray(np.flatnonzero(fold == 0), dtype="<i8").tobytes("C")
        ).hexdigest(),
        "validation_input": valid_input, "validation_truth": valid_truth,
        "test": test_file, "som": som_file,
    }}
    assert compare.check_files(root, expected) == []
