"""Synthetic maps, deterministic PCA and supported validation weights."""

import copy
from pathlib import Path

import numpy as np
import pytest

from pipeline.selection import reweight, som
from pipeline.submission import runtime


def _catalog(rows: int, seed: int) -> dict[str, np.ndarray]:
    """Build public-layout columns with deterministic depth inference."""
    rng = np.random.default_rng(seed)
    catalog = {
        "ra": rng.uniform(0, 360, rows), "dec": rng.uniform(-50, 10, rows),
        "object_id": np.arange(rows, dtype=np.int64),
    }
    for band in (*runtime.BANDS, "Y", "J", "H"):
        survey = "lsst" if band in runtime.BANDS else "roman"
        catalog[f"mag_{band}_{survey}"] = rng.uniform(20.0, 26.0, rows)
        catalog[f"mag_{band}_{survey}_err"] = np.full(rows, 0.04)
    catalog["mag_i_lsst"][:100] = 22.5
    catalog["mag_i_lsst_err"][:100] = runtime.DEPTH_REFERENCE["10yr"]
    return catalog


def _small_map(feature: np.ndarray) -> tuple[dict, np.ndarray]:
    """Train the card's small somoclu map for synthetic checks."""
    import somoclu
    
    model = somoclu.Somoclu(
        n_columns=4, n_rows=4,
        initialcodebook=som.pca_initialise(feature, 4, 4).astype(np.float32).copy(),
        **som.SOMOCLU_MAP,
    )
    settings = dict(som.SOMOCLU_TRAIN, epochs=5)
    model.train(data=np.ascontiguousarray(feature, dtype=np.float32), **settings)
    codebook = np.asarray(model.codebook, dtype=np.float64).reshape(16, 6)
    return {
        "codebook": codebook, "rows": 4, "columns": 4,
        "gridtype": "rectangular", "maptype": "toroid",
        "features": list(runtime.FEATURE_NAMES), "depth": "10yr",
        "limits": copy.deepcopy(runtime.LIMITS_M1["10yr"]),
        "n_train": len(feature),
    }, model.bmus[:, 1].astype(np.int64) * 4 + model.bmus[:, 0]


def test_pca_sign_and_centre() -> None:
    """Both principal axes have positive largest entries around the mean."""
    feature = np.random.default_rng(201).normal(size=(300, 6))
    codebook = som.pca_initialise(feature, 4, 5)
    np.testing.assert_allclose(codebook.mean(axis=0), feature.mean(axis=0), atol=1e-15)
    for axis in (codebook[15] - codebook[0], codebook[4] - codebook[0]):
        assert axis[np.argmax(np.abs(axis))] > 0
    row, column = som.coordinates(4, 5)
    np.testing.assert_array_equal(row, np.repeat(np.arange(4), 5))
    np.testing.assert_array_equal(column, np.tile(np.arange(5), 4))


def test_save_load(tmp_path: Path) -> None:
    """Numeric arrays and JSON metadata survive a pickle-free round trip."""
    codebook = np.arange(24, dtype=float).reshape(4, 6)
    original = {"codebook": codebook, "rows": 2, "columns": 2, "label": "toy"}
    path = som.save(tmp_path / "som.npz", original, target_cell=np.arange(4))
    restored, arrays = som.load(path)
    np.testing.assert_array_equal(restored.pop("codebook"), codebook)
    assert restored == {
        key: value for key, value in original.items() if key != "codebook"
    }
    np.testing.assert_array_equal(arrays["target_cell"], np.arange(4))


def test_somoclu_assignment_and_repeat() -> None:
    """A small map agrees with NumPy cells and repeats identically."""
    feature = np.random.default_rng(202).normal(size=(300, 6))
    first, cell = _small_map(feature)
    repeated, repeated_cell = _small_map(feature)
    np.testing.assert_array_equal(
        runtime.som_assign(first["codebook"], feature)[0], cell
    )
    np.testing.assert_array_equal(repeated["codebook"], first["codebook"])
    np.testing.assert_array_equal(repeated_cell, cell)


def test_runtime_som_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The adapter produces a map accepted by actual R1 training."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    train = _catalog(2000, 203)
    train["redshift"] = np.random.default_rng(204).uniform(0.05, 2.3, 2000)
    test = _catalog(500, 205)
    feature = runtime.features(train, "10yr")[0][:300]
    trained, _ = _small_map(feature)
    portable = som.runtime_som(trained)
    assert set(portable) == {
        "codebook", "rows", "columns", "gridtype", "maptype", "features",
        "depth", "limits", "n_train", "codebook_sha256",
    }
    model = runtime.train(train, test, 1, recipe="R1", som=portable)
    assert model["recipe"] == "R1"
    assert model["som"]["codebook_sha256"] == portable["codebook_sha256"]


def test_importance_weights() -> None:
    """Unsupported target mass and zero target cells follow the fixed rule."""
    q = np.array([0.5, 0.25, 0.25, 0.0])
    cell = np.array([0, 0, 1, 3])
    weight, info = reweight.importance_weights(q, cell)
    np.testing.assert_allclose(weight, [4 / 3, 4 / 3, 4 / 3, 0])
    assert weight.mean() == pytest.approx(1)
    assert info == pytest.approx({
        "unsupported_mass": 0.25, "unsupported_cells": 1,
        "zero_weight_fraction": 0.25, "ess": 3.0, "ess_fraction": 0.75,
        "max_weight": 4 / 3,
    })
    diagnostic = reweight.original(q, cell, np.array([0, 1, 0, 1]))
    assert diagnostic["unsupported_mass"] == pytest.approx(0.25)
    assert diagnostic["source_share_after"]["spec"] == 0.5
