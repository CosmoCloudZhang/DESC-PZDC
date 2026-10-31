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


def _small_map(
    feature: np.ndarray, rows: int = 4, columns: int = 4,
) -> tuple[dict, np.ndarray]:
    """Train the card's small somoclu map for synthetic checks."""
    import somoclu
    
    initial = som.pca_initialise(feature, rows, columns).astype(np.float32).copy()
    model = somoclu.Somoclu(
        n_columns=columns, n_rows=rows, initialcodebook=initial,
        **som.SOMOCLU_MAP,
    )
    settings = dict(som.SOMOCLU_TRAIN, epochs=5)
    model.train(data=np.ascontiguousarray(feature, dtype=np.float32), **settings)
    codebook = np.asarray(model.codebook, dtype=np.float64).reshape(rows * columns, 6)
    return {
        "codebook": codebook, "rows": rows, "columns": columns,
        "gridtype": "rectangular", "maptype": "toroid",
        "features": list(runtime.FEATURE_NAMES), "depth": "10yr",
        "limits": copy.deepcopy(runtime.LIMITS_M1["10yr"]),
        "n_train": len(feature),
    }, model.bmus[:, 1].astype(np.int64) * columns + model.bmus[:, 0]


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


def test_settings() -> None:
    """Both run configurations retain their fixed dimensions and grouping."""
    assert som.settings("20261031-01") == {
        "rows": 32, "columns": 32, "n_groups": 0,
    }
    assert som.settings("20261031-02") == {
        "rows": 100, "columns": 100, "n_groups": 1000,
    }
    with pytest.raises(ValueError):
        som.settings("20261031-99")


def test_settings_rejects_nonpositive_dimensions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """An invalid registered grid is rejected before any training can start."""
    config = tmp_path / "config"
    config.mkdir()
    (config / "som.toml").write_text(
        '[runs."20261031-02"]\nrows = 0\ncolumns = 100\nn_groups = 0\n'
    )
    monkeypatch.setattr(som.paths, "code", lambda: tmp_path)
    with pytest.raises(ValueError):
        som.settings("20261031-02")


def test_torus_adjacency() -> None:
    """Four-neighbour torus links are symmetric and include both wraps."""
    adjacency = som.torus_adjacency(5, 5)
    assert adjacency.format == "csr" and adjacency.dtype == np.int8
    assert adjacency.shape == (25, 25) and (adjacency != adjacency.T).nnz == 0
    np.testing.assert_array_equal(
        np.asarray(adjacency.sum(axis=1)).ravel(), np.full(25, 4)
    )
    np.testing.assert_array_equal(adjacency.diagonal(), np.zeros(25, dtype=np.int8))
    for cell, neighbours in ((0, (4, 20)), (24, (4, 20))):
        assert all(adjacency[cell, neighbour] == 1 for neighbour in neighbours)


def test_connected_canonical_groups_and_round_trip(tmp_path: Path) -> None:
    """Ward groups repeat, remain connected and survive pickle-free storage."""
    from scipy.sparse.csgraph import connected_components
    
    feature = np.random.default_rng(211).normal(size=(300, 6))
    trained, _ = _small_map(feature, rows=6, columns=6)
    group = som.group_cells(trained["codebook"], 6, 6, 5)
    repeated = som.group_cells(trained["codebook"], 6, 6, 5)
    assert group.dtype == np.int64 and group.shape == (36,)
    assert group[0] == 0 and np.all(np.bincount(group, minlength=5) > 0)
    first = np.asarray([np.flatnonzero(group == label)[0] for label in range(5)])
    assert np.all(np.diff(first) > 0)
    np.testing.assert_array_equal(group, repeated)
    adjacency = som.torus_adjacency(6, 6)
    for label in range(5):
        cells = np.flatnonzero(group == label)
        n_components = connected_components(
            adjacency[cells][:, cells], directed=False
        )[0]
        assert n_components == 1
    path = som.save(tmp_path / "grouped.npz", trained, group=group)
    restored, arrays = som.load(path)
    np.testing.assert_array_equal(restored["codebook"], trained["codebook"])
    np.testing.assert_array_equal(arrays["group"], group)
    for codebook, n_groups in (
        (trained["codebook"], 0), (trained["codebook"], 37),
        (trained["codebook"][:-1], 5), (np.full((36, 6), np.nan), 5),
    ):
        with pytest.raises(ValueError):
            som.group_cells(codebook, 6, 6, n_groups)


def test_grouped_runtime_som_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A grouped adapter map is accepted by actual portable R1 training."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    train = _catalog(2000, 213)
    train["redshift"] = np.random.default_rng(214).uniform(0.05, 2.3, 2000)
    test = _catalog(500, 215)
    feature = runtime.features(test, "10yr")[0][:300]
    trained, _ = _small_map(feature, rows=6, columns=6)
    group = som.group_cells(trained["codebook"], 6, 6, 5)
    portable = som.runtime_som(trained, group=group)
    assert portable["n_groups"] == 5 and portable["group"].dtype == np.int64
    model = runtime.train(
        train, test, 1, recipe="R1", seed=20261031, som=portable
    )
    assert model["recipe"] == "R1"
    assert model["r1"]["units"] == "groups" and model["r1"]["n_units"] == 5
    np.testing.assert_array_equal(model["som"]["group"], group)
    assert model["som"]["group_sha256"] == portable["group_sha256"]


def test_somoclu_near_tie_tolerance() -> None:
    """Only the grouped run permits the prescribed Euclidean near-ties."""
    feature = np.zeros((1, 6))
    codebook = np.zeros((3, 6))
    codebook[:, 0] = [1.0, 1.00005, 1.0002]
    cell, distance = runtime.som_assign(codebook, feature)
    assert som._somoclu_agreement(
        codebook, feature, cell, distance, cell, near_ties=False
    ) == (0, 0.0)
    mismatch, relative = som._somoclu_agreement(
        codebook, feature, cell, distance, np.array([1]), near_ties=True
    )
    assert mismatch == 1 and relative == pytest.approx(5e-5)
    for somoclu_cell, near_ties in ((np.array([1]), False), (np.array([2]), True)):
        with pytest.raises(RuntimeError):
            som._somoclu_agreement(
                codebook, feature, cell, distance, somoclu_cell, near_ties=near_ties
            )
