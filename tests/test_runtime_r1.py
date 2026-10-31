"""Synthetic contracts for unchanged R0 outputs and the R1 additions."""

import copy
import hashlib
import io
import pickle
import pickletools
from pathlib import Path

import h5py
import numpy as np
import pytest

from pipeline.data.scenarios import derive_seed
from pipeline.submission import runtime


def _catalog(rows: int, seed: int, *, depth: str = "10yr") -> dict[str, np.ndarray]:
    """Build the 21 test columns from deterministic synthetic photometry."""
    rng = np.random.default_rng(seed)
    catalog = {
        "ra": rng.uniform(0, 360, rows),
        "dec": rng.uniform(-50, 10, rows),
        "object_id": np.arange(rows, dtype=np.int64),
    }
    for band in (*runtime.BANDS, "Y", "J", "H"):
        survey = "lsst" if band in runtime.BANDS else "roman"
        catalog[f"mag_{band}_{survey}"] = rng.uniform(20.0, 26.0, rows)
        catalog[f"mag_{band}_{survey}_err"] = np.full(rows, 0.04)
    window = min(rows, 100)
    catalog["mag_i_lsst"][:window] = 22.5
    catalog["mag_i_lsst_err"][:window] = runtime.DEPTH_REFERENCE[depth]
    return catalog


def _write_catalog(path: Path, catalog: dict[str, np.ndarray]) -> None:
    """Write a synthetic flat catalogue in a pytest temporary directory."""
    with h5py.File(path, "w") as stream:
        for name, values in catalog.items():
            stream.create_dataset(name, data=values)


def _r0_digest() -> dict[str, str]:
    """Hash predictions, portable boosters and fitted R0 tuning choices."""
    train = _catalog(2000, 101)
    train["redshift"] = np.random.default_rng(102).uniform(0.05, 2.3, 2000)
    test = _catalog(500, 103)
    model = runtime.train(train, test, task=1, recipe="R0", seed=20261031)
    pdfs, zmode, object_id = runtime.estimate(model, test)
    result = {
        name: hashlib.sha256(np.asarray(value, dtype=dtype).tobytes("C")).hexdigest()
        for name, value, dtype in (
            ("pdfs", pdfs, "<f8"),
            ("zmode", zmode, "<f8"),
            ("object_id", object_id, "<i8"),
        )
    }
    result["boosters"] = hashlib.sha256(b"".join(model["fzb"]["boosters"])).hexdigest()
    for name in ("best_basis", "bump_threshold", "sharpen_alpha"):
        value = model["fzb"][name]
        if name == "best_basis":
            value = value.tolist()
        result[name] = hashlib.sha256(repr(value).encode("ascii")).hexdigest()
    return result


R0_DIGEST = {
    "pdfs":
        "f06d727a72f87c0f5713d38cca6566622096ccf22d1052faab558d2c371980ac",
    "zmode":
        "99c1e915643e6c57f603e6a22bda457e360f2e612afd235c7914a6e32bea14b6",
    "object_id":
        "0c3fc3e2e8b0514136a044efedc6d6aa32df05e1f58c8cca9cc665e1521f4c8c",
    "boosters":
        "a1c3ecdc5432227927eef56042cfe2058d8bf3cedfa983fdf31254097df2beef",
    "best_basis":
        "923682bea6d517dc178d480c88e129e485ed902f4fa024866666658cd4ea6836",
    "bump_threshold":
        "a7e46abf169710b34fe8898b950d57ec0863c3a4190e4b38c56b1f9f257d50e7",
    "sharpen_alpha":
        "973b372a514f91db8219fef585cdf81b09196afd7948f5fb1e29c2016dd995a0",
}


def test_r0_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the pinned R0 predictions, booster bytes and tuning choices."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    assert _r0_digest() == R0_DIGEST


def _som(catalog: dict[str, np.ndarray]) -> dict:
    """Build a portable synthetic map with the exact runtime metadata."""
    matrix, _ = runtime.features(catalog, "10yr")
    codebook = matrix[np.linspace(0, len(matrix) - 1, 16, dtype=int)].copy()
    return {
        "codebook": codebook, "rows": 4, "columns": 4,
        "gridtype": "rectangular", "maptype": "toroid",
        "features": list(runtime.FEATURE_NAMES), "depth": "10yr",
        "limits": copy.deepcopy(runtime.LIMITS_M1["10yr"]),
        "n_train": len(matrix),
        "codebook_sha256": hashlib.sha256(
            np.asarray(codebook, dtype="<f8").tobytes("C")
        ).hexdigest(),
    }


def _r1_digest() -> dict[str, str]:
    """Hash ungrouped R1 predictions, portable boosters and diagnostics."""
    train = _catalog(2000, 101)
    train["redshift"] = np.random.default_rng(102).uniform(0.05, 2.3, 2000)
    test = _catalog(500, 103)
    model = runtime.train(
        train, test, task=1, recipe="R1", seed=20261031, som=_som(train)
    )
    pdfs, zmode, object_id = runtime.estimate(model, test)
    result = {
        name: hashlib.sha256(np.asarray(value, dtype=dtype).tobytes("C")).hexdigest()
        for name, value, dtype in (
            ("pdfs", pdfs, "<f8"),
            ("zmode", zmode, "<f8"),
            ("object_id", object_id, "<i8"),
        )
    }
    result["boosters"] = hashlib.sha256(b"".join(model["fzb"]["boosters"])).hexdigest()
    result["r1"] = hashlib.sha256(repr(model["r1"]).encode("ascii")).hexdigest()
    return result


R1_DIGEST = {
    "pdfs":
        "830dadff712a0504254f80d80e161d78a5b1ac610d94fce535e7c812479515d2",
    "zmode":
        "f80b4dfbdb623b03fa9aa6c50e80d076ca9ad7af795705449470899990e71952",
    "object_id":
        "0c3fc3e2e8b0514136a044efedc6d6aa32df05e1f58c8cca9cc665e1521f4c8c",
    "boosters":
        "a8c4222696d9e5c2c718cdc0b0dff13fd3cabe24b0c0e4da49e1b1a969a49e7b",
    "r1":
        "f0d67e05808c61b0587f0ad2d5e9b8588b98e546daf4777ecd683305c97eb6c6",
}


def test_r1_ungrouped_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the pinned ungrouped R1 outputs before adding grouping."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    assert _r1_digest() == R1_DIGEST


def test_som_assign() -> None:
    """Assignment preserves first ties, chunk boundaries and finite checks."""
    rng = np.random.default_rng(111)
    codebook = rng.normal(size=(8, 6))
    codebook[4] = codebook[0]
    feature = np.vstack([codebook[0], rng.normal(size=(37, 6))])
    d2 = ((feature[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
    expected = np.argmin(d2, axis=1)
    cell, distance = runtime.som_assign(codebook, feature)
    chunk_cell, chunk_distance = runtime.som_assign(codebook, feature, chunk=7)
    np.testing.assert_array_equal(cell, expected)
    np.testing.assert_array_equal(chunk_cell, cell)
    np.testing.assert_array_equal(chunk_distance, distance)
    np.testing.assert_allclose(distance, np.sqrt(d2[np.arange(len(cell)), cell]))
    assert cell[0] == 0 and cell.dtype == np.int64 and distance.dtype == np.float64
    for bad_codebook, bad_feature in (
        (codebook.copy(), np.full((1, 6), np.nan)),
        (np.full((8, 6), np.nan), feature),
        (codebook, np.ones((1, 5))),
    ):
        with pytest.raises(ValueError):
            runtime.som_assign(bad_codebook, bad_feature)


def test_cap_weights() -> None:
    """Projection caps mass, preserves zeros and shares one free scaling."""
    weight = np.array([0.8, 0.1, 0.05, 0.025, 0.025, 0.0])
    projected, moved, n_capped = runtime.cap_weights(weight, 10, cap=3)
    assert projected.max() <= 0.3 * (1 + 1e-12)
    assert projected.sum() == pytest.approx(1.0)
    assert projected[-1] == 0 and moved > 0 and n_capped > 0
    free = (projected < 0.3 * (1 - 1e-12)) & (weight > 0)
    ratio = projected[free] / weight[free]
    np.testing.assert_allclose(ratio, np.full(len(ratio), ratio[0]))
    np.testing.assert_array_equal(runtime.cap_weights(np.ones(2), 10)[0], [0.5, 0.5])
    for bad in ([1.0, -1.0], [np.inf, 1.0], [np.nan, 1.0], [0.0, 0.0], [1.0, 0.0]):
        with pytest.raises(ValueError):
            runtime.cap_weights(np.asarray(bad), 10)


def test_systematic() -> None:
    """The fixed draw is reproducible with floor-or-ceiling row counts."""
    weight = np.arange(11, dtype=float)
    cell = np.arange(11) % 3
    for ordering in (None, cell):
        mult = runtime.systematic(weight, 70, 123, ordering)
        np.testing.assert_array_equal(
            mult, runtime.systematic(weight, 70, 123, ordering)
        )
        expected = 70 * weight / weight.sum()
        assert mult.sum() == 70 and mult[0] == 0
        assert np.all((mult == np.floor(expected)) | (mult == np.ceil(expected)))


def test_r1_multiplicity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Quality shares precede capping and unsupported cells receive no rows."""
    q = np.array([0.6, 0.0, 0.4])
    cell = np.array([0, 0, 1, 1])
    source = np.array([0, 1, 0, 1])
    captured = []
    original = runtime.cap_weights
    
    def capture(weight: np.ndarray, size: int, cap: int) -> tuple:
        captured.append(weight.copy())
        return original(weight, size, cap)
    
    monkeypatch.setattr(runtime, "cap_weights", capture)
    mult, diag = runtime.r1_multiplicity(q, cell, source, 4, 321)
    assert captured[0][1] == captured[0][0] * 0.5
    assert diag["unsupported_mass"] == pytest.approx(0.4)
    assert diag["unsupported_cells"] == 1
    assert np.all(mult[cell == 1] == 0)
    assert mult.sum() == 4 and mult.max() <= 5
    assert all(type(value) in (int, float) for value in diag.values())


@pytest.mark.parametrize("keys", [
    ("comparison", 1, "cardinal", "1yr", 0),
    ("r1", 20261031, "fit"),
    ("r1-shuffle", 20261031, "tune"),
])
def test_project_seed(keys: tuple) -> None:
    """The runtime uses the project's unchanged seed algorithm."""
    assert runtime.derive_seed(*keys) == derive_seed(*keys)


def test_r1_argument_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """R1 rejects mismatched maps before reading training columns."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    test = _catalog(500, 127)
    som = _som(test)
    with pytest.raises(ValueError):
        runtime.train({}, {}, 1, recipe="R1")
    with pytest.raises(ValueError):
        runtime.train({}, {}, 1, som=som)
    for key, value in (
        ("rows", 0), ("columns", 5), ("gridtype", "hexagonal"),
        ("maptype", "planar"), ("features", []), ("depth", "1yr"),
        ("limits", {}), ("codebook_sha256", "bad"),
        ("codebook", np.full((16, 6), np.nan)), ("codebook", {}),
    ):
        invalid = dict(som, **{key: value})
        with pytest.raises(ValueError):
            runtime.train({}, test, 1, recipe="R1", som=invalid)


def test_r1_training_and_portability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Both recipes share inner rows and R1 stores only portable globals."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    train = _catalog(2000, 131)
    redshift = np.random.default_rng(132).uniform(0.05, 2.3, 2000)
    train["redshift"] = redshift.copy()
    train["redshift"][::2] = np.nan
    train["redshift_manyband"] = redshift.copy()
    train["DESI_BGS"] = np.ones(2000, dtype=bool)
    test = _catalog(500, 133)
    som = _som(train)
    for seed in (20261031, None):
        r0 = runtime.train(train, test, 3, seed=seed)
        r1 = runtime.train(train, test, 3, recipe="R1", seed=seed, som=som)
        assert r0["rows"] == r1["rows"]
        assert r0["fzb"]["n_all"] == r1["fzb"]["n_all"]
        expected = runtime.derive_seed("inner", 3, "cardinal", "10yr", "specmany")
        assert r0["seed"] == r1["seed"] == (expected if seed is None else seed)
        for part in ("fit", "tune"):
            diag = r1["r1"][part]
            assert diag["size"] == r1["rows"][f"n_{part}"]
            assert diag["max_multiplicity"] <= 5
    destination = tmp_path / "model.pkl"
    runtime.save_model(destination, r1)
    restored = runtime.load_model(destination)
    np.testing.assert_array_equal(restored["som"]["codebook"], som["codebook"])
    assert restored["r1"] == r1["r1"]
    payload = destination.read_bytes()
    globals_seen = []
    
    class AuditUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> object:
            globals_seen.append((module, name))
            return super().find_class(module, name)
    
    AuditUnpickler(io.BytesIO(payload)).load()
    global_count = sum(
        opcode.name in ("GLOBAL", "STACK_GLOBAL")
        for opcode, _, _ in pickletools.genops(payload)
    )
    assert global_count == len(globals_seen)
    assert all(module.split(".")[0] not in {
        "pipeline", "tests", "flexcode", "sklearn", "xgboost"
    } for module, _ in globals_seen)


def _with_group(som: dict, group: np.ndarray, n_groups: int) -> dict:
    """Attach canonical grouping metadata without changing the supplied map."""
    group = np.asarray(group)
    return dict(
        som, group=group, n_groups=n_groups,
        group_sha256=hashlib.sha256(group.astype("<i8").tobytes("C")).hexdigest(),
    )


def test_r1_identity_grouping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Identity units preserve part diagnostics, boosters and predicted PDFs."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    train = _catalog(2000, 101)
    train["redshift"] = np.random.default_rng(102).uniform(0.05, 2.3, 2000)
    test = _catalog(500, 103)
    som = _som(train)
    grouped = _with_group(som, np.arange(16, dtype=np.int64), 16)
    ungrouped_model = runtime.train(
        train, test, 1, recipe="R1", seed=20261031, som=som
    )
    grouped_model = runtime.train(
        train, test, 1, recipe="R1", seed=20261031, som=grouped
    )
    assert grouped_model["r1"]["units"] == "groups"
    assert grouped_model["r1"]["n_units"] == 16
    for part in ("fit", "tune"):
        assert grouped_model["r1"][part] == ungrouped_model["r1"][part]
    digests = []
    for model in (ungrouped_model, grouped_model):
        pdfs = runtime.estimate(model, test)[0]
        digests.append({
            "boosters": hashlib.sha256(b"".join(model["fzb"]["boosters"])).hexdigest(),
            "pdfs": hashlib.sha256(
                np.asarray(pdfs, dtype="<f8").tobytes("C")
            ).hexdigest(),
        })
    assert digests[0] == digests[1]
    assert digests[0] == {name: R1_DIGEST[name] for name in ("boosters", "pdfs")}


def test_r1_coarse_group_occupancy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Target occupancy and unsupported-unit diagnostics use coarse groups."""
    test = _catalog(500, 141)
    group = np.repeat(np.arange(3, dtype=np.int32), [6, 5, 5])
    som = runtime._validate_som(_with_group(_som(test), group, 3), "10yr")
    assert som["group"].dtype == np.int64
    test_cell = runtime.som_assign(
        som["codebook"], runtime.features(test, "10yr")[0]
    )[0]
    expected_q = np.bincount(group[test_cell], minlength=3) / len(test_cell)
    matrix = np.repeat(som["codebook"][[0, 1]], 6, axis=0)
    subset = {"redshift": np.linspace(0.1, 0.8, len(matrix))}
    fit = np.arange(8)
    tune = np.arange(8, 12)
    captured = []
    original = runtime.r1_multiplicity
    
    def capture(
        q: np.ndarray, unit: np.ndarray, source: np.ndarray, size: int, seed: int,
    ) -> tuple:
        captured.append((q.copy(), unit.copy()))
        return original(q, unit, source, size, seed)
    
    monkeypatch.setattr(runtime, "r1_multiplicity", capture)
    _, _, diagnostics = runtime._r1_samples(
        som, matrix, subset, test, "10yr", fit, tune, 20261031
    )
    assert diagnostics["units"] == "groups" and diagnostics["n_units"] == 3
    assert len(captured) == 2
    for part, (q, unit) in zip(("fit", "tune"), captured, strict=True):
        np.testing.assert_array_equal(q, expected_q)
        np.testing.assert_array_equal(unit, np.zeros(len(unit), dtype=np.int64))
        assert diagnostics[part]["unsupported_cells"] == 2
        assert diagnostics[part]["unsupported_mass"] == pytest.approx(
            expected_q[1:].sum()
        )


def test_r1_group_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed group arrays or orphan grouping metadata fail before training."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    test = _catalog(500, 142)
    base = _som(test)
    group = np.repeat(np.arange(3, dtype=np.int64), [6, 5, 5])
    som = _with_group(base, group, 3)
    outside = group.copy()
    outside[-1] = 3
    negative = group.copy()
    negative[0] = -1
    invalid = [
        dict(som, group=group.reshape(4, 4)),
        dict(som, group=group.astype(np.float64)),
        dict(som, group=outside),
        dict(som, group=negative),
        dict(som, n_groups=4),
        dict(som, group_sha256="wrong"),
        dict(som, n_groups=True),
        dict(som, n_groups=0),
        dict(som, n_groups=17),
        dict(som, n_groups=np.int64(3)),
        {name: value for name, value in som.items() if name != "n_groups"},
        dict(base, n_groups=3),
        dict(base, group_sha256=som["group_sha256"]),
    ]
    for malformed in invalid:
        with pytest.raises(ValueError):
            runtime.train({}, test, 1, recipe="R1", som=malformed)


def test_r1_grouped_model_round_trip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A trained grouped model retains its map and predictions after loading."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    train = _catalog(2000, 143)
    train["redshift"] = np.random.default_rng(144).uniform(0.05, 2.3, 2000)
    test = _catalog(500, 145)
    group = np.repeat(np.arange(3, dtype=np.int32), [6, 5, 5])
    som = _with_group(_som(train), group, 3)
    model = runtime.train(train, test, 1, recipe="R1", seed=20261031, som=som)
    destination = tmp_path / "grouped.pkl"
    runtime.save_model(destination, model)
    restored = runtime.load_model(destination)
    np.testing.assert_array_equal(restored["som"]["group"], group)
    assert restored["som"]["group"].dtype == np.int64
    assert restored["som"]["group_sha256"] == som["group_sha256"]
    assert restored["r1"] == model["r1"]
    for actual, expected in zip(
        runtime.estimate(restored, test), runtime.estimate(model, test), strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
