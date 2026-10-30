"""Synthetic contracts for the portable runtime and exact RAIL equivalence."""

import ast
import copy
import os
import pickle
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from pipeline.submission import runtime


def _catalog(rows: int, seed: int, *, depth: str = "10yr") -> dict[str, np.ndarray]:
    """Build all 21 public test columns without reading a public catalogue."""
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
    """Write a synthetic flat catalogue into a pytest temporary directory."""
    with h5py.File(path, "w") as stream:
        for name, values in catalog.items():
            stream.create_dataset(name, data=values)


def test_runtime_module_contract() -> None:
    """The shipped source remains import-independent and safe to inline."""
    source = Path(runtime.__file__).read_bytes()
    assert source.isascii()
    assert source.endswith(b"\n") and not source.endswith(b"\n\n")
    tree = ast.parse(source)
    allowed = sys.stdlib_module_names | {
        "numpy", "h5py", "qp", "flexcode", "xgboost", "sklearn"
    }
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef))
                   for node in tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(item.name.split(".")[0] in allowed for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module.split(".")[0] in allowed
    forbidden = {
        "os", "Path", "pytest", "submit_utils", "SUBMISSION_NAME", "SUBMISSION_URL",
        "SUBMISSION_VERSION", "SUBMIT_DIR", "PUBLIC_AREA", "VERSION_FILE",
        "_staged_version", "setup_submit_area",
    }
    for task in range(1, 5):
        forbidden.update({
            f"run_taskset_{task}", f"run_taskset_{task}_estimation_only",
            f"run_taskset_{task}_training_and_estimation",
        })
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets
                         if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    assert not names & forbidden
    assert not any(name.startswith(("test", "Test", "pytest")) for name in names)
    assert runtime.Array == "numpy.ndarray"
    assert runtime.ONE_SIGMA_ERROR == 2.5 * np.log10(2.0)
    assert runtime.ZGRID == (0.0, 3.0, 301)


@pytest.mark.parametrize("keys, expected", [
    (("split", 1, "cardinal", "1yr"), 415292696),
    (("split", 4, "flagship", "10yr"), 1799025844),
    (("inner", 2, "cardinal", "10yr", "spec"), 769154421),
])
def test_derive_seed(keys: tuple, expected: int) -> None:
    """Seed derivation is stable across Python processes and platforms."""
    assert runtime.derive_seed(*keys) == expected


def test_fill_and_features() -> None:
    """Fill non-detections and faint values, then construct ordered colours."""
    mag = np.array([[np.nan, 27.0, 24.0], [20.0, 21.0, 22.0]])
    err = np.array([[0.01, 0.02, np.inf], [np.nan, 0.03, 0.04]])
    limits = np.array([25.0, 26.0, 25.0])
    filled, errors, limited = runtime.fill(mag, err, limits)
    np.testing.assert_array_equal(filled, [[25.0, 26.0, 24.0], [20.0, 21.0, 22.0]])
    np.testing.assert_array_equal(limited, [[True, True, False], [False, False, False]])
    np.testing.assert_array_equal(errors, [
        [runtime.ONE_SIGMA_ERROR] * 3, [runtime.ONE_SIGMA_ERROR, 0.03, 0.04]
    ])
    assert filled.dtype == errors.dtype == np.dtype("float64")
    catalog = {
        f"mag_{band}_lsst": np.array([20.0 + index])
        for index, band in enumerate(runtime.BANDS)
    }
    catalog.update({f"mag_{band}_lsst_err": np.array([0.01])
                    for band in runtime.BANDS})
    matrix, names = runtime.features(catalog, "10yr")
    np.testing.assert_array_equal(matrix, [[23.0, -1.0, -1.0, -1.0, -1.0, -1.0]])
    assert names == list(runtime.FEATURE_NAMES)
    catalog["mag_u_lsst"][0] = np.nan
    assert np.isfinite(runtime.features(catalog, "10yr")[0]).all()


def test_labels() -> None:
    """Many-band labels supplement missing spectra only within the range."""
    catalog = {
        "redshift": np.array([0.2, np.nan, np.nan, np.nan, np.nan]),
        "redshift_manyband": np.array([1.0, 1.2, -0.1, 2.36, np.nan]),
    }
    spec, keep = runtime.labels(catalog, "spec", 2.35)
    np.testing.assert_array_equal(keep, [True, False, False, False, False])
    np.testing.assert_array_equal(spec, [0.2, np.nan, np.nan, np.nan, np.nan])
    selected, keep = runtime.labels(catalog, "specmany", 2.35)
    np.testing.assert_array_equal(keep, [True, True, False, False, False])
    np.testing.assert_array_equal(selected, [0.2, 1.2, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(
        runtime.labels({"redshift": catalog["redshift"]}, "specmany", 2.35)[0], spec
    )
    with pytest.raises(ValueError):
        runtime.labels(catalog, "unknown", 2.35)


def test_duplicate_mask() -> None:
    """Float32 joins canonicalise NaN and signed zero without using IDs."""
    test = {name: np.array([1.234567], dtype=np.float32)
            for name in runtime.DUPLICATE_COLUMNS}
    test["dec"][:] = -0.0
    test["mag_u_lsst"][:] = np.nan
    train = {name: np.repeat(value.astype(np.float64), 3)
             for name, value in test.items()}
    train["dec"][:] = 0.0
    train["mag_g_lsst"][1] += 0.01
    train["ra"][2] += 0.01
    np.testing.assert_array_equal(runtime.duplicate_mask(train, test),
                                  [True, False, False])


def test_groups_and_grouped_split() -> None:
    """Connected IDs and positions stay together and retain first numbering."""
    catalog = {
        "object_id": np.array([10, 20, 10, 30, 40, 50, 60]),
        "ra": np.array([1.0, 2.0, 3.0, 3.0, 5.0, 2.0, 8.0]),
        "dec": np.zeros(7),
    }
    group = runtime.groups(catalog)
    np.testing.assert_array_equal(group, [0, 1, 0, 0, 2, 1, 3])
    assert group.dtype == np.dtype("int64")
    fit, tune = runtime.grouped_split(group, 0.75, 17)
    assert not set(group[fit]) & set(group[tune])
    np.testing.assert_array_equal(np.sort(np.concatenate([fit, tune])), np.arange(7))
    seed = 769154421
    fit, tune = runtime.grouped_split(np.arange(3000), 0.75, seed)
    permutation = np.random.default_rng(seed).permutation(3000)
    np.testing.assert_array_equal(fit, permutation[:2250])
    np.testing.assert_array_equal(tune, permutation[2250:])
    distinct = {"object_id": np.arange(7), "ra": np.arange(7), "dec": np.zeros(7)}
    np.testing.assert_array_equal(runtime.groups(distinct), np.arange(7))


@pytest.mark.parametrize("depth", ["1yr", "10yr"])
def test_inference(depth: str) -> None:
    """Inference uses only catalogue contents and the fixed reference window."""
    catalog = {
        "mag_i_lsst": np.full(60, 22.5),
        "mag_i_lsst_err": np.full(60, runtime.DEPTH_REFERENCE[depth]),
    }
    assert runtime.infer_depth(catalog) == depth
    catalog["mag_i_lsst_err"][:11] = np.nan
    with pytest.raises(ValueError):
        runtime.infer_depth(catalog)
    assert runtime.infer_simulation({
        "redshift": np.array([np.nan, 2.35])
    }) == "cardinal"
    assert runtime.infer_simulation({"redshift": np.array([2.3501])}) == "flagship"
    assert runtime.infer_simulation({"redshift": np.array([np.nan])}) == "unknown"
    assert runtime.infer_simulation({"redshift_manyband": np.zeros(1),
                                     "DESI_BGS": np.ones(1)}) == "cardinal"
    assert runtime.infer_simulation({"redshift_manyband": np.zeros(1)}) == "flagship"


def test_read_catalog_validation(tmp_path: Path) -> None:
    """Flat catalogue reading rejects groups and unequal column lengths."""
    path = tmp_path / "flat.hdf5"
    _write_catalog(path, {"a": np.arange(3), "b": np.arange(3)})
    np.testing.assert_array_equal(runtime.read_catalog(path)["a"], np.arange(3))
    with h5py.File(path, "a") as stream:
        stream.create_group("group")
    with pytest.raises(ValueError):
        runtime.read_catalog(path)
    other = tmp_path / "unequal.hdf5"
    _write_catalog(other, {"a": np.arange(3), "b": np.arange(2)})
    with pytest.raises(ValueError):
        runtime.read_catalog(other)


@pytest.mark.parametrize("kind", ["nan", "negative", "zero", "shape"])
def test_write_estimate_rejects_invalid(tmp_path: Path, kind: str) -> None:
    """Reject malformed densities before creating an estimate file."""
    pdfs = np.ones((2, 301))
    if kind == "nan":
        pdfs[0, 0] = np.nan
    elif kind == "negative":
        pdfs[0, 0] = -1.0
    elif kind == "zero":
        pdfs[0] = 0
    else:
        pdfs = pdfs[:, :-1]
    path = tmp_path / "invalid.hdf5"
    with pytest.raises(ValueError):
        runtime.write_estimate(path, pdfs, np.arange(2, dtype=np.int64))
    assert not path.exists()


def test_model_pickle_contract(tmp_path: Path) -> None:
    """Round trips need only NumPy and builtin globals and never overwrite."""
    model = {
        "format": runtime.MODEL_FORMAT,
        "format_version": runtime.MODEL_FORMAT_VERSION,
        "array": np.arange(4, dtype=np.int64),
        "raw": b"booster",
        "allowed": [bytearray(b"x"), complex(1, 2), frozenset({1}), {2}, slice(1)],
    }
    path = tmp_path / "model.pkl"
    runtime.save_model(path, model)
    loaded = runtime.load_model(path)
    np.testing.assert_array_equal(loaded["array"], model["array"])
    assert loaded["raw"] == model["raw"]
    assert loaded["allowed"] == model["allowed"]
    with pytest.raises(FileExistsError):
        runtime.save_model(path, model)
    foreign = tmp_path / "foreign.pkl"
    with foreign.open("wb") as stream:
        pickle.dump(Path("foreign"), stream, protocol=5)
    with pytest.raises(pickle.UnpicklingError):
        runtime.load_model(foreign)
    wrong = tmp_path / "wrong.pkl"
    runtime.save_model(wrong, {"format": "foreign", "format_version": 1})
    with pytest.raises(ValueError):
        runtime.load_model(wrong)
    program = """import importlib.util
import sys
spec = importlib.util.spec_from_file_location("portable_runtime", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.load_model(sys.argv[2])
assert model["array"].tolist() == [0, 1, 2, 3]
forbidden = {"flexcode", "xgboost", "sklearn", "qp", "rail", "pipeline"}
assert not forbidden & set(sys.modules)
print("numpy-only load passed")
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-s", "-P", "-c", program, runtime.__file__, str(path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True,
    )
    assert "numpy-only load passed" in result.stdout


@pytest.mark.parametrize("options, error", [
    ({"task": 0}, ValueError), ({"recipe": "R1"}, ValueError),
    ({"seed": True}, TypeError), ({"seed": 1.0}, TypeError),
    ({"entry": 1}, TypeError), ({"version": None}, TypeError),
])
def test_train_argument_validation(options: dict, error: type) -> None:
    """Reject unsupported recipe and metadata before inspecting catalogues."""
    arguments = {"task": 2, **options}
    with pytest.raises(error):
        runtime.train({}, {}, **arguments)


def test_exact_rail_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Portable training and UBJ prediction exactly reproduce the RAIL recipe."""
    from rail.estimation.algos.flexzboost import FlexZBoostInformer
    
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    seed = 769154421
    rng = np.random.default_rng(seed)
    magnitudes = rng.uniform(20.0, 26.0, (3000, 6))
    redshift = np.clip(
        0.3 + 0.25 * (magnitudes[:, 3] - 20)
        + 0.05 * (magnitudes[:, 0] - magnitudes[:, 1])
        + rng.normal(0, 0.08, 3000),
        0.01, 2.3,
    )
    table = {f"mag_{band}_lsst": magnitudes[:, index].copy()
             for index, band in enumerate(runtime.BANDS)}
    table.update({f"mag_{band}_lsst_err": np.full(3000, 0.03)
                  for band in runtime.BANDS})
    table["redshift"] = redshift
    assert np.isfinite(magnitudes).all() and (magnitudes < 30).all()
    matrix = np.column_stack([
        magnitudes[:, 3], magnitudes[:, :-1] - magnitudes[:, 1:]
    ])
    fit, tune = runtime.grouped_split(np.arange(3000), 0.75, seed)
    portable = runtime.fzb_train(
        matrix[fit], redshift[fit], matrix[tune], redshift[tune],
        matrix, redshift, runtime.FZB_CONFIG,
    )
    stage = FlexZBoostInformer.make_stage(
        name="runtime_rail_equivalence", output_mode="return", hdf5_groupname="",
        nondetect_val=np.nan,
        mag_limits={f"mag_{band}_lsst": 30.0 for band in runtime.BANDS},
        bands=[f"mag_{band}_lsst" for band in runtime.BANDS],
        err_bands=[f"mag_{band}_lsst_err" for band in runtime.BANDS],
        ref_band="mag_i_lsst", redshift_col="redshift", zmin=0.0, zmax=3.0,
        nzbins=301, trainfrac=0.75, seed=seed, bumpmin=0.02, bumpmax=0.35,
        nbump=20, sharpmin=0.7, sharpmax=2.1, nsharp=15, max_basis=35,
        basis_system="cosine",
        regression_params=copy.deepcopy(runtime.FZB_CONFIG["regression_params"]),
        retrain_full=True,
    )
    rail_model = stage.inform(table).data
    np.testing.assert_array_equal(portable["best_basis"], rail_model.best_basis)
    assert portable["bump_threshold"] == rail_model.bump_threshold
    assert portable["sharpen_alpha"] == rail_model.sharpen_alpha
    expected, _ = rail_model.predict(matrix, n_grid=301)
    grid = np.linspace(*runtime.ZGRID)
    expected = np.where(np.isfinite(expected), np.clip(expected, 0, None), 0)
    norm = np.trapezoid(expected, grid, axis=1)
    empty = ~(norm > 0)
    expected[empty] = 1.0
    norm[empty] = np.trapezoid(expected[empty], grid, axis=1)
    expected = expected / norm[:, None]
    np.testing.assert_array_equal(runtime.fzb_predict(portable, matrix), expected)


def test_harness_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whole-file training excludes test duplicates and reproduces a saved model."""
    from pz_data_challenge.submit_utils import check_pz_submission_file
    
    from pipeline.submission.checks import check_estimate, check_pair
    
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    test = _catalog(600, 11)
    train = _catalog(2000, 12)
    train["object_id"] = np.arange(2000, dtype=np.float64)
    copies = 4
    for name in runtime.DUPLICATE_COLUMNS:
        train[name][:copies] = test[name][:copies]
    train["redshift"] = np.linspace(0.05, 2.2, 2000)
    train_file, test_file = tmp_path / "train.hdf5", tmp_path / "test.hdf5"
    _write_catalog(train_file, train)
    _write_catalog(test_file, test)
    output3 = tmp_path / "output3.hdf5"
    model = runtime.run_training_and_estimation(2, train_file, test_file, output3)
    assert check_pz_submission_file(str(output3), str(test_file)) == list(range(1, 8))
    checked = check_estimate(output3, test_file, expected_rows=600)
    assert checked["ok"], checked["problems"]
    assert model["rows"]["n_duplicate"] == copies
    assert model["seed"] == runtime.derive_seed(
        "inner", 2, model["simulation"], model["depth"], runtime.LABEL_POLICY[2]
    )
    assert model["entry"] == model["version"] == ""
    saved = tmp_path / "trained.pkl"
    runtime.save_model(saved, model)
    loaded = runtime.load_model(saved)
    assert loaded["rows"] == model["rows"]
    assert loaded["fzb"]["boosters"] == model["fzb"]["boosters"]
    output2 = tmp_path / "output2.hdf5"
    runtime.run_estimation_only(saved, test_file, output2)
    pair = check_pair(output3, output2)
    assert pair["ok"], pair["problems"]
    built = runtime.train(
        train, test, 2, entry="som_augmentation", version="20261031-01"
    )
    assert built["entry"] == "som_augmentation"
    assert built["version"] == "20261031-01"
    assert built["seed"] == model["seed"]
    with pytest.raises(TypeError):
        runtime.estimate(model, {**test, "object_id": test["object_id"].astype(float)})
