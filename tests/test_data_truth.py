"""Synthetic checks of validation selection and immutable product verification."""

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import paths, records
from pipeline.data import folds, truth
from pipeline.data.catalog import error_column, photometry_columns, write_catalog
from pipeline.data.scenarios import Scenario


def _synthetic_catalogs() -> tuple[
    dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray,
]:
    """Build six labelled rows and a native-dtype, 21-column test schema."""
    train = {
        name: np.arange(6, dtype=np.float64) + 20.0
        for name in photometry_columns()
    }
    for band in ("u", "g", "r", "i", "z", "y", "Y", "J", "H"):
        train[error_column(band)] = np.full(6, 0.1, dtype=np.float64)
    train["ra"] = np.arange(6, dtype=np.float32)
    train["dec"] = np.arange(6, dtype=np.float32) + 5.0
    train["object_id"] = np.full(6, 2**53, dtype=np.float64)
    train["mag_u_lsst"][0] = np.nan
    train["mag_u_lsst_err"][0] = np.nan
    test = {name: value[:3].copy() for name, value in sorted(train.items())}
    test["object_id"] = np.arange(3, dtype=np.int64)
    train["redshift"] = np.array(
        [0.2, np.nan, 0.7, 1.0, 0.8, np.inf], dtype=np.float32,
    )
    fold = np.array([1, 1, 0, 2, 1, 1], dtype=np.int8)
    return train, test, fold


def test_validation_catalogs_selection_and_schema() -> None:
    """Only finite-spec validation rows retain the test layout and row IDs."""
    train, test, fold = _synthetic_catalogs()
    inputs, reference = truth.validation_catalogs(train, test, fold)
    rows = np.array([0, 4], dtype=np.int64)
    assert len(test) == 21
    assert list(inputs) == list(test)
    assert list(reference) == [*test, "redshift", "training_row"]
    assert np.array_equal(inputs["object_id"], rows)
    assert np.array_equal(reference["training_row"], rows)
    assert inputs["object_id"].dtype == np.dtype("int64")
    assert reference["redshift"].dtype == np.dtype("float64")
    assert np.all(np.isfinite(reference["redshift"]))
    for name in test:
        assert inputs[name].dtype == test[name].dtype
        expected = rows if name == "object_id" else train[name][rows]
        assert np.array_equal(inputs[name], expected, equal_nan=True)
        assert np.array_equal(inputs[name], reference[name], equal_nan=True)


def test_validation_catalogs_refuses_dtype_or_fold_mismatch() -> None:
    """A dtype conversion or a misaligned fold cannot silently change inputs."""
    train, test, fold = _synthetic_catalogs()
    with pytest.raises(ValueError, match="aligned"):
        truth.validation_catalogs(train, test, fold[:-1])
    train["ra"] = train["ra"].astype(np.float64)
    with pytest.raises(ValueError, match="dtypes differ for ra"):
        truth.validation_catalogs(train, test, fold)


@pytest.fixture
def validation_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    """Write a complete one-scenario validation run using synthetic rows only."""
    monkeypatch.setenv("PZDC_OUTPUT", str(tmp_path / "output"))
    s = Scenario(3, "flagship", "1yr")
    train, test, fold = _synthetic_catalogs()
    monkeypatch.setattr(truth, "scenarios", lambda: [s])
    monkeypatch.setattr(truth, "read_training", lambda _: train)
    monkeypatch.setattr(truth, "read_test", lambda _: test)
    monkeypatch.setattr(
        truth, "load_config",
        lambda: {"folds": {"expected": {s.v1_name: {"n_valid_spec": 2}}}},
    )
    monkeypatch.setattr(folds, "verify", lambda _: [])
    result = folds.FoldResult(
        fold, np.arange(6), np.arange(6), np.zeros(6, dtype=bool), 1,
    )
    monkeypatch.setattr(folds, "read_fold_file", lambda _: result)
    run = "20261031-01"
    folder = paths.run_folder("data", "evaluation", run)
    (folder / "validation_input").mkdir(parents=True)
    (folder / "validation_truth").mkdir()
    inputs, reference = truth.validation_catalogs(train, test, fold)
    input_path = folder / "validation_input" / s.file_name("test")
    truth_path = folder / "validation_truth" / s.file_name("test")
    write_catalog(input_path, inputs)
    write_catalog(truth_path, reference)
    summary_path = folder / "summary.json"
    summary_path.write_text(json.dumps({
        s.key: {
            "n_rows": 2, "folds_run": run,
            "rows_sha256": folds.array_sha256(inputs["object_id"], "<i8"),
        },
    }))
    record_path = paths.run_folder("records", "evaluation", run) / "record.json"
    record_path.parent.mkdir(parents=True)
    record_path.write_text(json.dumps({
        "stage": "evaluation", "run": run, "git": "a" * 40,
        "outputs": {
            str(path.absolute()): records.sha256_file(path)
            for path in (input_path, truth_path, summary_path)
        },
        "extra": {"folds_run": run},
    }))
    return folder, record_path


def test_verify_accepts_nan_photometry(
    validation_run: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    """Verification accepts matching non-detections in inputs, truth and source."""
    assert validation_run[0].is_dir()
    assert truth.verify("20261031-01") == []
    assert truth.main(["--verify", "20261031-01"]) == 0
    assert capsys.readouterr().out.strip() == "PASS"


@pytest.mark.parametrize("damage", ["extra", "missing", "malformed", "dirty"])
def test_verify_reports_damaged_products(
    validation_run: tuple[Path, Path], damage: str,
) -> None:
    """Missing products, extra files and malformed or dirty records fail safely."""
    folder, record_path = validation_run
    if damage == "extra":
        (folder / "unexpected.txt").write_text("unexpected")
    elif damage == "missing":
        record = json.loads(record_path.read_text())
        record["outputs"] = {}
        record_path.write_text(json.dumps(record))
    elif damage == "malformed":
        record_path.write_text("[]")
    else:
        record = json.loads(record_path.read_text())
        record["git"] += "-dirty"
        record_path.write_text(json.dumps(record))
    assert truth.verify("20261031-01")


def test_verify_reports_wrong_source_rows(
    validation_run: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching file hashes cannot hide a source fold that lost validation rows."""
    result = folds.FoldResult(
        np.zeros(6, dtype=np.int8), np.arange(6), np.arange(6),
        np.zeros(6, dtype=bool), 1,
    )
    monkeypatch.setattr(folds, "read_fold_file", lambda _: result)
    failures = truth.verify("20261031-01")
    assert any("values differ" in failure for failure in failures)
    assert any("row hash differs" in failure for failure in failures)


def test_verify_missing_run_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing validation folder produces a failure list, not an exception."""
    monkeypatch.setenv("PZDC_OUTPUT", str(tmp_path / "absent"))
    assert truth.verify("20261031-01")
