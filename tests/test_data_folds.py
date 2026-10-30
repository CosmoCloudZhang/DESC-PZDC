"""Synthetic fold reproduction, grouping and immutable-product checks."""

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from pipeline import records
from pipeline.data import folds
from pipeline.data.catalog import photometry_columns
from pipeline.data.scenarios import Scenario, derive_seed

PRODUCT_CHANGES = {
    "fold_hash": ("taskset_1_cardinal_1yr.hdf5", "changed"),
    "summary_hash": ("summary.json", "changed"),
    "bad_checks": ("checks.json", "{"),
    "false_checks": ("checks.json", '{"passed": false, "exact_equivalence": false}'),
}


def _catalog(n: int) -> dict[str, np.ndarray]:
    """Build synthetic labelled photometry with paired objects and positions."""
    group = np.arange(n) // 2
    catalog = {
        "ra": group.astype(np.float64) * 0.01,
        "dec": np.zeros(n),
        "object_id": group.astype(np.float64),
        "redshift": np.full(n, 0.5),
    }
    for index, name in enumerate(photometry_columns()):
        catalog[name] = 20 + group * 0.01 + index * 0.1
    return catalog


def test_reference_groups_join_ids_and_close_positions() -> None:
    """IDs and a sub-milliarcsecond positional pair each connect rows."""
    train = {
        "ra": np.array([0.0, 1.0, 2.0, 2.0 + 0.0005 / 3600, 3.0]),
        "dec": np.zeros(5), "object_id": np.array([7, 7, 8, 9, 10]),
    }
    assert np.array_equal(folds.groups(train), [0, 0, 1, 1, 2])


def test_exact_groups_follow_id_then_position_chain() -> None:
    """Exact repeats propagate across both ID and positional connections."""
    train = {
        "ra": np.array([0.0, 1.0, 1.0, 2.0, 3.0]),
        "dec": np.zeros(5), "object_id": np.array([7, 7, 8, 9, 10]),
    }
    reference = folds.groups(train)
    assert np.array_equal(reference, [0, 0, 0, 1, 2])
    assert np.array_equal(folds.groups_exact(train), reference)


def test_duplicate_join_handles_nan_and_signed_zero() -> None:
    """Equal positions and float32 photometry exclude rows; changed mags do not."""
    train = _catalog(6)
    train["ra"] = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    train["mag_u_lsst"][0] = np.nan
    train["mag_g_lsst"][0] = -0.0
    test = {name: value[[0, 1, 2]].copy() for name, value in train.items()}
    test["mag_g_lsst"][0] = 0.0
    test["mag_r_lsst"][1] += 1
    # A distinct NaN payload must become the same exact-key bits
    test["mag_u_lsst"][0] = np.array([0x7FF8000000000123], dtype="<u8").view("<f8")[0]
    expected = np.array([True, False, True, False, False, False])
    assert np.array_equal(folds.duplicate_mask(train, test), expected)
    assert np.array_equal(folds.duplicate_mask_exact(train, test), expected)
    key = folds.exact_key(train)
    assert key.dtype == np.dtype("<u4")
    assert key.shape == (6, 11)
    assert key[0, 3] == 0


def test_assign_group_fractions_exclusions_and_seed() -> None:
    """Folds preserve groups, use fixed seeds and stay within one group per cut."""
    train = _catalog(1000)
    test = {name: value[:1] for name, value in train.items()}
    scenario = Scenario(1, "cardinal", "1yr")
    result = folds.assign(train, test, scenario)
    assert result.seed == derive_seed("split", 1, "cardinal", "1yr")
    assert result.fold.dtype == np.int8
    assert result.group.dtype == np.int64
    assert result.stratum.dtype == np.int64
    assert result.leak.dtype == np.bool_
    assert np.array_equal(np.flatnonzero(result.leak), [0, 1])
    assert np.all(result.fold[result.leak] == -1)
    for group in np.unique(result.group):
        assert len(np.unique(result.fold[result.group == group])) == 1
    for stratum in np.unique(result.stratum):
        rows = result.stratum == stratum
        maximum_group = int(np.bincount(result.group[rows]).max())
        for name, fraction in folds.FRACTIONS.items():
            count = np.sum(result.fold[rows] == folds.FOLDS[name])
            assert abs(count - fraction * np.sum(rows)) <= maximum_group
    assert np.array_equal(folds.groups_exact(train), result.group)
    assert np.array_equal(folds.duplicate_mask_exact(train, test), result.leak)


def test_fold_file_round_trip_and_summary_order(tmp_path: Path) -> None:
    """Default HDF5 options preserve the arrays, seed and fixed metadata."""
    train = _catalog(100)
    test = {name: value[:1] for name, value in train.items()}
    result = folds.assign(train, test, Scenario(1, "cardinal", "1yr"))
    path = tmp_path / "fold.hdf5"
    folds.write_fold_file(path, result)
    loaded = folds.read_fold_file(path)
    for name in ("fold", "group", "stratum", "leak"):
        assert np.array_equal(getattr(loaded, name), getattr(result, name))
    assert loaded.seed == result.seed
    with h5py.File(path, "r") as file:
        assert set(file) == {"fold", "group", "stratum", "leak"}
        assert file.attrs["folds"] == json.dumps(folds.FOLDS)
        assert file.attrs["fractions"] == json.dumps(folds.FRACTIONS)
        assert all(file[name].compression is None for name in file)
    with pytest.raises(FileExistsError):
        folds.write_fold_file(path, result)
    summary = folds.summary_entry(result, train, "cardinal")
    expected = ["seed", "n_rows", "n_leak", "n_groups", "n_multi_row_groups"]
    for name in folds.FOLDS:
        expected.extend([f"n_{name}", f"n_{name}_spec", f"n_{name}_manyband"])
    assert list(summary) == expected
    assert all(type(value) is int for value in summary.values())
    assert summary["n_rows"] == 100
    assert summary["n_excluded"] == summary["n_leak"] == 2


def _verification_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build a one-scenario stand-in for a complete immutable fold run."""
    monkeypatch.setenv("PZDC_OUTPUT", str(tmp_path))
    s = Scenario(1, "cardinal", "1yr")
    folder = tmp_path / "data" / "folds" / "20261031-01"
    folder.mkdir(parents=True)
    data = folder / f"{s.key}.hdf5"
    result = folds.FoldResult(
        np.array([0, 1, 2], dtype=np.int8), np.arange(3, dtype=np.int64),
        np.zeros(3, dtype=np.int64), np.zeros(3, dtype=bool), 42,
    )
    folds.write_fold_file(data, result)
    summary = folder / "summary.json"
    summary.write_text("{}")
    checks = folder / "checks.json"
    checks.write_text(json.dumps({"passed": True, "exact_equivalence": True}))
    config = {"folds": {
        "expected": {s.v1_name: {"file_sha256": records.sha256_file(data)}},
        "summary_sha256": records.sha256_file(summary),
    }}
    
    def scenario_list() -> list[Scenario]:
        return [s]
    
    def configuration() -> dict[str, Any]:
        return config
    
    monkeypatch.setattr(folds, "scenarios", scenario_list)
    monkeypatch.setattr(folds, "load_config", configuration)
    record_path = tmp_path / "records" / "folds" / "20261031-01" / "record.json"
    record_path.parent.mkdir(parents=True)
    record = {
        "git": "clean-synthetic-source",
        "outputs": {
            str(path.absolute()): records.sha256_file(path)
            for path in folder.iterdir()
        },
    }
    record_path.write_text(json.dumps(record))
    return folder, record_path, record


def _rehash_record(folder: Path, record_path: Path, record: dict[str, Any]) -> None:
    """Record the files' current hashes, so the record-hash check cannot fail."""
    record["outputs"] = {
        str(path.absolute()): records.sha256_file(path) for path in folder.iterdir()
    }
    record_path.write_text(json.dumps(record))


def test_verify_passes_and_missing_run_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verification passes a complete synthetic run and reports missing runs."""
    _verification_tree(tmp_path, monkeypatch)
    assert folds.verify("20261031-01") == []
    assert folds.verify("20261031-02")


@pytest.mark.parametrize("mutation", [
    "extra_file", "fold_hash", "summary_hash", "bad_checks", "false_checks",
    "dirty_record", "bad_record", "wrong_record_paths", "wrong_record_hashes",
])
def test_verify_reports_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    """Changed products or malformed provenance are returned as failures."""
    folder, record_path, record = _verification_tree(tmp_path, monkeypatch)
    if mutation == "extra_file":
        (folder / "unexpected.txt").write_text("unexpected")
    elif mutation in PRODUCT_CHANGES:
        name, text = PRODUCT_CHANGES[mutation]
        (folder / name).write_text(text)
    elif mutation == "dirty_record":
        record["git"] += "-dirty"
        record_path.write_text(json.dumps(record))
    elif mutation == "bad_record":
        record_path.write_text("{")
    elif mutation == "wrong_record_paths":
        record["outputs"]["/never/read/this/path"] = "invalid"
        record_path.write_text(json.dumps(record))
    else:
        record["outputs"] = {name: "invalid" for name in record["outputs"]}
        record_path.write_text(json.dumps(record))
    assert folds.verify("20261031-01")


@pytest.mark.parametrize(("mutation", "message"), [
    ("fold_hash", "hash mismatch: taskset_1_cardinal_1yr.hdf5"),
    ("summary_hash", "hash mismatch: summary.json"),
    ("bad_checks", "cannot verify checks.json: "),
    ("false_checks", "checks.json does not report complete exact reproduction"),
])
def test_verify_isolates_each_product_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, message: str,
) -> None:
    """A changed product fails only its own check once the record is re-hashed."""
    folder, record_path, record = _verification_tree(tmp_path, monkeypatch)
    name, text = PRODUCT_CHANGES[mutation]
    (folder / name).write_text(text)
    _rehash_record(folder, record_path, record)
    failures = folds.verify("20261031-01")
    assert len(failures) == 1
    assert failures[0].startswith(message)
