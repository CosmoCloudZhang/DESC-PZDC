"""Synthetic acceptance cases for the estimate and harness gates."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from pipeline.submission import checks, runtime


def _estimate(tmp_path: Path, rows: int = 8) -> tuple[Path, Path]:
    """Write a synthetic catalogue and a normalised estimate."""
    test = tmp_path / "test.hdf5"
    estimate = tmp_path / "estimate.hdf5"
    object_id = np.arange(rows, dtype=np.int64)
    with h5py.File(test, "w") as stream:
        stream["object_id"] = object_id
    grid = np.linspace(*runtime.ZGRID)
    pdfs = np.exp(-((grid[None, :] - np.linspace(0.4, 2.6, rows)[:, None]) ** 2))
    runtime.write_estimate(estimate, pdfs, object_id)
    return estimate, test


def test_estimate_passes(tmp_path: Path) -> None:
    """Accept the sole runtime writer's layout and ordered identifiers."""
    estimate, test = _estimate(tmp_path)
    result = checks.check_estimate(estimate, test, expected_rows=8)
    assert result == {"flags": list(range(1, 8)), "problems": [], "ok": True}


@pytest.mark.parametrize("failure", ["missing_zmode", "permuted", "rows", "nan_mode"])
def test_estimate_malformed(tmp_path: Path, failure: str) -> None:
    """Collect failures without raising, including a validator false positive."""
    import qp
    
    estimate, test = _estimate(tmp_path)
    if failure == "missing_zmode":
        other = tmp_path / "missing.hdf5"
        ensemble = qp.Ensemble(qp.interp, data={
            "xvals": np.linspace(*runtime.ZGRID), "yvals": np.ones((8, 301)),
        })
        ensemble.set_ancil({"object_id": np.arange(8, dtype=np.int64)})
        ensemble.write_to(str(other))
        estimate = other
    elif failure == "permuted":
        with h5py.File(estimate, "r+") as stream:
            stream["ancil/object_id"][...] = np.arange(7, -1, -1, dtype=np.int64)
    elif failure == "nan_mode":
        with h5py.File(estimate, "r+") as stream:
            stream["ancil/zmode"][0, 0] = np.nan
    result = checks.check_estimate(
        estimate, test, expected_rows=9 if failure == "rows" else 8
    )
    assert result["ok"] is False
    assert result["problems"]
    if failure == "permuted":
        assert result["flags"] == list(range(1, 8))
        assert any("row order" in problem for problem in result["problems"])


@pytest.mark.parametrize("case", ["missing", "not_hdf5"])
def test_unreadable_estimate(tmp_path: Path, case: str) -> None:
    """Report unreadable files without leaking parser exceptions."""
    path = tmp_path / "broken.hdf5"
    if case == "not_hdf5":
        path.write_text("invalid")
    assert not checks.check_estimate(path, path)["ok"]
    assert not checks.check_pair(path, path)["ok"]


def test_pair_tolerance(tmp_path: Path) -> None:
    """Compare qp-read files, retaining exact IDs and the absolute tolerance."""
    import shutil
    
    estimate, _ = _estimate(tmp_path)
    other = tmp_path / "other.hdf5"
    shutil.copyfile(estimate, other)
    assert checks.check_pair(estimate, other) == {
        "ok": True, "bitwise": True, "problems": [],
    }
    with h5py.File(other, "r+") as stream:
        stream["data/yvals"][0, 150] += 1e-8
        stream["data/yvals"][0, 151] -= 1e-8
        stream["ancil/zmode"][0, 0] += 1e-8
    result = checks.check_pair(estimate, other)
    assert result["ok"] and not result["bitwise"]
    with h5py.File(other, "r+") as stream:
        stream["data/yvals"][0, 150] += 1e-3
        stream["data/yvals"][0, 151] -= 1e-3
    assert not checks.check_pair(estimate, other)["ok"]
    shutil.copyfile(estimate, other)
    with h5py.File(other, "r+") as stream:
        stream["ancil/object_id"][0] = 999
    assert not checks.check_pair(estimate, other)["ok"]


def _stats(tmp_path: Path, skip: bool = False) -> None:
    """Build all four statistics files in pytest's scratch directory."""
    import yaml
    
    for task in range(1, 5):
        stats = {}
        for simulation in ("cardinal", "flagship"):
            for depth in ("1yr", "10yr"):
                prefix = f"{simulation}_{depth}"
                stats[f"{prefix}_1"] = list(range(1, 8))
                if skip:
                    continue
                for subtask in (2, 3):
                    stats[f"{prefix}_{subtask}"] = list(range(1, 8))
                    stats[f"{prefix}_time_{subtask}"] = 0.5
        (tmp_path / f"stats_taskset{task}.yaml").write_text(yaml.safe_dump(stats))


@pytest.mark.parametrize("failure", ["none", "missing", "flags", "time", "skip"])
def test_statistics(tmp_path: Path, failure: str) -> None:
    """Require all harness keys while supporting the premade-only mode."""
    import yaml
    
    skip = failure == "skip"
    _stats(tmp_path, skip)
    path = tmp_path / "stats_taskset2.yaml"
    stats = yaml.safe_load(path.read_text())
    if failure == "missing":
        del stats["cardinal_1yr_2"]
    elif failure == "flags":
        stats["flagship_10yr_3"] = [1, 2]
    elif failure == "time":
        stats["cardinal_10yr_time_2"] = -1
    path.write_text(yaml.safe_dump(stats))
    result = checks.check_stats(tmp_path, skip_tasks_23=skip)
    assert result["ok"] == (failure in ("none", "skip"))
    if skip:
        assert not checks.check_stats(tmp_path)["ok"]
