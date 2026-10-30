"""Check catalogue I/O and snapshot guards using synthetic files only."""

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest

from pipeline import records
from pipeline.data import catalog
from pipeline.data.scenarios import Scenario, scenarios


def test_catalog_round_trip(tmp_path: Path) -> None:
    """Dataset values, dtypes and file order survive default-layout writes."""
    path = tmp_path / "catalog.hdf5"
    columns = {
        "ra": np.array([1.0, 2.0], dtype=np.float32),
        "object_id": np.array([2**53, 2**53 + 2], dtype=np.int64),
        "mag_i_lsst": np.array([23.0, np.nan], dtype=np.float64),
    }
    catalog.write_catalog(path, columns)
    with h5py.File(path, "r") as stream:
        keys = list(stream.keys())
        assert not stream.attrs
        assert all(stream[name].compression is None for name in stream)
    result = catalog.read_catalog(path)
    assert list(result) == keys
    for name in columns:
        assert result[name].dtype == columns[name].dtype
        np.testing.assert_array_equal(result[name], columns[name])
    selected = catalog.read_catalog(path, ["ra", "mag_i_lsst"])
    assert list(selected) == [key for key in keys if key in ("ra", "mag_i_lsst")]
    with pytest.raises(KeyError):
        catalog.read_catalog(path, ["absent"])
    with pytest.raises(FileExistsError):
        catalog.write_catalog(path, columns)


def test_training_and_test_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Training dimensions and unlabelled test layouts are validated."""
    monkeypatch.setenv("PZDC_PUBLIC", str(tmp_path))
    monkeypatch.setattr(catalog, "N_TRAINING", 3)
    monkeypatch.setattr(catalog, "N_TEST", 2)
    s = Scenario(1, "flagship", "1yr")
    folder = tmp_path / "extracted" / "public"
    folder.mkdir(parents=True)
    train = s.public_path("training")
    test = s.public_path("test")
    catalog.write_catalog(train, {"redshift": np.ones(3)})
    assert len(catalog.read_training(s)["redshift"]) == 3
    with h5py.File(train, "a") as stream:
        stream.create_dataset("wrong_length", data=np.ones(2))
    with pytest.raises(ValueError):
        catalog.read_training(s)
    values = {
        **{name: np.ones(2) for name in catalog.photometry_columns()},
        **{
            catalog.error_column(band): np.ones(2)
            for band in catalog.LSST_BANDS + catalog.ROMAN_BANDS
        },
        "ra": np.ones(2, dtype=np.float32),
        "dec": np.zeros(2, dtype=np.float32),
        "object_id": np.arange(2, dtype=np.int64),
    }
    assert len(values) == 21
    catalog.write_catalog(test, values)
    assert catalog.read_test(s)["ra"].dtype == np.float32
    with h5py.File(test, "a") as stream:
        stream.create_dataset("redshift", data=np.ones(2))
    with pytest.raises(RuntimeError, match="labelled test"):
        catalog.read_test(s)
    other = Scenario(2, "flagship", "1yr")
    catalog.write_catalog(other.public_path("test"), {"ra": np.ones(2)})
    with pytest.raises(ValueError):
        catalog.read_test(other)


def test_band_columns_and_unit_vectors() -> None:
    """Band names follow ugrizyYJH order and positions promote to float64."""
    assert catalog.photometry_columns() == tuple(
        f"mag_{band}_{'roman' if band in 'YJH' else 'lsst'}"
        for band in "ugrizyYJH"
    )
    assert catalog.error_column("Y") == "mag_Y_roman_err"
    vectors = catalog.unit_vectors(
        np.array([0, 90, 0], dtype=np.float32),
        np.array([0, 0, 90], dtype=np.float32),
    )
    assert vectors.dtype == np.float64
    np.testing.assert_allclose(vectors, np.eye(3), atol=1e-15)


def snapshot_tree(
    tmp_path: Path, *, omit_first: bool = False
) -> tuple[Path, str, Path]:
    """Build a tiny, complete checksum tree without opening public data."""
    root = tmp_path / "snapshot"
    public = root / "extracted" / "public"
    provenance = root / "PROVENANCE"
    public.mkdir(parents=True)
    provenance.mkdir()
    lines = []
    first = None
    for s in scenarios():
        for split in ("training", "test"):
            path = public / s.file_name(split)
            payload = (s.key + split).encode()
            is_first = first is None
            first = path if is_first else first
            if not (omit_first and is_first):
                path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            lines.append(f"{digest}  public/{path.name}")
    manifest = provenance / "SHA256_EXTRACTED.txt"
    manifest.write_text("\n".join(lines) + "\n")
    assert first is not None
    return root, records.sha256_file(manifest), first


def test_snapshot_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The exact 32-file tree and matching provenance digest pass."""
    root, digest, _ = snapshot_tree(tmp_path)
    monkeypatch.setenv("PZDC_PUBLIC", str(root))
    result = catalog.verify_snapshot(checksums_sha256=digest)
    assert len(result) == 32
    assert all(len(value) == 64 for value in result.values())
    with pytest.raises(RuntimeError, match="manifest SHA256"):
        catalog.verify_snapshot(root, checksums_sha256="0" * 64)


@pytest.mark.parametrize("change", ["changed", "missing", "extra", "manifest_extra"])
def test_snapshot_changed_files(tmp_path: Path, change: str) -> None:
    """Changed, missing and extra files or manifest entries all fail."""
    root, _, first = snapshot_tree(tmp_path, omit_first=change == "missing")
    if change == "changed":
        first.write_bytes(b"changed synthetic file")
    elif change == "extra":
        (first.parent / "extra.hdf5").write_bytes(b"extra")
    elif change == "manifest_extra":
        with (root / "PROVENANCE" / "SHA256_EXTRACTED.txt").open("a") as stream:
            stream.write("0" * 64 + "  public/extra.hdf5\n")
    with pytest.raises(RuntimeError):
        catalog.verify_snapshot(root)
