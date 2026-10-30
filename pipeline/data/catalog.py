"""Read public catalogues without changing their row order or native dtypes."""

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import h5py
import numpy as np

from pipeline import paths, records
from pipeline.data import load_config
from pipeline.data.scenarios import Scenario, scenarios

LSST_BANDS = ("u", "g", "r", "i", "z", "y")
ROMAN_BANDS = ("Y", "J", "H")
SURVEYS = {"rubin": LSST_BANDS, "rubin_roman": LSST_BANDS + ROMAN_BANDS}
SURVEY_FLAGS = (
    "DEEP2_LSST",
    "DESI_BGS",
    "DESI_ELG_LOP",
    "DESI_LRG",
    "VVDSf02",
    "zCOSMOS",
    "COSMOS",
)
LABEL_COLUMNS = frozenset({"redshift", "redshift_manyband", *SURVEY_FLAGS})
N_TRAINING = 100000
N_TEST = 20000
N_TEST_KEYS = 21


def magnitude_column(band: str) -> str:
    """Return a band's public magnitude column name.

    Arguments
    ---------
    band
        Band letter; ``Y``, ``J`` and ``H`` are Roman and every other band is LSST.

    Returns
    -------
    str
        ``mag_<band>_roman`` or ``mag_<band>_lsst``.
    """
    survey = "roman" if band in ROMAN_BANDS else "lsst"
    return f"mag_{band}_{survey}"


def error_column(band: str) -> str:
    """Return a band's public magnitude-error column name.

    Arguments
    ---------
    band
        Band letter, as for ``magnitude_column``.

    Returns
    -------
    str
        The band's magnitude column name followed by ``_err``.
    """
    return magnitude_column(band) + "_err"


def photometry_columns() -> tuple[str, ...]:
    """Return the nine magnitude columns in ugrizyYJH order."""
    return tuple(magnitude_column(band) for band in LSST_BANDS + ROMAN_BANDS)


def read_catalog(
    path: Path, columns: Iterable[str] | None = None
) -> dict[str, np.ndarray]:
    """Read root datasets in file key order with native dtypes.

    Arguments
    ---------
    path
        Public or generated flat HDF5 catalogue.
    columns
        Requested columns, or ``None`` for every dataset.

    Returns
    -------
    dict[str, np.ndarray]
        Column arrays without reordering rows.

    Raises
    ------
    KeyError
        If a requested column is absent.
    """
    with h5py.File(path, "r") as stream:
        keys = list(stream.keys())
        if columns is not None:
            requested = set(columns)
            missing = requested.difference(keys)
            if missing:
                raise KeyError(f"missing catalogue columns {sorted(missing)!r}")
            keys = [key for key in keys if key in requested]
        return {key: stream[key][...] for key in keys}


def read_training(s: Scenario) -> dict[str, np.ndarray]:
    """Read one public training catalogue and validate its row counts.

    Arguments
    ---------
    s
        The public scenario to read.

    Returns
    -------
    dict[str, np.ndarray]
        Native training columns in file order.

    Raises
    ------
    ValueError
        If any column does not contain exactly 100000 rows.
    """
    catalog = read_catalog(s.public_path("training"))
    if not catalog or any(
        array.ndim != 1 or len(array) != N_TRAINING for array in catalog.values()
    ):
        raise ValueError(f"{s.key}: invalid training row count")
    return catalog


def read_test(s: Scenario) -> dict[str, np.ndarray]:
    """Read one unlabelled public test catalogue and validate its layout.

    Arguments
    ---------
    s
        The public scenario to read.

    Returns
    -------
    dict[str, np.ndarray]
        The 21 native unlabelled columns in file order.

    Raises
    ------
    RuntimeError
        If any label or survey-flag column is present.
    ValueError
        If the key count or any row count differs from the public layout.
    """
    path = s.public_path("test")
    with h5py.File(path, "r") as stream:
        forbidden = LABEL_COLUMNS.intersection(stream.keys())
        if forbidden:
            raise RuntimeError(f"{s.key}: labelled test columns {sorted(forbidden)!r}")
    catalog = read_catalog(path)
    if len(catalog) != N_TEST_KEYS or any(
        array.ndim != 1 or len(array) != N_TEST for array in catalog.values()
    ):
        raise ValueError(f"{s.key}: invalid test catalogue layout")
    return catalog


def write_catalog(path: Path, columns: Mapping[str, np.ndarray]) -> None:
    """Write a new flat catalogue using default HDF5 dataset options.

    Arguments
    ---------
    path
        New output file, whose parent directory already exists.
    columns
        Ordered mapping of dataset names to arrays.

    Raises
    ------
    FileExistsError
        If the output path already exists.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with h5py.File(path, "w") as stream:
        for name, array in columns.items():
            stream.create_dataset(name, data=array)


def unit_vectors(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Convert sky coordinates in degrees to float64 Cartesian unit vectors.

    Arguments
    ---------
    ra
        Right ascension in degrees.
    dec
        Declination in degrees.

    Returns
    -------
    np.ndarray
        An ``(N, 3)`` float64 array in input row order.
    """
    longitude = np.radians(np.asarray(ra, dtype=np.float64))
    latitude = np.radians(np.asarray(dec, dtype=np.float64))
    return np.column_stack(
        (
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        )
    )


def verify_snapshot(
    root: Path | None = None, *, checksums_sha256: str | None = None
) -> dict[str, str]:
    """Verify the snapshot manifest, exact public file set and file digests.

    Arguments
    ---------
    root
        Snapshot root, or ``paths.public()``.
    checksums_sha256
        Required manifest digest when provided.

    Returns
    -------
    dict[str, str]
        Public filenames mapped to verified SHA256 digests.

    Raises
    ------
    RuntimeError
        If a manifest or file is changed, missing or extra.
    """
    root = paths.public() if root is None else Path(root)
    manifest = root / load_config()["snapshot"]["checksums"]
    try:
        if (
            checksums_sha256 is not None
            and records.sha256_file(manifest) != checksums_sha256
        ):
            raise RuntimeError("snapshot manifest SHA256 mismatch")
        entries: dict[str, str] = {}
        for line in manifest.read_text().splitlines():
            fields = line.split()
            if len(fields) != 2 or re.fullmatch("[0-9a-f]{64}", fields[0]) is None:
                raise RuntimeError("invalid snapshot checksum line")
            digest, name = fields
            if name in entries:
                raise RuntimeError(f"duplicate snapshot manifest entry {name}")
            entries[name] = digest
        expected = {
            f"public/{s.file_name(split)}"
            for s in scenarios()
            for split in ("training", "test")
        }
        if set(entries) != expected:
            raise RuntimeError("snapshot manifest file set mismatch")
        actual = {
            f"public/{path.name}" for path in (root / "extracted" / "public").iterdir()
        }
        if actual != expected:
            raise RuntimeError("snapshot extracted file set mismatch")
        result = {}
        for name, expected_digest in entries.items():
            path = root / "extracted" / name
            if not path.is_file() or records.sha256_file(path) != expected_digest:
                raise RuntimeError(f"snapshot file SHA256 mismatch: {name}")
            result[path.name] = expected_digest
        return result
    except OSError as error:
        raise RuntimeError(f"cannot verify public snapshot: {error}") from error
