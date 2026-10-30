"""Synthetic contracts for unchanged R0 outputs and the R1 additions."""

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest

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
