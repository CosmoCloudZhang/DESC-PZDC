"""Checks that the run-time environment follows documents/COMPUTING.md."""

import importlib
import importlib.metadata as metadata
import os
import sys
from pathlib import Path

import pytest


def test_python_and_rail_versions() -> None:
    """The environment is RAILConda: Python 3.13+, RAIL 2.x and the Cray builds."""
    assert sys.version_info >= (3, 13)
    assert int(metadata.version("pz-rail-base").split(".")[0]) >= 2
    assert metadata.version("mpi4py") == "4.1.2"
    assert metadata.version("h5py") == "3.16.0"
    assert os.path.realpath(sys.prefix) == os.path.realpath(os.environ["RAILENV"])


def test_run_time_rules() -> None:
    """ENV.sh set the run-time rules, and Python honours the environment."""
    assert sys.flags.ignore_environment == 0, "never run with python -I or -E"
    assert os.environ.get("MPICH_GPU_SUPPORT_ENABLED") == "0"
    assert os.environ.get("HDF5_USE_FILE_LOCKING") == "FALSE"
    assert os.environ.get("PYTHONNOUSERSITE") == "1"
    library_path = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    assert any(item.startswith("/opt/cray/libfabric/") for item in library_path)
    first = os.environ.get("PATH", "").split(":")[0]
    assert first == os.path.join(os.environ["RAILENV"], "bin")


def test_write_boundary() -> None:
    """Caches and temporary files stay inside the project folder; no bytecode files."""
    root = os.environ["PZDC_ROOT"].rstrip("/") + "/"
    names = (
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "PIP_CACHE_DIR",
        "ASTROPY_CACHE_DIR",
        "NUMBA_CACHE_DIR",
        "TMPDIR",
        "PZDC_LOGS",
    )
    for name in names:
        assert os.environ.get(name, "").startswith(root), name
    assert sys.dont_write_bytecode


def test_pipeline_from_this_checkout() -> None:
    """The package and ENV.sh come from the checkout that holds these tests."""
    import pipeline
    
    checkout = Path(__file__).resolve().parent.parent
    assert Path(pipeline.__file__).resolve().parent.parent == checkout
    assert Path(os.environ["PZDC_CODE"]).resolve() == checkout


def test_parallel_hdf5_without_mpi_init() -> None:
    """h5py has MPI support, and serial imports do not initialise MPI."""
    import h5py
    
    assert h5py.get_config().mpi
    if os.environ.get("MPI4PY_RC_INITIALIZE") != "0":
        pytest.skip("MPI4PY_RC_INITIALIZE is not 0 (an MPI step)")
    from mpi4py import MPI
    
    assert not MPI.Is_initialized()


def test_rail_packages_import() -> None:
    """Every installed RAIL package imports; import_and_attach_all hides failures."""
    from rail.core import RailEnv
    
    for package in sorted(RailEnv.list_rail_packages()):
        importlib.import_module(package)
    import rail.stages
    
    rail.stages.import_and_attach_all(silent=True)
    assert hasattr(rail.stages, "SOMocluInformer")


def test_run_folder_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run folders follow $PZDC_OUTPUT/<kind>/<stage>/<YYYYMMDD-NN>."""
    from pipeline import paths
    
    monkeypatch.setenv("PZDC_OUTPUT", "/tmp/pzdc-output")
    folder = paths.run_folder("records", "som_training", "20261031-01")
    assert folder == Path("/tmp/pzdc-output/records/som_training/20261031-01")
    invalid = [
        ("models", "som_training", "20261031-01"),
        ("records", "SOM", "20261031-01"),
        ("records", "_som", "20261031-01"),
        ("records", "som__training", "20261031-01"),
        ("records", "som_training", "2026-10-31"),
        ("records", "som_training", "20261399-01"),
        ("records", "som_training", "2026103²-01"),
    ]
    for kind, stage, run in invalid:
        with pytest.raises(ValueError):
            paths.run_folder(kind, stage, run)
