"""Synthetic checks of the shared provenance record and its immutable files."""

import datetime
import hashlib
import importlib
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import paths, records
from pipeline.data import folds


@pytest.fixture
def record_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Build five synthetic lock files without reading the live environment."""
    code = tmp_path / "code"
    environment = code / "environments" / "railconda"
    environment.mkdir(parents=True)
    for name in ("z.lock", "b.lock", "a.lock", "e.lock", "c.lock"):
        (environment / name).write_text(name)
    (environment / "directory").mkdir()
    output = tmp_path / "products"
    monkeypatch.setenv("PZDC_CODE", str(code))
    monkeypatch.setenv("PZDC_OUTPUT", str(output))
    
    def describe(path: Path) -> str:
        assert path == code
        return "a" * 40
    
    monkeypatch.setattr(records, "git_describe", describe)
    return code, output


def test_record_schema_and_hashes(
    record_tree: tuple[Path, Path], tmp_path: Path,
) -> None:
    """The schema order, file hashes and five lock hashes are exact."""
    code, output = record_tree
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    product = tmp_path / "product.txt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    product.write_bytes(b"product")
    alias = tmp_path / "input-link.txt"
    alias.symlink_to(first)
    target = records.write_record(
        "folds", "20261031-01", command=("python", "-m", "example"),
        config={"path": Path("synthetic")}, seeds={"split": 42},
        inputs=(alias, second), outputs=(product,), extra={"passed": True},
    )
    text = target.read_text()
    record = json.loads(text)
    assert target == output / "records" / "folds" / "20261031-01" / "record.json"
    assert text.endswith("\n")
    assert list(record) == [
        "stage", "run", "command", "config", "seeds", "git", "started", "finished",
        "host", "python", "inputs", "outputs", "environment", "extra",
    ]
    assert record["stage"] == "folds"
    assert record["run"] == "20261031-01"
    assert record["command"] == ["python", "-m", "example"]
    assert record["config"] == {"path": "synthetic"}
    assert record["seeds"] == {"split": 42}
    assert record["git"] == "a" * 40
    assert record["started"] == records.STARTED.isoformat(timespec="seconds")
    finished = datetime.datetime.fromisoformat(record["finished"])
    assert finished.utcoffset() == datetime.timedelta(0)
    assert record["host"] == socket.gethostname()
    assert record["python"] == sys.version
    assert record["inputs"] == {
        str(alias.absolute()): hashlib.sha256(b"first").hexdigest(),
        str(second.absolute()): hashlib.sha256(b"second").hexdigest(),
    }
    assert list(record["inputs"]) == [str(alias.absolute()), str(second.absolute())]
    assert str(first.absolute()) not in record["inputs"]
    assert record["outputs"] == {
        str(product.absolute()): hashlib.sha256(b"product").hexdigest(),
    }
    names = ("a.lock", "b.lock", "c.lock", "e.lock", "z.lock")
    assert record["environment"] == {
        f"environments/railconda/{name}": hashlib.sha256(name.encode()).hexdigest()
        for name in names
    }
    assert list(record["environment"]) == [
        f"environments/railconda/{name}" for name in names
    ]
    assert record["environment"] == records.environment_hashes(code)
    assert record["extra"] == {"passed": True}


def test_record_is_immutable(record_tree: tuple[Path, Path]) -> None:
    """A second write fails and leaves the original record unchanged."""
    arguments = {
        "command": [], "config": {}, "seeds": {}, "inputs": [], "outputs": [],
    }
    target = records.write_record("folds", "20261031-01", **arguments)
    original = target.read_bytes()
    assert json.loads(original)["extra"] == {}
    with pytest.raises(FileExistsError):
        records.write_record("folds", "20261031-01", **arguments)
    assert target.read_bytes() == original


@pytest.mark.parametrize("missing_kind", ["inputs", "outputs"])
def test_missing_file_writes_nothing(
    record_tree: tuple[Path, Path], tmp_path: Path, missing_kind: str,
) -> None:
    """A missing input or output fails before any output folder is created."""
    _, output = record_tree
    arguments = {"inputs": [], "outputs": []}
    arguments[missing_kind] = [tmp_path / "absent.txt"]
    with pytest.raises(FileNotFoundError):
        records.write_record(
            "folds", "20261031-01", command=[], config={}, seeds={}, **arguments,
        )
    assert not output.exists()


def test_sha256_file_chunks(tmp_path: Path) -> None:
    """Large files produce the digest across the 1 MiB chunk boundary."""
    payload = b"x" * (1024 * 1024) + b"tail"
    target = tmp_path / "large.bin"
    target.write_bytes(payload)
    assert records.sha256_file(target) == hashlib.sha256(payload).hexdigest()


def test_git_describe_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A Git command failure is exposed as a clear RuntimeError."""
    def fail(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(128, "git")
    
    monkeypatch.setattr(records.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="cannot describe Git checkout"):
        records.git_describe(tmp_path)


@pytest.mark.parametrize(("module_name", "arguments"), [
    ("pipeline.data.folds", ["--run", "20261031-01"]),
    (
        "pipeline.data.truth",
        ["--folds-run", "20261031-01", "--run", "20261031-01"],
    ),
])
def test_dirty_cli_writes_nothing(
    module_name: str,
    arguments: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both writers refuse dirty source before reading public data or writing."""
    module = importlib.import_module(module_name)
    output = tmp_path / "products"
    monkeypatch.setenv("PZDC_OUTPUT", str(output))
    
    def dirty(code: Path) -> str:
        return "synthetic-dirty"
    
    def forbidden_public() -> Path:
        raise AssertionError("dirty CLI must not inspect the public snapshot")
    
    def verified_folds(run: str) -> list[str]:
        return []
    
    # Pass the fold gate, so only the dirty-tree gate can refuse the truth run
    monkeypatch.setattr(records, "git_describe", dirty)
    monkeypatch.setattr(paths, "public", forbidden_public)
    monkeypatch.setattr(folds, "verify", verified_folds)
    assert module.main(arguments) == 1
    assert "dirty source checkout" in capsys.readouterr().err
    assert not output.exists()
