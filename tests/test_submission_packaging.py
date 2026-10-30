"""Synthetic tests of the immutable flat submission archive."""

import gzip
import hashlib
import tarfile
from pathlib import Path

import pytest

from pipeline.submission import packaging

NAME = "som_augmentation"
VERSION = "20261031-01"
MTIME = 1793404800


def _staging(root: Path, omit: str = "") -> Path:
    """Build a dummy staging folder entirely inside pytest's temporary path."""
    root.mkdir(parents=True)
    for name in packaging.member_names():
        if name != omit:
            data = f"{VERSION}\n" if name == "VERSION" else f"dummy {name}\n"
            (root / name).write_text(data, encoding="utf-8")
    return root


def test_names_and_url() -> None:
    """The archive exposes exactly the 16 estimate/model pairs and VERSION."""
    expected = ["VERSION"]
    for task in (1, 2, 3, 4):
        for simulation in ("cardinal", "flagship"):
            for depth in ("1yr", "10yr"):
                stem = f"pz_challenge_taskset_{task}_{simulation}"
                expected.extend(
                    [
                        f"{stem}_pz_estimate_{depth}.hdf5",
                        f"{stem}_pz_model_{depth}.pkl",
                    ]
                )
    assert packaging.member_names() == sorted(expected)
    assert len(set(packaging.member_names())) == 33
    assert packaging.member_names()[0] == "VERSION"
    assert packaging.tarball_name(NAME, VERSION) == (
        "som_augmentation_v20261031-01.tgz"
    )
    assert packaging.portal_url(NAME, VERSION) == (
        "https://portal.nersc.gov/cfs/lsst/yhzhang/DESC-PZDC/"
        "som_augmentation_v20261031-01.tgz"
    )
    assert packaging.PORTAL_DIR == Path(
        "/global/cfs/cdirs/lsst/www/yhzhang/DESC-PZDC"
    )


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("BadName", VERSION),
        ("som__augmentation", VERSION),
        ("som_augmentation_", VERSION),
        ("../som_augmentation", VERSION),
        (NAME, "20261031"),
        (NAME, "20261031-1"),
        (NAME, "20261031-01-extra"),
    ],
)
def test_invalid_identity(name: str, version: str) -> None:
    """Malformed identities cannot escape into archive filenames."""
    with pytest.raises(ValueError):
        packaging.tarball_name(name, version)


@pytest.mark.parametrize("problem", ["missing", "extra", "directory", "symlink"])
def test_pack_refuses_wrong_members(tmp_path: Path, problem: str) -> None:
    """Packing rejects extra, absent and nonregular members before writing."""
    member = packaging.member_names()[1]
    source = _staging(
        tmp_path / "staging", omit=member if problem != "extra" else ""
    )
    destination = tmp_path / "destination"
    destination.mkdir()
    if problem == "extra":
        (source / "extra.txt").write_text("extra", encoding="utf-8")
    elif problem == "directory":
        (source / member).mkdir()
    elif problem == "symlink":
        (source / member).symlink_to(source / "VERSION")
    with pytest.raises(ValueError):
        packaging.pack(source, destination, NAME, VERSION)
    assert list(destination.iterdir()) == []


@pytest.mark.parametrize("content", ["20261031-02\n", "20261031-01", "20261031-01\n\n"])
def test_pack_refuses_wrong_version(tmp_path: Path, content: str) -> None:
    """VERSION must contain the requested version and exactly one newline."""
    source = _staging(tmp_path / "staging")
    (source / "VERSION").write_text(content, encoding="utf-8")
    destination = tmp_path / "destination"
    destination.mkdir()
    with pytest.raises(ValueError):
        packaging.pack(source, destination, NAME, VERSION)
    assert list(destination.iterdir()) == []


def test_pack_metadata_hash_and_refusal(tmp_path: Path) -> None:
    """Tar members, gzip headers and sidecars have the prescribed metadata."""
    source = _staging(tmp_path / "staging")
    destination = tmp_path / "destination"
    destination.mkdir()
    tarball, digest = packaging.pack(source, destination, NAME, VERSION)
    assert digest == hashlib.sha256(tarball.read_bytes()).hexdigest()
    checksum = tarball.with_name(tarball.name + ".sha256")
    assert checksum.read_text(encoding="utf-8") == f"{digest}  {tarball.name}\n"
    header = tarball.read_bytes()[:10]
    assert header[:3] == b"\x1f\x8b\x08"
    assert header[3] == 0
    assert int.from_bytes(header[4:8], "little") == MTIME
    with gzip.open(tarball, "rb") as stream:
        assert stream.read(1)
    with tarfile.open(tarball, "r:gz") as archive:
        members = archive.getmembers()
        assert [member.name for member in members] == packaging.member_names()
        for member in members:
            assert member.isfile()
            assert "/" not in member.name
            assert member.uid == member.gid == 0
            assert member.uname == member.gname == ""
            assert member.mode == 0o644
            assert member.mtime == MTIME
    packaging.verify(tarball, source)
    with pytest.raises(FileExistsError):
        packaging.pack(source, destination, NAME, VERSION)


def test_pack_is_reproducible(tmp_path: Path) -> None:
    """Changing output folders does not change tarball bytes or their digest."""
    source = _staging(tmp_path / "staging")
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    path_a, digest_a = packaging.pack(source, first, NAME, VERSION)
    path_b, digest_b = packaging.pack(source, second, NAME, VERSION)
    assert digest_a == digest_b
    assert path_a.read_bytes() == path_b.read_bytes()


def test_verify_detects_staging_change(tmp_path: Path) -> None:
    """Every archive member is compared with the corresponding staged file."""
    source = _staging(tmp_path / "staging")
    destination = tmp_path / "destination"
    destination.mkdir()
    tarball, _ = packaging.pack(source, destination, NAME, VERSION)
    packaging.verify(tarball, source)
    (source / packaging.member_names()[1]).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        packaging.verify(tarball, source)
