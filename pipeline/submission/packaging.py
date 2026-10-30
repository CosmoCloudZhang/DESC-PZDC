"""Build and verify immutable flat submission archives."""

import calendar
import gzip
import hashlib
import os
import re
import stat
import tarfile
import time
from pathlib import Path

TASKSETS = (1, 2, 3, 4)
SIMS = ("cardinal", "flagship")
SCENARIOS = ("1yr", "10yr")
VERSION_PATTERN = re.compile(r"[0-9]{8}-[0-9]{2}")
PORTAL_DIR = Path("/global/cfs/cdirs/lsst/www/yhzhang/DESC-PZDC")
PORTAL_URL = "https://portal.nersc.gov/cfs/lsst/yhzhang/DESC-PZDC"
_NAME_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")


def member_names() -> list[str]:
    """Return the 33 archive members in their fixed sorted order."""
    names = ["VERSION"]
    for task in TASKSETS:
        for simulation in SIMS:
            for scenario in SCENARIOS:
                prefix = f"pz_challenge_taskset_{task}_{simulation}"
                names.extend(
                    (
                        f"{prefix}_pz_estimate_{scenario}.hdf5",
                        f"{prefix}_pz_model_{scenario}.pkl",
                    )
                )
    return sorted(names)


def tarball_name(name: str, version: str) -> str:
    """Return the immutable tarball name for a validated entry identity.

    Arguments
    ---------
    name
        Entry name in lower-case snake_case.
    version
        Version of the form YYYYMMDD-NN.

    Returns
    -------
    str
        The bare tarball filename.

    Raises
    ------
    ValueError
        If the entry name or version pattern is invalid.
    """
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise ValueError("entry name must be lower-case snake_case")
    if (
        not isinstance(version, str)
        or VERSION_PATTERN.fullmatch(version) is None
    ):
        raise ValueError("version must have the form YYYYMMDD-NN")
    return f"{name}_v{version}.tgz"


def portal_url(name: str, version: str) -> str:
    """Return the public URL for one immutable tarball.

    Arguments
    ---------
    name
        Entry name in lower-case snake_case.
    version
        Version of the form YYYYMMDD-NN.

    Returns
    -------
    str
        The portal URL including the validated tarball filename.
    """
    return f"{PORTAL_URL}/{tarball_name(name, version)}"


def _sha256(path: Path) -> str:
    """Hash a regular file without loading it into memory.

    Arguments
    ---------
    path
        File to hash.

    Returns
    -------
    str
        The full hexadecimal SHA256 digest.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(
    staging: str | Path,
    destination: str | Path,
    name: str,
    version: str,
) -> tuple[Path, str]:
    """Write one deterministic flat tarball and its checksum sidecar.

    Arguments
    ---------
    staging
        Folder holding exactly the 33 required regular files.
    destination
        Existing destination folder for the immutable tarball.
    name
        Entry name in lower-case snake_case.
    version
        Version also held exactly by staging/VERSION.

    Returns
    -------
    tuple[Path, str]
        The new tarball path and its SHA256 digest.

    Raises
    ------
    ValueError
        If staging, VERSION or the entry identity is invalid.
    FileExistsError
        If the tarball or its checksum sidecar already exists.
    """
    filename = tarball_name(name, version)
    source = Path(staging)
    names = member_names()
    if set(os.listdir(source)) != set(names):
        raise ValueError("staging must contain exactly the 33 archive members")
    for member in names:
        if not stat.S_ISREG((source / member).lstat().st_mode):
            raise ValueError(f"archive member is not a regular file: {member}")
    if (source / "VERSION").read_bytes() != f"{version}\n".encode("utf-8"):
        raise ValueError("staging/VERSION does not hold the requested version")
    try:
        timestamp = calendar.timegm(time.strptime(version[:8], "%Y%m%d"))
    except ValueError as error:
        raise ValueError("version must start with a valid date") from error
    path = Path(destination) / filename
    checksum = path.with_name(path.name + ".sha256")
    if checksum.exists() or checksum.is_symlink():
        raise FileExistsError(checksum)
    
    # Normalize every member's metadata and the gzip header for reproducibility.
    with path.open("xb") as raw:
        with gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=timestamp
        ) as compressed:
            with tarfile.open(
                fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT
            ) as archive:
                for member in names:
                    source_file = source / member
                    metadata = tarfile.TarInfo(member)
                    metadata.size = source_file.stat().st_size
                    metadata.uid = metadata.gid = 0
                    metadata.uname = metadata.gname = ""
                    metadata.mode = 0o644
                    metadata.mtime = timestamp
                    with source_file.open("rb") as stream:
                        archive.addfile(metadata, stream)
    digest = _sha256(path)
    with checksum.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{digest}  {filename}\n")
    return path, digest


def verify(tarball: str | Path, staging: str | Path) -> None:
    """Verify the archive's ordered members and all staged file hashes.

    Arguments
    ---------
    tarball
        Archive to verify.
    staging
        Folder containing the source files.

    Raises
    ------
    ValueError
        If the archive is malformed or any member differs from staging.
    """
    source = Path(staging)
    try:
        with tarfile.open(tarball, "r:gz") as archive:
            members = archive.getmembers()
            if [member.name for member in members] != member_names():
                raise ValueError("archive member order or names differ")
            for member in members:
                if not member.isfile():
                    raise ValueError(f"archive member is not regular: {member.name}")
                with archive.extractfile(member) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != _sha256(source / member.name):
                    raise ValueError(f"archive member differs: {member.name}")
    except (OSError, tarfile.TarError) as error:
        raise ValueError(f"cannot verify archive: {error}") from error
