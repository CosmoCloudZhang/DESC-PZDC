"""Verify runtime conventions and record the fixed four-CPU harness timing."""

import argparse
import datetime
import hashlib
import importlib
import json
import math
import os
import resource
import socket
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pipeline import paths
from pipeline.submission import runtime

STARTED = datetime.datetime.now(datetime.UTC)
EXPECTED_METADATA = {
    "task": 2, "simulation": "cardinal", "depth": "10yr", "recipe": "R0",
    "label_policy": "spec", "redshift_max": 2.35, "seed": 769154421,
}
EXPECTED_TIMING_ROWS = {
    "n_input": 100000, "n_labelled": 100000, "n_duplicate": 108,
    "n_train": 99892, "n_fit": 74919, "n_tune": 24973, "n_groups": 99892,
}
RECORD_KEYS = (
    "stage", "run", "command", "config", "seeds", "git", "started", "finished",
    "host", "python", "inputs", "outputs", "environment", "extra",
)

CHECKSUM_SHA256 = "d94dac14344eeb46bc1bba777ee02363bd57b6130bc555d880264ba6b78617b4"
DISTINCT_GROUP_SHA256 = "baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e"
EXPECTED_DEPTH_REFERENCE = {"1yr": 0.043827, "10yr": 0.016916}
ROMAN_LIMITS = (28.236741632575836, 28.136516609946366, 28.14070087427884)
EXPECTED_COUNTS = {'taskset_1_cardinal_1yr': (593,
                            '0d635b8cda9ef741d12b890df82b03419ba560d74d60f5cc4e57476709649626',
                            100000,
                            0,
                            99407,
                            None),
 'taskset_1_cardinal_10yr': (635,
                             'b1e10e11d65a01e7bb034b41e60ab708c557403c8c26259ed8baf36c8e5bace0',
                             100000,
                             0,
                             99365,
                             None),
 'taskset_1_flagship_1yr': (587,
                            '702f93b8e2e126bd3c461312a1ca34faee1be247bb348e9dcce0e89c84510511',
                            99589,
                            411,
                            99413,
                            None),
 'taskset_1_flagship_10yr': (557,
                             'bc34e591ba717d6eafd8f641317ac0886c5f02dd4552357fb120616df870e069',
                             99563,
                             436,
                             99443,
                             None),
 'taskset_2_cardinal_1yr': (113,
                            '3eba86c0f9996a82324a4d1569a9bc8b80dcfb15ecf9d65f0e2fe87d0a83c057',
                            100000,
                            0,
                            99887,
                            None),
 'taskset_2_cardinal_10yr': (108,
                             'eab1377c3308659f93e4e21fa6cca0a42601756fcff3133bec7c421fb2bdeb8a',
                             100000,
                             0,
                             99892,
                             None),
 'taskset_2_flagship_1yr': (93,
                            'c26612bf590c04689fd4646bc2649d2333e3adc22e459993666c6fb37ab5b327',
                            99656,
                            343,
                            99907,
                            None),
 'taskset_2_flagship_10yr': (83,
                             '6ac0e28dbb3f8a214e22ba9194160ca3895c06c903818faeca9710455c3a7b0e',
                             99689,
                             309,
                             99917,
                             None),
 'taskset_3_cardinal_1yr': (124,
                            'aa18641f435f9ba965742f2e4af559f38b4f58d6b5539eec44aa2a523ec2c437',
                            100000,
                            0,
                            99564,
                            (64796, 34768)),
 'taskset_3_cardinal_10yr': (100,
                             'd834371c0c90aa8551e54ff9835a6f68ca800370abefb2225f26e5981b6de643',
                             100000,
                             0,
                             99588,
                             (63336, 36252)),
 'taskset_3_flagship_1yr': (102,
                            'cdfcef9a678f1e2ea415cd4e3108d7b67f3ee0ce0a43586a223b316699c3a568',
                            96872,
                            2915,
                            99557,
                            (47414, 52143)),
 'taskset_3_flagship_10yr': (88,
                             'bde968fe3464322f26501c782de90a821b6614053f5dc5599c30bae2dd189ce6',
                             96845,
                             2952,
                             99539,
                             (45505, 54034)),
 'taskset_4_cardinal_1yr': (133,
                            '66f1427be5b5a194567961af9c4bf9bcee69372197c44a9301a13b7950092804',
                            100000,
                            0,
                            99597,
                            (66103, 33494)),
 'taskset_4_cardinal_10yr': (124,
                             'cfe9107019f29d5d4c676e4d2f3a1a598315bd2e274ed455274fb9f04c745721',
                             100000,
                             0,
                             99596,
                             (64578, 35018)),
 'taskset_4_flagship_1yr': (81,
                            'bfdfe7f2ad76c89e57ed800ce64e4b51a1cb3eb4413961eece7bb5e5d20944f2',
                            100000,
                            0,
                            99588,
                            (46819, 52769)),
 'taskset_4_flagship_10yr': (84,
                             'df45bda5db54f97f59961e51c2ba3201ac02daf7f82b6e83836f2095d5e5cb27',
                             100000,
                             0,
                             99549,
                             (45662, 53887))}
EXPECTED_FEATURES = {('taskset_1_cardinal_1yr', 'rubin'): ('101c03bd90893034',
                                       '520da9777f4f3e80',
                                       [18036, 395, 0, 0, 0, 2],
                                       '6ff540c479fdb9e6'),
 ('taskset_1_cardinal_10yr', 'rubin'): ('60f6018836aca9d2',
                                        'b497b528f1709210',
                                        [6561, 2, 0, 0, 0, 0],
                                        '74e7e555ceb82632'),
 ('taskset_1_flagship_1yr', 'rubin'): ('c03b9a77fd79e1db',
                                       '123f88af62cabc5b',
                                       [9773, 117, 0, 0, 0, 2],
                                       'feb159b6d7d31864'),
 ('taskset_1_flagship_10yr', 'rubin'): ('d52fcb0af946df4f',
                                        '39b640c345592124',
                                        [3125, 0, 0, 0, 0, 0],
                                        'cb10025f3331d8d8'),
 ('taskset_2_cardinal_1yr', 'rubin'): ('7ddfee2645c8d32d',
                                       '3f65f3fc15e01e60',
                                       [18202, 585, 1, 0, 4, 433],
                                       'd3499a09c345a44d'),
 ('taskset_2_cardinal_10yr', 'rubin'): ('da3186442a3f5c5f',
                                        'd967c1383158f293',
                                        [6176, 46, 0, 0, 0, 0],
                                        '3c42a4b1ebd7e8e3'),
 ('taskset_2_flagship_1yr', 'rubin'): ('48d1e2bc99bf4da7',
                                       'fb614395a5305a6c',
                                       [9678, 246, 0, 0, 1, 500],
                                       'fa31261e143673a7'),
 ('taskset_2_flagship_10yr', 'rubin'): ('af5f58f54c501b38',
                                        '58327fdd117a073c',
                                        [2960, 6, 0, 0, 0, 0],
                                        'e038e044e491566d'),
 ('taskset_3_cardinal_1yr', 'rubin'): ('8d569be437936741',
                                       'ab5cf23a52d2b5b1',
                                       [30081, 5137, 1443, 0, 2827, 8414],
                                       '9ca0b0a06397de68'),
 ('taskset_3_cardinal_10yr', 'rubin'): ('31b6e9f76292b212',
                                        'cc9296ed3e052fe6',
                                        [17740, 639, 11, 0, 4, 647],
                                        '890e4588cd43ced4'),
 ('taskset_3_flagship_1yr', 'rubin'): ('8301edee9f459895',
                                       '858b32938c08e339',
                                       [27577, 3645, 1155, 0, 5449, 14452],
                                       '8aae965f710089c9'),
 ('taskset_3_flagship_10yr', 'rubin'): ('822552eabd8762b5',
                                        'e2948ccf4dd20719',
                                        [10862, 261, 1, 0, 4, 1393],
                                        'd675165aeb0c0002'),
 ('taskset_4_cardinal_1yr', 'rubin'): ('891c3f11c6f1e5a2',
                                       '9ae8d84bc3c2ccae',
                                       [29137, 4106, 982, 0, 2926, 7765],
                                       '921c1b622d00eee8'),
 ('taskset_4_cardinal_10yr', 'rubin'): ('0fa35e655d8633b6',
                                        '57088964048232e4',
                                        [16154, 492, 19, 0, 1, 573],
                                        'b76c9e0a15a0684d'),
 ('taskset_4_flagship_1yr', 'rubin'): ('67dfb12f2e7f47d5',
                                       'e26e5e319dc04a29',
                                       [25808, 2550, 665, 0, 5822, 14273],
                                       '8432dc56ba96c665'),
 ('taskset_4_flagship_10yr', 'rubin'): ('dac187d16a51b67b',
                                        '879643f56ab5fa54',
                                        [9399, 185, 0, 0, 2, 1353],
                                        '2021e2f9fbbfc029'),
 ('taskset_2_flagship_10yr', 'rubin_roman'): ('078b641ab8b67f90',
                                              'f5e353b7639a5176',
                                              [2960, 6, 0, 0, 0, 0, 0, 0, 0],
                                              None),
 ('taskset_3_flagship_10yr', 'rubin_roman'): ('cf8e5c47ca49bbce',
                                              'e2aad64727ba88eb',
                                              [10862,
                                               261,
                                               1,
                                               0,
                                               4,
                                               1393,
                                               0,
                                               0,
                                               0],
                                              None)}


def _sha256(path: Path) -> str:
    """Hash a file in bounded chunks.

    Arguments
    ---------
    path
        File whose bytes are hashed.

    Returns
    -------
    str
        SHA256 hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _checksum_manifest() -> tuple[Path, dict[str, str]]:
    """Read the immutable public manifest after verifying its pinned checksum.

    Returns
    -------
    tuple[Path, dict[str, str]]
        Manifest path and relative filenames mapped to their digests.

    Raises
    ------
    ValueError
        If the manifest checksum differs from the card's pin.
    """
    manifest = paths.public() / "PROVENANCE" / "SHA256_EXTRACTED.txt"
    _equal("manifest checksum", _sha256(manifest), CHECKSUM_SHA256)
    checksums = {}
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        checksums[relative] = digest
    return manifest, checksums


def _catalog_path(task: int, simulation: str, kind: str, depth: str) -> Path:
    """Locate one explicitly named public catalogue.

    Arguments
    ---------
    task, simulation, kind, depth
        Task number, simulation, training/test kind and survey depth.

    Returns
    -------
    Path
        The public snapshot's flat HDF5 catalogue.
    """
    name = f"pz_challenge_taskset_{task}_{simulation}_{kind}_{depth}.hdf5"
    return paths.public() / "extracted" / "public" / name


def _checked_catalog(path: Path, checksums: dict[str, str]) -> dict:
    """Verify a public file's checksum before reading its columns.

    Arguments
    ---------
    path
        Public training or test catalogue.
    checksums
        The already verified manifest's checksums.

    Returns
    -------
    dict
        Catalogue columns from the shipped runtime reader.

    Raises
    ------
    ValueError
        If the catalogue's checksum differs from the manifest.
    """
    _equal(str(path), _sha256(path), checksums[f"public/{path.name}"])
    return runtime.read_catalog(path)


def _equal(label: str, actual: object, expected: object) -> None:
    """Raise on a disagreement with an immutable card value.

    Arguments
    ---------
    label
        Name of the checked quantity.
    actual, expected
        Observed and pinned values.

    Raises
    ------
    ValueError
        If the values differ.
    """
    if actual != expected:
        raise ValueError(f"{label}: {actual!r} != expected {expected!r}")


def _window_median(test: dict) -> float:
    """Measure finite i-band errors in the fixed bright magnitude window.

    Arguments
    ---------
    test
        Test catalogue columns.

    Returns
    -------
    float
        Median error among qualifying rows.

    Raises
    ------
    ValueError
        If fewer than the required number of finite rows qualify.
    """
    import numpy as np
    
    mag = np.asarray(test["mag_i_lsst"], dtype=np.float64)
    err = np.asarray(test["mag_i_lsst_err"], dtype=np.float64)
    selected = ((mag > runtime.DEPTH_WINDOW[0])
                & (mag < runtime.DEPTH_WINDOW[1]) & np.isfinite(err))
    if np.count_nonzero(selected) < runtime.DEPTH_MIN_ROWS:
        raise ValueError("too few finite rows in the depth window")
    return float(np.median(err[selected]))


def _scenarios() -> list[tuple[int, str, str]]:
    """Return all sixteen task/simulation/depth combinations in card order."""
    return [(task, simulation, depth) for task in (1, 2, 3, 4)
            for simulation in ("cardinal", "flagship") for depth in ("1yr", "10yr")]


def _depth() -> int:
    """Print every window median and the rounded depth references.

    Returns
    -------
    int
        Zero after all medians and references match the fixed card ranges.

    Raises
    ------
    ValueError
        If a checksum, reference or per-file range differs.
    """
    import numpy as np
    
    _, checksums = _checksum_manifest()
    medians = {"1yr": [], "10yr": []}
    for task, simulation, depth in _scenarios():
        path = _catalog_path(task, simulation, "test", depth)
        median = _window_median(_checked_catalog(path, checksums))
        low, high = (0.0420, 0.0445) if depth == "1yr" else (0.0165, 0.0178)
        if not low <= median <= high:
            raise ValueError(f"{path.name}: median {median} outside [{low}, {high}]")
        medians[depth].append(median)
        print(json.dumps({"file": path.name, "median": median}), flush=True)
    references = {depth: round(float(np.median(values)), 6)
                  for depth, values in medians.items()}
    _equal("depth references", references, EXPECTED_DEPTH_REFERENCE)
    print(json.dumps({"DEPTH_REFERENCE": references}), flush=True)
    return 0


def _array_sha256(array: object, dtype: str) -> str:
    """Hash contiguous canonical array bytes.

    Arguments
    ---------
    array
        Values to hash.
    dtype
        Explicit canonical dtype, including byte order.

    Returns
    -------
    str
        Full SHA256 digest.
    """
    import numpy as np
    
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def _feature_check(train: dict, test: dict, scenario: str, depth: str,
                   survey: str = "rubin") -> dict:
    """Check filled feature and uncertainty bytes against one card row.

    Arguments
    ---------
    train, test
        Verified public catalogue columns.
    scenario, depth, survey
        Pinned scenario key, depth and band selection.

    Returns
    -------
    dict
        Observed hashes and limited-row counts for the JSON report.

    Raises
    ------
    ValueError
        If a feature, uncertainty or mask count differs from its pin.
    """
    import numpy as np
    
    bands = tuple(runtime.BANDS) + (("Y", "J", "H") if survey == "rubin_roman" else ())
    names = [f"mag_{band}_{'lsst' if index < 6 else 'roman'}"
             for index, band in enumerate(bands)]
    mag = np.column_stack([np.asarray(train[name], dtype=np.float64) for name in names])
    err = np.column_stack([np.asarray(train[name + "_err"], dtype=np.float64)
                           for name in names])
    limits = [runtime.LIMITS_M1[depth][band] for band in runtime.BANDS]
    if survey == "rubin_roman":
        limits += list(ROMAN_LIMITS)
    mag, err, limited = runtime.fill(mag, err, np.asarray(limits, dtype=np.float64))
    features = np.column_stack([mag[:, 3], mag[:, :-1] - mag[:, 1:]])
    errors = np.column_stack([err[:, 3], np.sqrt(err[:, :-1] ** 2 + err[:, 1:] ** 2)])
    actual = (_array_sha256(features, "<f8")[:16], _array_sha256(errors, "<f8")[:16],
              limited.sum(0).tolist(), None)
    if survey == "rubin":
        runtime_features, _ = runtime.features(train, depth)
        _equal(f"{scenario} runtime features", _array_sha256(runtime_features, "<f8"),
               _array_sha256(features, "<f8"))
        test_features, _ = runtime.features(test, depth)
        actual = (*actual[:3], _array_sha256(test_features, "<f8")[:16])
    _equal(f"{scenario} {survey} features", actual, EXPECTED_FEATURES[(scenario, survey)])
    return {"survey": survey, "F": actual[0], "E": actual[1],
            "limited": actual[2], "test_F": actual[3]}


def _data() -> int:
    """Check all pinned public data conventions without training or scoring.

    Returns
    -------
    int
        Zero after all sixteen scenarios and eighteen feature rows pass.

    Raises
    ------
    ValueError
        On the first checksum, classification or fixed-data mismatch.
    """
    import numpy as np
    
    _, checksums = _checksum_manifest()
    _equal("committed depth references", runtime.DEPTH_REFERENCE, EXPECTED_DEPTH_REFERENCE)
    for task, simulation, depth in _scenarios():
        scenario = f"taskset_{task}_{simulation}_{depth}"
        train = _checked_catalog(_catalog_path(task, simulation, "training", depth), checksums)
        test = _checked_catalog(_catalog_path(task, simulation, "test", depth), checksums)
        _equal(f"{scenario} test column count", len(test), 21)
        _equal(f"{scenario} depth", runtime.infer_depth(test), depth)
        _equal(f"{scenario} simulation", runtime.infer_simulation(train), simulation)
        if task in (3, 4):
            redshifts = np.asarray(train["redshift"], dtype=np.float64)
            finite = redshifts[np.isfinite(redshifts)]
            maximum_rule = ("flagship" if finite.max() > runtime.REDSHIFT_MAX["cardinal"]
                            else "cardinal")
            _equal(f"{scenario} redshift-maximum rule", maximum_rule, simulation)
        median = _window_median(test)
        own = runtime.DEPTH_REFERENCE[depth]
        other = runtime.DEPTH_REFERENCE["10yr" if depth == "1yr" else "1yr"]
        if not abs(math.log(median / own)) < 0.1:
            raise ValueError(f"{scenario}: own-depth log distance >= 0.1")
        if not abs(math.log(median / other)) > 0.8:
            raise ValueError(f"{scenario}: other-depth log distance <= 0.8")
        duplicate = runtime.duplicate_mask(train, test)
        group = runtime.groups(train)
        _, sizes = np.unique(group, return_counts=True)
        _, keep = runtime.labels(train, runtime.LABEL_POLICY[task],
                                 runtime.REDSHIFT_MAX[simulation])
        actual = (int(duplicate.sum()), _array_sha256(duplicate, "|u1"), len(sizes),
                  int(np.count_nonzero(sizes > 1)), int((keep & ~duplicate).sum()))
        expected = EXPECTED_COUNTS[scenario]
        _equal(f"{scenario} duplicate/group/label counts", actual, expected[:5])
        if expected[3] == 0:
            _equal(f"{scenario} distinct groups", _array_sha256(group, "<i8"),
                   DISTINCT_GROUP_SHA256)
        if expected[5] is not None:
            spec = np.isfinite(np.asarray(train["redshift"], dtype=np.float64))
            detail = (int((spec & ~duplicate).sum()),
                      int((keep & ~spec & ~duplicate).sum()))
            _equal(f"{scenario} spectroscopic and many-band counts", detail, expected[5])
        feature_rows = [_feature_check(train, test, scenario, depth)]
        if (scenario, "rubin_roman") in EXPECTED_FEATURES:
            feature_rows.append(_feature_check(train, test, scenario, depth, "rubin_roman"))
        print(json.dumps({"scenario": scenario, "ok": True, "duplicates": actual[0],
                          "duplicate_sha256": actual[1], "groups": actual[2],
                          "multi_row_groups": actual[3], "labelled": actual[4],
                          "features": feature_rows}), flush=True)
    return 0



def _git_describe() -> str:
    """Return this worktree's full source description including dirty state.

    Returns
    -------
    str
        The full Git description with an optional dirty suffix.

    Raises
    ------
    RuntimeError
        If Git cannot describe the source checkout.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(paths.code()), "describe", "--always", "--dirty",
             "--abbrev=40"], check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("cannot describe source checkout") from error
    return result.stdout.strip()


def _write_record(
    stage: str,
    run: str,
    *,
    command: Sequence[str],
    config: Mapping[str, Any],
    seeds: Mapping[str, int],
    inputs: Iterable[Path],
    outputs: Iterable[Path],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write immutable provenance using the project's exact shared schema.

    Arguments
    ---------
    stage, run
        Stage and run identifiers for the record folder.
    command
        Original process arguments, normally list(sys.orig_argv).
    config, seeds
        The fixed runtime configuration and seeds actually used.
    inputs, outputs
        Files hashed and recorded in the supplied order.
    extra
        Additional run details, excluding model tuning losses.

    Returns
    -------
    Path
        Newly created record.json.

    Raises
    ------
    FileNotFoundError
        If any input or output is missing, before writing anything.
    FileExistsError
        If this run already has a record.
    RuntimeError
        If the checkout cannot be described by Git.
    """
    # Hash every required file before writing any record or folder.
    input_hashes = {str(Path(p).absolute()): _sha256(Path(p)) for p in inputs}
    output_hashes = {str(Path(p).absolute()): _sha256(Path(p)) for p in outputs}
    folder = paths.code() / "environments" / "railconda"
    environment = {
        f"environments/railconda/{p.name}": _sha256(p)
        for p in sorted(folder.iterdir(), key=lambda p: p.name) if p.is_file()
    }
    record = {
        "stage": stage,
        "run": run,
        "command": list(command),
        "config": dict(config),
        "seeds": dict(seeds),
        "git": _git_describe(),
        "started": STARTED.isoformat(timespec="seconds"),
        "finished": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": sys.version,
        "inputs": input_hashes,
        "outputs": output_hashes,
        "environment": environment,
        "extra": {} if extra is None else dict(extra),
    }
    target = paths.run_folder("records", stage, run) / "record.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(record, stream, indent=2, default=str)
        stream.write("\n")
    return target


def _timing_paths(run: str) -> tuple[Path, Path, Path, Path, Path]:
    """Name the timing run's new folders and three output products.

    Arguments
    ---------
    run
        Card run identifier.

    Returns
    -------
    tuple[Path, Path, Path, Path, Path]
        Data folder, record folder, model and subtask 3 and 2 estimates.
    """
    data = paths.run_folder("data", "runtime_check", run)
    records = paths.run_folder("records", "runtime_check", run)
    stem = "pz_challenge_taskset_2_cardinal"
    model = data / f"{stem}_pz_model_10yr.pkl"
    output3 = data / "outputs_3" / f"{stem}_pz_estimate_10yr.hdf5"
    output2 = data / "outputs_2" / output3.name
    return data, records, model, output3, output2


def _timing_checks(output3: Path, output2: Path, test: Path) -> dict:
    """Apply the estimate gate twice and compare both qp-read estimates.

    Arguments
    ---------
    output3, output2, test
        Training/estimation output, model-only output and public test file.

    Returns
    -------
    dict
        Only ok, problems and pair bitwise status from the three checks.
    """
    from pipeline.submission import checks
    
    result3 = checks.check_estimate(output3, test)
    result2 = checks.check_estimate(output2, test)
    pair = checks.check_pair(output3, output2)
    return {
        "outputs_3": {key: result3[key] for key in ("ok", "problems")},
        "outputs_2": {key: result2[key] for key in ("ok", "problems")},
        "pair": {key: pair[key] for key in ("ok", "problems", "bitwise")},
    }


def _time(task: int, simulation: str, depth: str, run: str) -> int:
    """Time the fixed full-size harness call and record reproduction checks.

    Arguments
    ---------
    task, simulation, depth, run
        The single scenario and immutable run authorized by this card.

    Returns
    -------
    int
        Zero if all estimate/reproduction checks pass, otherwise one.

    Raises
    ------
    FileExistsError
        If either output run folder already exists.
    RuntimeError
        If the source checkout is dirty.
    ValueError
        If arguments or public input checksums differ from the card.
    """
    _equal("timing scenario", (task, simulation, depth, run),
           (2, "cardinal", "10yr", "20261031-01"))
    data, records, model_path, output3, output2 = _timing_paths(run)
    if data.exists() or records.exists():
        raise FileExistsError("a timing output run folder already exists")
    if _git_describe().endswith("-dirty"):
        raise RuntimeError("dirty source checkout")
    manifest, checksums = _checksum_manifest()
    train = _catalog_path(task, simulation, "training", depth)
    test = _catalog_path(task, simulation, "test", depth)
    for path in (train, test):
        _equal(str(path), _sha256(path), checksums[f"public/{path.name}"])
    # All refusals above leave the two immutable output locations untouched.
    data.mkdir(parents=True, exist_ok=False)
    records.mkdir(parents=True, exist_ok=False)
    output3.parent.mkdir(exist_ok=False)
    output2.parent.mkdir(exist_ok=False)
    imports = {}
    for name in ("numpy", "h5py", "qp", "flexcode", "xgboost", "sklearn"):
        started = time.perf_counter()
        importlib.import_module(name)
        imports[name] = time.perf_counter() - started
    import joblib
    
    # Execute the same runtime functions and metadata defaults as the harness.
    started = time.perf_counter()
    model = runtime.run_training_and_estimation(task, train, test, output3)
    subtask3 = time.perf_counter() - started
    started = time.perf_counter()
    runtime.save_model(model_path, model)
    saving = time.perf_counter() - started
    started = time.perf_counter()
    runtime.run_estimation_only(model_path, test, output2)
    subtask2 = time.perf_counter() - started
    checked = _timing_checks(output3, output2, test)
    extra = {
        "timings": {"imports": imports, "subtask_3": subtask3,
                    "saving": saving, "subtask_2": subtask2},
        "rows": model["rows"],
        "fzb_timings": model["fzb"]["timings"],
        "n_boosters": len(model["fzb"]["boosters"]),
        "sizes": {str(p): p.stat().st_size for p in (model_path, output3, output2)},
        "model_metadata": {key: model[key] for key in EXPECTED_METADATA},
        "checks": checked,
        "affinity_count": len(os.sched_getaffinity(0)),
        "joblib_cpu_count": joblib.cpu_count(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT"),
        "peak_rss_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
        "projection_seconds": 16 * (subtask3 + subtask2),
    }
    config = {
        "task": task, "simulation": simulation, "depth": depth, "recipe": "R0",
        "FZB_CONFIG": runtime.FZB_CONFIG, "ZGRID": runtime.ZGRID,
        "LABEL_POLICY": runtime.LABEL_POLICY, "REDSHIFT_MAX": runtime.REDSHIFT_MAX,
        "DEPTH_REFERENCE": runtime.DEPTH_REFERENCE,
        "runtime_sha256": _sha256(paths.code() / "pipeline/submission/runtime.py"),
    }
    record = _write_record(
        "runtime_check", run, command=list(sys.orig_argv), config=config,
        seeds={"inner": model["seed"]}, inputs=(train, test, manifest),
        outputs=(model_path, output3, output2), extra=extra,
    )
    print(json.dumps({"record": str(record), "timings": extra["timings"],
                      "checks": checked}), flush=True)
    if subtask3 > 1000:
        print(f"WARNING: subtask 3 took {subtask3:.3f} s, exceeding 1000 s; "
              "the runtime decision belongs to the user.", file=sys.stderr, flush=True)
    return 0 if all(result["ok"] for result in checked.values()) else 1


def _verify(run: str) -> int:
    """Re-hash a completed timing run and enforce all fixed acceptance values.

    Arguments
    ---------
    run
        Immutable runtime-check run identifier.

    Returns
    -------
    int
        Zero when every recorded and repeated check passes, otherwise one.

    Raises
    ------
    ValueError
        If the run identifier differs from the card.
    """
    _equal("verification run", run, "20261031-01")
    _, records, model_path, output3, output2 = _timing_paths(run)
    with (records / "record.json").open() as stream:
        record = json.load(stream)
    # Print only configuration, seeds and safe timing/provenance details.
    print(json.dumps({key: record[key] for key in ("config", "seeds", "extra")},
                     indent=2), flush=True)
    problems = []
    if tuple(record) != RECORD_KEYS:
        problems.append("record schema keys or order differ")
    if record["git"].endswith("-dirty"):
        problems.append("record describes a dirty source checkout")
    if record["stage"] != "runtime_check" or record["run"] != run:
        problems.append("record stage/run differ")
    expected_paths = [str(p.absolute()) for p in (model_path, output3, output2)]
    if list(record["outputs"]) != expected_paths:
        problems.append("record output paths or order differ")
    else:
        for path in (model_path, output3, output2):
            try:
                if _sha256(path) != record["outputs"][str(path.absolute())]:
                    problems.append(f"output hash differs: {path.name}")
            except OSError as error:
                problems.append(f"cannot hash {path.name}: {error}")
    extra = record["extra"]
    for label, actual, expected in (
        ("model_metadata", extra["model_metadata"], EXPECTED_METADATA),
        ("rows", extra["rows"], EXPECTED_TIMING_ROWS),
        ("seeds", record["seeds"], {"inner": 769154421}),
        ("affinity_count", extra["affinity_count"], 4),
        ("joblib_cpu_count", extra["joblib_cpu_count"], 4),
    ):
        if actual != expected:
            problems.append(f"{label} differs from its fixed card value")
    test = _catalog_path(2, "cardinal", "test", "10yr")
    checked = _timing_checks(output3, output2, test)
    for label, result in checked.items():
        if not result["ok"]:
            problems.append(f"{label}: {result['problems']}")
    for label, result in extra["checks"].items():
        if not result["ok"]:
            problems.append(f"recorded {label}: {result['problems']}")
    try:
        model = runtime.load_model(model_path)
        if {key: model[key] for key in EXPECTED_METADATA} != EXPECTED_METADATA:
            problems.append("loaded model metadata differs from fixed card values")
        if model["rows"] != EXPECTED_TIMING_ROWS:
            problems.append("loaded model row counts differ from fixed card values")
    except Exception as error:
        problems.append(f"cannot load or validate model: {type(error).__name__}: {error}")
    print(json.dumps({"ok": not problems, "problems": problems,
                      "checks": checked}), flush=True)
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    """Dispatch read-only checks or the card's one authorized timing run.

    Arguments
    ---------
    argv
        Optional command arguments, defaulting to the process arguments.

    Returns
    -------
    int
        Zero on success, or one when a check fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("depth")
    commands.add_parser("data")
    timing = commands.add_parser("time")
    timing.add_argument("--task", type=int, choices=(2,), required=True)
    timing.add_argument("--simulation", choices=("cardinal",), required=True)
    timing.add_argument("--depth", choices=("10yr",), required=True)
    timing.add_argument("--run", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "depth":
            return _depth()
        if args.command == "data":
            return _data()
        if args.command == "time":
            return _time(args.task, args.simulation, args.depth, args.run)
        return _verify(args.run)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        print(f"runtime_check: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
