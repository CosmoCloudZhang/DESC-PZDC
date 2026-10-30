"""Build, seal and audit the fixed R0 entry without changing shipped code."""

import argparse
import ast
import json
import os
import socket
import stat
import subprocess
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import paths, records
from pipeline.data import catalog, folds
from pipeline.data.scenarios import Scenario, scenarios
from pipeline.submission import checks, packaging, runtime, template

CHECKSUM_SHA256 = "d94dac14344eeb46bc1bba777ee02363bd57b6130bc555d880264ba6b78617b4"
REQUIREMENTS = (
    "numpy>=2.0\nh5py>=3.8\nqp-prob>=1.0.0\nflexcode>=0.2.3\n"
    "xgboost>=3.3.0\nscikit-learn>=1.3\n"
)


def _require(condition: bool, message: str) -> None:
    """Raise ValueError when a fixed build invariant is false."""
    if not condition:
        raise ValueError(message)


def _exists(path: Path) -> bool:
    """Recognize existing paths, including broken symbolic links."""
    return path.exists() or path.is_symlink()


def scenario_at(index: int) -> Scenario:
    """Return the scenario at one validated array index.

    Arguments
    ---------
    index
        Array index, from zero through fifteen.

    Returns
    -------
    Scenario
        Scenario in the card's task, simulation and depth order.

    Raises
    ------
    ValueError
        If the index is outside the sixteen scenarios.
    """
    if not 0 <= index < len(scenarios()):
        raise ValueError(f"scenario index outside 0-15: {index}")
    return scenarios()[index]


def select_training(
    training: Mapping[str, np.ndarray], fold: np.ndarray
) -> dict[str, np.ndarray]:
    """Select folds zero and one without changing column or row order.

    Arguments
    ---------
    training
        Catalogue columns in original file order.
    fold
        Fold codes in the same row order.

    Returns
    -------
    dict[str, np.ndarray]
        Every column restricted to the permitted final-model rows.
    """
    mask = np.isin(fold, (0, 1))
    return {name: column[mask] for name, column in training.items()}


def product_names(scenario: Scenario) -> tuple[str, str]:
    """Return one scenario's model and estimate basenames.

    Arguments
    ---------
    scenario
        Public scenario to build or verify.

    Returns
    -------
    tuple[str, str]
        Model basename followed by estimate basename.
    """
    prefix = f"pz_challenge_taskset_{scenario.task}_{scenario.simulation}"
    return (
        f"{prefix}_pz_model_{scenario.depth}.pkl",
        f"{prefix}_pz_estimate_{scenario.depth}.hdf5",
    )


def write_version(staging: Path, run: str) -> None:
    """Write the version marker once, with exactly one trailing newline.

    Arguments
    ---------
    staging
        Existing staging folder.
    run
        Immutable build version.

    Raises
    ------
    FileExistsError
        If VERSION already exists.
    """
    with (Path(staging) / "VERSION").open("xb") as stream:
        stream.write(f"{run}\n".encode("utf-8"))


def _config() -> dict[str, Any]:
    """Read and validate the card-pinned expected build configuration."""
    with (paths.code() / "config" / "build.toml").open("rb") as stream:
        config = tomllib.load(stream)
    _require(config["fold_codes"] == [0, 1], "fold_codes must be [0, 1]")
    _require(
        list(config["expected"]) == [scenario.key for scenario in scenarios()],
        "expected scenarios differ from the fixed scenario order",
    )
    for scenario in scenarios():
        expected = config["expected"][scenario.key]
        seed = runtime.derive_seed(
            "inner", scenario.task, scenario.simulation, scenario.depth,
            runtime.LABEL_POLICY[scenario.task],
        )
        _require(expected["inner_seed"] == seed, f"{scenario.key}: inner seed")
    return config


def _staging(args: argparse.Namespace) -> Path:
    """Return staging through the shared path validator."""
    return paths.run_folder("staging", args.entry, args.run)


def _record_path(stage: str, run: str) -> Path:
    """Return a record path without creating it."""
    return paths.run_folder("records", stage, run) / "record.json"


def _runtime_path() -> Path:
    """Return this worktree's shipped runtime source."""
    return paths.code() / "pipeline" / "submission" / "runtime.py"


def _checksum_path() -> Path:
    """Return the read-only public snapshot's checksum list."""
    return paths.public() / "PROVENANCE" / "SHA256_EXTRACTED.txt"


def _read_json(path: Path) -> dict[str, Any]:
    """Read an existing JSON object without changing it."""
    with path.open() as stream:
        result = json.load(stream)
    _require(isinstance(result, dict), f"JSON object required: {path}")
    return result


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write one JSON sidecar with exclusive creation."""
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, default=str)
        stream.write("\n")


def _fold_file(args: argparse.Namespace, scenario: Scenario) -> Path:
    """Return a scenario's fixed fold input path."""
    return (
        paths.run_folder("data", "folds", args.folds_run)
        / f"{scenario.key}.hdf5"
    )


def _read_fold(
    args: argparse.Namespace, scenario: Scenario, expected: Mapping[str, Any]
) -> np.ndarray:
    """Read only the fold result used by this build and verify its identity."""
    fold = folds.read_fold_file(_fold_file(args, scenario)).fold
    _require(fold.dtype == np.dtype("int8"), f"{scenario.key}: fold dtype")
    _require(fold.shape == (100000,), f"{scenario.key}: fold shape")
    _require(
        folds.array_sha256(fold, "<i1") == expected["fold_sha256"],
        f"{scenario.key}: fold hash",
    )
    return fold


def _regular_names(folder: Path, expected: Sequence[str]) -> None:
    """Require exactly the expected regular files in a folder."""
    _require(
        sorted(path.name for path in folder.iterdir()) == sorted(expected),
        f"file names differ in {folder}",
    )
    for name in expected:
        _require(
            stat.S_ISREG((folder / name).lstat().st_mode),
            f"not a regular file: {folder / name}",
        )


def _check_model(
    model: Mapping[str, Any], scenario: Scenario, expected: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    """Check fixed model metadata and final-model row accounting."""
    values = {
        "format": runtime.MODEL_FORMAT,
        "format_version": runtime.MODEL_FORMAT_VERSION,
        "entry": args.entry, "version": args.run, "recipe": "R0",
        "task": scenario.task, "simulation": scenario.simulation,
        "depth": scenario.depth,
        "label_policy": runtime.LABEL_POLICY[scenario.task],
        "redshift_max": runtime.REDSHIFT_MAX[scenario.simulation],
        "seed": expected["inner_seed"], "zgrid": runtime.ZGRID,
        "configuration": runtime.FZB_CONFIG,
    }
    _require(runtime.MODEL_FORMAT == "descpzdc-model", "model format constant")
    _require(runtime.MODEL_FORMAT_VERSION == 1, "model format version constant")
    for name, expected_value in values.items():
        _require(model[name] == expected_value, f"{scenario.key}: model {name}")
    seed = runtime.derive_seed(
        "inner", scenario.task, scenario.simulation, scenario.depth,
        runtime.LABEL_POLICY[scenario.task],
    )
    _require(model["seed"] == seed, f"{scenario.key}: derived model seed")
    rows = model["rows"]
    for name, value in {
        "n_input": expected["n_selected"],
        "n_labelled": expected["n_labelled"], "n_duplicate": 0,
        "n_train": expected["n_labelled"],
    }.items():
        _require(rows[name] == value, f"{scenario.key}: model rows {name}")
    _require(
        rows["n_fit"] + rows["n_tune"] == expected["n_labelled"],
        f"{scenario.key}: inner split row count",
    )
    _require(
        model["fzb"]["n_all"] == expected["n_labelled"],
        f"{scenario.key}: final fit row count",
    )


def _gate_ok(result: Mapping[str, Any]) -> bool:
    """Require all six estimate-gate items and the exact organiser flags."""
    return (
        result["ok"] is True and result["flags"] == checks.FLAGS
        and result["problems"] == []
    )


def prepare(args: argparse.Namespace) -> None:
    """Verify immutable inputs before creating new build work folders."""
    new_folders = (
        _staging(args), paths.run_folder("data", "tarball", args.run),
        _record_path("build", args.run).parent,
        _record_path("tarball", args.run).parent, args.work,
    )
    for folder in new_folders:
        if _exists(folder):
            raise FileExistsError(folder)
    _require(not folds.verify(args.folds_run), "fold verification failed")
    verified = catalog.verify_snapshot(checksums_sha256=CHECKSUM_SHA256)
    names = {
        scenario.file_name(split)
        for scenario in scenarios() for split in ("training", "test")
    }
    _require(set(verified) == names, "public snapshot file set differs")
    config = _config()
    for scenario in scenarios():
        _read_fold(args, scenario, config["expected"][scenario.key])
    _staging(args).mkdir(parents=True, exist_ok=False)
    args.work.mkdir(parents=True, exist_ok=False)
    (args.work / "tasks").mkdir(parents=True, exist_ok=False)
    print(f"prepare: {_staging(args)} {args.work}")


def _same_catalogues(
    shipped: Mapping[str, np.ndarray], validated: Mapping[str, np.ndarray],
    label: str,
) -> None:
    """Require identical ordered columns, native dtypes and original bytes."""
    _require(list(shipped) == list(validated), f"{label}: column order")
    for name, column in shipped.items():
        other = validated[name]
        _require(column.dtype == other.dtype, f"{label}: {name} dtype")
        _require(column.shape == other.shape, f"{label}: {name} shape")
        _require(column.tobytes() == other.tobytes(), f"{label}: {name} bytes")


def scenario(args: argparse.Namespace) -> None:
    """Build one full fixed R0 scenario through the shipped runtime."""
    item = scenario_at(args.index)
    staging = _staging(args)
    task_folder = args.work / "tasks"
    _require(staging.is_dir(), f"staging missing: {staging}")
    _require(task_folder.is_dir(), f"task folder missing: {task_folder}")
    model_name, estimate_name = product_names(item)
    model_file, estimate_file = staging / model_name, staging / estimate_name
    sidecar_file = task_folder / f"{item.key}.json"
    for target in (model_file, estimate_file, sidecar_file):
        if _exists(target):
            raise FileExistsError(target)
    expected = _config()["expected"][item.key]
    training_file, test_file = item.public_path("training"), item.public_path("test")
    started = time.monotonic()
    _require(
        records.sha256_file(_checksum_path()) == CHECKSUM_SHA256,
        "public checksum list differs",
    )
    checksum_lines = {}
    for line in _checksum_path().read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checksum_lines[name] = digest
    for source in (training_file, test_file):
        _require(
            records.sha256_file(source) == checksum_lines[f"public/{source.name}"],
            f"{item.key}: public input checksum {source.name}",
        )
    training = runtime.read_catalog(training_file)
    test = runtime.read_catalog(test_file)
    _same_catalogues(training, catalog.read_training(item), "training")
    _same_catalogues(test, catalog.read_test(item), "test")
    fold = _read_fold(args, item, expected)
    mask = np.isin(fold, (0, 1))
    selected = select_training(training, fold)
    _require(int(mask.sum()) == expected["n_selected"], f"{item.key}: selected")
    _require(runtime.infer_depth(test) == item.depth, f"{item.key}: inferred depth")
    _require(
        runtime.infer_simulation(selected) == item.simulation,
        f"{item.key}: inferred simulation",
    )
    labelled = runtime.labels(
        selected, runtime.LABEL_POLICY[item.task],
        runtime.REDSHIFT_MAX[item.simulation],
    )[1]
    _require(
        int(labelled.sum()) == expected["n_labelled"], f"{item.key}: labelled"
    )
    _require(
        int(runtime.duplicate_mask(selected, test).sum()) == 0,
        f"{item.key}: selected rows duplicate test objects",
    )
    seconds = {"reading": time.monotonic() - started}
    started = time.monotonic()
    model = runtime.train(
        selected, test, item.task, recipe="R0", entry=args.entry, version=args.run,
    )
    seconds["training"] = time.monotonic() - started
    _check_model(model, item, expected, args)
    started = time.monotonic()
    runtime.save_model(model_file, model)
    seconds["writing"] = time.monotonic() - started
    started = time.monotonic()
    pdfs, zmode, object_id = runtime.estimate(model, test)
    seconds["estimating"] = time.monotonic() - started
    _require(pdfs.shape == (20000, 301), f"{item.key}: PDF shape")
    _require(zmode.shape == (20000,), f"{item.key}: mode shape")
    _require(object_id.shape == (20000,), f"{item.key}: identifier shape")
    _require(object_id.dtype == np.dtype("int64"), f"{item.key}: identifier dtype")
    _require(
        np.array_equal(object_id, test["object_id"]), f"{item.key}: identifier order"
    )
    if _exists(estimate_file):
        raise FileExistsError(estimate_file)
    started = time.monotonic()
    runtime.write_estimate(estimate_file, pdfs, object_id)
    seconds["writing"] += time.monotonic() - started
    started = time.monotonic()
    gate = checks.check_estimate(estimate_file, test_file)
    seconds["gate"] = time.monotonic() - started
    _require(_gate_ok(gate), f"{item.key}: estimate gate failed: {gate}")
    sources = (training_file, test_file, _fold_file(args, item))
    sidecar = {
        "index": args.index, "key": item.key, "host": socket.gethostname(),
        "slurm": {
            name: os.environ.get(name) for name in (
                "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"
            )
        },
        "git": records.git_describe(paths.code()),
        "runtime_sha256": records.sha256_file(_runtime_path()),
        "inputs": {str(path): records.sha256_file(path) for path in sources},
        "outputs": {
            str(path): records.sha256_file(path)
            for path in (model_file, estimate_file)
        },
        "seed": model["seed"], "rows": model["rows"],
        "metadata": {
            name: value for name, value in model.items()
            if isinstance(value, (str, int, float, bool))
        },
        "estimate_gate": gate,
        "cpus": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT"),
            "affinity": len(os.sched_getaffinity(0)),
        },
        "seconds": seconds,
    }
    _require(not sidecar["git"].endswith("-dirty"), "source became dirty")
    _write_json(sidecar_file, sidecar)
    print(f"scenario: {item.key} passed")


def run_check(args: argparse.Namespace) -> Path:
    """Reproduce every estimate and retain the delegated gate results."""
    _require(args.work.is_dir(), f"work folder missing: {args.work}")
    number = 1
    while _exists(args.work / f"check-{number:02d}"):
        number += 1
    folder = args.work / f"check-{number:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    outputs = folder / "outputs_2"
    outputs.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "entry": args.entry, "run": args.run,
        "git": records.git_describe(paths.code()), "scenarios": {}, "ok": False,
    }
    for item in scenarios():
        started = time.monotonic()
        model_name, estimate_name = product_names(item)
        premade = _staging(args) / estimate_name
        model_file = _staging(args) / model_name
        output_file = outputs / estimate_name
        result: dict[str, Any] = {}
        result["premade"] = checks.check_estimate(premade, item.public_path("test"))
        if _gate_ok(result["premade"]):
            if _exists(output_file):
                raise FileExistsError(output_file)
            runtime.run_estimation_only(
                str(model_file), str(item.public_path("test")), str(output_file)
            )
            result["output"] = checks.check_estimate(
                output_file, item.public_path("test")
            )
            if _gate_ok(result["output"]):
                result["pair"] = checks.check_pair(premade, output_file)
        result["seconds"] = time.monotonic() - started
        report["scenarios"][item.key] = result
        if not (
            _gate_ok(result["premade"])
            and "output" in result and _gate_ok(result["output"])
            and "pair" in result and result["pair"]["ok"] is True
        ):
            break
    report["ok"] = _report_ok(report)
    _write_json(folder / "report.json", report)
    print(f"check: {folder}")
    _require(report["ok"], f"estimate/reproduction gate failed: {folder}")
    return folder


def _report_ok(report: Mapping[str, Any]) -> bool:
    """Check completeness and every delegated result in a reproduction report."""
    entries = report.get("scenarios", {})
    if set(entries) != {item.key for item in scenarios()}:
        return False
    return all(
        _gate_ok(result.get("premade", {"ok": False}))
        and _gate_ok(result.get("output", {"ok": False}))
        and result.get("pair", {}).get("ok") is True
        for result in entries.values()
    )


def seal(args: argparse.Namespace) -> None:
    """Seal only a complete build from one identical clean source commit."""
    report_file = args.check / "report.json"
    report = _read_json(report_file)
    _require(report.get("ok") is True and _report_ok(report), "check report failed")
    _require(report["entry"] == args.entry, "check report entry differs")
    _require(report["run"] == args.run, "check report version differs")
    git = records.git_describe(paths.code())
    runtime_hash = records.sha256_file(_runtime_path())
    _require(report["git"] == git, "check report source differs")
    task_folder = args.work / "tasks"
    _regular_names(task_folder, [f"{item.key}.json" for item in scenarios()])
    sidecars = []
    for item in scenarios():
        sidecar = _read_json(task_folder / f"{item.key}.json")
        _require(sidecar["git"] == git and not git.endswith("-dirty"), "source differs")
        _require(sidecar["key"] == item.key, f"{item.key}: sidecar key")
        _require(sidecar["runtime_sha256"] == runtime_hash, "runtime source differs")
        _require(_gate_ok(sidecar["estimate_gate"]), "sidecar estimate gate failed")
        for name in ("inputs", "outputs"):
            for filename, digest in sidecar[name].items():
                _require(
                    records.sha256_file(Path(filename)) == digest,
                    f"{item.key}: {name} hash differs: {filename}",
                )
        sidecars.append(sidecar)
    staging = _staging(args)
    _regular_names(
        staging, [name for name in packaging.member_names() if name != "VERSION"]
    )
    record_file = _record_path("build", args.run)
    if _exists(record_file.parent):
        raise FileExistsError(record_file.parent)
    write_version(staging, args.run)
    config = _config()
    script_paths = [
        paths.code() / "scripts" / "build" / name
        for name in ("scenario.sh", "finalize.sh")
    ]
    config_record = {
        "entry": args.entry, "version": args.run, "recipe": "R0",
        "fold_codes": config["fold_codes"], "folds_run": args.folds_run,
        "LABEL_POLICY": runtime.LABEL_POLICY, "REDSHIFT_MAX": runtime.REDSHIFT_MAX,
        "ZGRID": runtime.ZGRID, "FZB_CONFIG": runtime.FZB_CONFIG,
        "runtime_sha256": runtime_hash,
        "scripts": {str(path): records.sha256_file(path) for path in script_paths},
        "slurm_job_ids": {
            "scenario": [sidecar["slurm"] for sidecar in sidecars],
            "finalize": os.environ.get("SLURM_JOB_ID"),
        },
    }
    sources = [
        item.public_path(split)
        for item in scenarios() for split in ("training", "test")
    ]
    sources.extend(_fold_file(args, item) for item in scenarios())
    sources.append(_checksum_path())
    record_file.parent.mkdir(parents=True, exist_ok=False)
    records.write_record(
        "build", args.run, command=list(sys.orig_argv), config=config_record,
        seeds={sidecar["key"]: sidecar["seed"] for sidecar in sidecars},
        inputs=sources, outputs=[staging / name for name in packaging.member_names()],
        extra={
            "sidecars": sidecars, "check_folder": str(args.check),
            "check_report_path": str(report_file), "check_report": report,
        },
    )
    print(f"seal: {record_file}")


def pack(args: argparse.Namespace) -> None:
    """Pack staging once and record immutable archive provenance."""
    staging = _staging(args)
    _require((staging / "VERSION").read_bytes() == f"{args.run}\n".encode(), "VERSION")
    build = _read_json(_record_path("build", args.run))
    _require(not build["git"].endswith("-dirty"), "dirty build record")
    folder = paths.run_folder("data", "tarball", args.run)
    record_file = _record_path("tarball", args.run)
    if _exists(record_file.parent):
        raise FileExistsError(record_file.parent)
    folder.mkdir(parents=True, exist_ok=False)
    tarball, digest = packaging.pack(staging, folder, args.entry, args.run)
    packaging.verify(tarball, staging)
    checksum = tarball.with_name(tarball.name + ".sha256")
    members = [staging / name for name in packaging.member_names()]
    compressed_bytes = tarball.stat().st_size
    record_file.parent.mkdir(parents=True, exist_ok=False)
    records.write_record(
        "tarball", args.run, command=list(sys.orig_argv), seeds={},
        config={
            "entry": args.entry, "version": args.run, "tarball_name": tarball.name,
            "portal_url": packaging.portal_url(args.entry, args.run),
        },
        inputs=members, outputs=(tarball, checksum),
        extra={
            "compressed_bytes": compressed_bytes,
            "uncompressed_bytes": sum(path.stat().st_size for path in members),
            "sha256": digest, "member_count": len(members),
        },
    )
    print(f"pack: {tarball} {compressed_bytes} bytes sha256 {digest}")


def finalize(args: argparse.Namespace) -> None:
    """Check, seal and pack in order, stopping at the first failure."""
    args.check = run_check(args)
    seal(args)
    pack(args)


def _audit_submission(
    args: argparse.Namespace, build: Mapping[str, Any]
) -> None:
    """Verify the entry's three generated files without running their tests."""
    destination = args.submission
    test_file = destination / "tests" / f"test_{args.entry}.py"
    source = test_file.read_bytes()
    text = source.decode("utf-8")
    module = ast.parse(text)
    constants = {}
    allowed = {"os", "pathlib", "pytest", "pz_data_challenge"}
    for node in module.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in ("SUBMISSION_NAME", "SUBMISSION_VERSION"):
                constants[node.target.id] = ast.literal_eval(node.value)
        if isinstance(node, ast.Import):
            _require(
                all(alias.name.split(".")[0] in allowed for alias in node.names),
                "entry has a forbidden module-level import",
            )
        if isinstance(node, ast.ImportFrom):
            _require(
                bool(node.module) and node.module.split(".")[0] in allowed,
                "entry has a forbidden module-level from import",
            )
    _require(constants.get("SUBMISSION_NAME") == args.entry, "entry name constant")
    _require(constants.get("SUBMISSION_VERSION") == args.run, "entry version constant")
    _require(packaging.portal_url(args.entry, args.run) in text, "default entry URL")
    _require("SOM_AUGMENTATION_SUBMISSION_URL" in text, "entry URL override")
    functions = {
        node.name for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for task in range(1, 5):
        for name in (
            f"run_taskset_{task}_estimation_only",
            f"run_taskset_{task}_training_and_estimation",
            f"test_example_taskset_{task}",
        ):
            _require(name in functions, f"entry function missing: {name}")
    begin, end = template.BEGIN_MARKER.encode(), template.END_MARKER.encode()
    _require(source.count(begin) == 1 and source.count(end) == 1, "runtime markers")
    inlined = source.split(begin, 1)[1].split(end, 1)[0]
    _require(inlined == _runtime_path().read_bytes(), "inlined runtime differs")
    _require(
        records.sha256_file(_runtime_path()) == build["config"]["runtime_sha256"],
        "runtime differs from sealed source",
    )
    requirement_file = destination / f"requirements_{args.entry}.txt"
    _require(requirement_file.read_bytes() == REQUIREMENTS.encode(), "requirements")
    workflow_file = destination / ".github" / "workflows" / f"submit_{args.entry}.yaml"
    expected_workflow = (
        paths.evaluation() / "templates" / "submit_template.yaml"
    ).read_bytes().replace(b"__SUBMISSION_NAME__", args.entry.encode())
    _require(workflow_file.read_bytes() == expected_workflow, "workflow template")
    status = subprocess.check_output(
        ["git", "-C", str(destination), "status", "--short", "--untracked-files=all"],
        text=True,
    ).splitlines()
    _require(
        status == [
            f"?? .github/workflows/submit_{args.entry}.yaml",
            f"?? requirements_{args.entry}.txt", f"?? tests/test_{args.entry}.py",
        ],
        "submission status differs from exactly the three generated files",
    )


def audit(args: argparse.Namespace) -> int:
    """Print read-only acceptance results for the completed build artifacts."""
    failures = []
    staging = _staging(args)
    tarball = paths.run_folder("data", "tarball", args.run) / packaging.tarball_name(
        args.entry, args.run
    )
    loaded: dict[str, Any] = {}
    
    def verify(label: str, operation: Any) -> None:
        """Collect a read-only check without hiding subsequent independent checks."""
        try:
            operation()
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            failures.append(label)
            print(f"FAIL {label}: {type(error).__name__}: {error}")
        else:
            print(f"PASS {label}")
    
    def read_records() -> None:
        """Load both provenance records and require clean execution sources."""
        for name in ("build", "tarball"):
            record = _read_json(_record_path(name, args.run))
            _require(not record["git"].endswith("-dirty"), f"dirty {name} record")
            loaded[name] = record
        hashes = loaded["build"]["outputs"]
        _require(
            set(hashes) == {str(staging / name) for name in packaging.member_names()},
            "build record output names differ",
        )
        for filename, digest in hashes.items():
            _require(records.sha256_file(Path(filename)) == digest, filename)
    
    def verify_archive() -> None:
        """Compare current archive, sidecar and record digest and byte counts."""
        digest = records.sha256_file(tarball)
        checksum = tarball.with_name(tarball.name + ".sha256").read_text()
        _require(checksum == f"{digest}  {tarball.name}\n", "archive checksum sidecar")
        record = loaded["tarball"]
        _require(record["extra"]["sha256"] == digest, "archive record checksum")
        _require(record["outputs"][str(tarball)] == digest, "archive output checksum")
        _require(
            record["extra"]["compressed_bytes"] == tarball.stat().st_size,
            "archive compressed byte count",
        )
        packaging.verify(tarball, staging)
    
    def verify_version() -> None:
        """Check the exact VERSION marker bytes."""
        _require(
            (staging / "VERSION").read_bytes() == f"{args.run}\n".encode(),
            "VERSION",
        )
    
    def verify_models() -> None:
        """Load and check all sixteen portable models."""
        expected = _config()["expected"]
        for item in scenarios():
            model = runtime.load_model(staging / product_names(item)[0])
            _check_model(model, item, expected[item.key], args)
    
    def verify_reproduction() -> None:
        """Re-run the shipped comparison on every recorded reproduction file."""
        build = loaded["build"]
        extra = build["extra"]
        report = _read_json(Path(extra["check_report_path"]))
        _require(report.get("ok") is True and _report_ok(report), "check report")
        _require(report == extra["check_report"], "recorded check report differs")
        outputs = Path(extra["check_folder"]) / "outputs_2"
        for item in scenarios():
            name = product_names(item)[1]
            _require(
                checks.check_pair(staging / name, outputs / name)["ok"] is True,
                f"{item.key}: reproduction differs",
            )
    
    verify("staging names", lambda: _regular_names(staging, packaging.member_names()))
    verify("VERSION", verify_version)
    verify("clean records and staging hashes", read_records)
    verify("tarball checksum and members", verify_archive)
    verify("models 16/16", verify_models)
    verify("reproduction 16/16", verify_reproduction)
    if args.submission is not None:
        verify("entry files", lambda: _audit_submission(args, loaded["build"]))
    if failures:
        return 1
    print("audit: all checks passed")
    return 0


def _parser() -> argparse.ArgumentParser:
    """Construct only the card's explicit build subcommands and options."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "scenario", "check", "seal", "pack", "finalize", "audit"):
        command = commands.add_parser(name)
        command.add_argument("--entry", required=True)
        command.add_argument("--run", required=True)
        if name in ("prepare", "scenario", "seal", "finalize"):
            command.add_argument("--folds-run", required=True)
        if name in ("prepare", "scenario", "check", "seal", "finalize"):
            command.add_argument("--work", type=Path, required=True)
        if name == "scenario":
            command.add_argument("--index", type=int, required=True)
        if name == "seal":
            command.add_argument("--check", type=Path, required=True)
        if name == "audit":
            command.add_argument("--submission", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the fixed build after early subsampling and clean-source guards.

    Arguments
    ---------
    argv
        Command arguments, or None for the process command line.

    Returns
    -------
    int
        Zero only when the requested operation completes successfully.
    """
    if "DESCPZDC_CI_MAX_TRAIN" in os.environ:
        print("build refuses DESCPZDC_CI_MAX_TRAIN", file=sys.stderr)
        return 1
    args = _parser().parse_args(argv)
    try:
        if args.command != "audit":
            _require(
                not records.git_describe(paths.code()).endswith("-dirty"),
                "build refuses a dirty source tree",
            )
        registry = template.entry(args.entry)
        _staging(args)
        _require(registry["version"] == args.run, "entry version differs from --run")
        _require(registry["recipe"] == "R0", "build requires recipe R0")
        operations = {
            "prepare": prepare, "scenario": scenario, "check": run_check,
            "seal": seal, "pack": pack, "finalize": finalize,
        }
        if args.command == "audit":
            return audit(args)
        operations[args.command](args)
    except (
        OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"{args.command}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
