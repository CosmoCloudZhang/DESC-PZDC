"""Check estimate layout, ordered identifiers and harness reproduction."""

import argparse
import json
import math
import numbers
from pathlib import Path

import numpy as np

TASKSETS = (1, 2, 3, 4)
SIMULATIONS = ("cardinal", "flagship")
DEPTHS = ("1yr", "10yr")
FLAGS = [1, 2, 3, 4, 5, 6, 7]


def check_estimate(
    estimate_file: str | Path,
    test_file: str | Path,
    *,
    expected_rows: int = 20000,
) -> dict:
    """Validate one written estimate without propagating malformed-file errors.

    Arguments
    ---------
    estimate_file, test_file
        Written qp estimate and corresponding flat test catalogue.
    expected_rows
        Required number of rows, including for smaller validation catalogues.

    Returns
    -------
    dict
        Organiser flags, diagnostic problems and an overall ok boolean.
    """
    import h5py
    import qp
    from pz_data_challenge.submit_utils import check_pz_submission_file
    
    flags = []
    problems = []
    try:
        flags = check_pz_submission_file(str(estimate_file), str(test_file))
        if flags != FLAGS:
            problems.append(f"validator flags {flags!r} differ from {FLAGS!r}")
    except Exception as error:
        problems.append(f"validator: {type(error).__name__}: {error}")
    
    try:
        with h5py.File(test_file, "r") as stream:
            test_ids = stream["object_id"][...]
        with h5py.File(estimate_file, "r") as stream:
            pdfs = stream["data/yvals"][...]
            grid = stream["meta/xvals"][...]
            object_id = stream["ancil/object_id"][...]
            zmode = np.squeeze(stream["ancil/zmode"][...])
        expected_grid = np.linspace(0.0, 3.0, 301)
        if pdfs.shape != (expected_rows, 301):
            problems.append(f"PDF shape {pdfs.shape!r} is not {(expected_rows, 301)!r}")
        if len(test_ids) != expected_rows or len(pdfs) != len(test_ids):
            problems.append("estimate/test row count differs from expected_rows")
        if grid.size != 301 or not np.allclose(
            grid.reshape(-1), expected_grid, rtol=0, atol=1e-12
        ):
            problems.append("redshift grid differs from the fixed 301-point grid")
        if object_id.dtype != np.dtype("int64"):
            problems.append("object_id dtype is not int64")
        if not np.array_equal(object_id, test_ids):
            problems.append("object_id differs from the test-file row order")
        if zmode.shape != (expected_rows,):
            problems.append(f"zmode shape {zmode.shape!r} is not {(expected_rows,)!r}")
        if not np.isfinite(zmode).all() or not np.isin(zmode, expected_grid).all():
            problems.append("zmode is non-finite or off the redshift grid")
        if not np.isfinite(pdfs).all() or np.any(pdfs < 0):
            problems.append("PDFs contain non-finite or negative values")
        if pdfs.ndim != 2 or not np.all(pdfs.sum(axis=1) > 0):
            problems.append("PDFs must have positive mass in every row")
        ensemble = qp.read(str(estimate_file))
        if not np.isfinite(ensemble.cdf(zmode[:, None])).all():
            problems.append("CDF at zmode is not finite")
    except Exception as error:
        problems.append(f"estimate: {type(error).__name__}: {error}")
    return {"flags": flags, "problems": problems, "ok": not problems}


def check_pair(
    premade_file: str | Path, output_file: str | Path, *, atol: float = 1e-6
) -> dict:
    """Compare estimates after both have undergone qp's read normalisation.

    Arguments
    ---------
    premade_file, output_file
        Written estimates of the same ordered test catalogue.
    atol
        Absolute PDF and mode tolerance, with relative tolerance fixed at zero.

    Returns
    -------
    dict
        Overall ok boolean, bitwise PDF equality and diagnostic problems.
    """
    import qp
    
    problems = []
    bitwise = False
    try:
        premade = qp.read(str(premade_file))
        output = qp.read(str(output_file))
        if not np.array_equal(premade.ancil["object_id"], output.ancil["object_id"]):
            problems.append("object_id differs between estimates")
        first = np.asarray(premade.objdata["yvals"])
        second = np.asarray(output.objdata["yvals"])
        bitwise = bool(np.array_equal(first, second))
        if first.shape != second.shape or not np.allclose(
            first, second, rtol=0, atol=atol
        ):
            problems.append("PDFs differ beyond the absolute tolerance")
        first_mode = np.squeeze(premade.ancil["zmode"])
        second_mode = np.squeeze(output.ancil["zmode"])
        if first_mode.shape != second_mode.shape or not np.allclose(
            first_mode, second_mode, rtol=0, atol=atol
        ):
            problems.append("zmode differs beyond the absolute tolerance")
    except Exception as error:
        problems.append(f"pair: {type(error).__name__}: {error}")
    return {"ok": not problems, "bitwise": bitwise, "problems": problems}


def check_stats(
    submit_dir: str | Path, *, skip_tasks_23: bool = False
) -> dict:
    """Check all required task statistics and elapsed-time keys.

    Arguments
    ---------
    submit_dir
        Folder holding the four stats_tasksetN.yaml files.
    skip_tasks_23
        Require only premade-file flags when the harness skipped tasks 2 and 3.

    Returns
    -------
    dict
        Overall ok boolean and diagnostic problems.
    """
    import yaml
    
    problems = []
    for task in TASKSETS:
        path = Path(submit_dir) / f"stats_taskset{task}.yaml"
        try:
            stats = yaml.safe_load(path.read_text())
            if not isinstance(stats, dict):
                raise ValueError("statistics must be a mapping")
            for simulation in SIMULATIONS:
                for depth in DEPTHS:
                    prefix = f"{simulation}_{depth}"
                    for subtask in ((1,) if skip_tasks_23 else (1, 2, 3)):
                        key = f"{prefix}_{subtask}"
                        if stats.get(key) != FLAGS:
                            problems.append(f"{path.name}: {key} missing or wrong flags")
                    if skip_tasks_23:
                        continue
                    for subtask in (2, 3):
                        key = f"{prefix}_time_{subtask}"
                        value = stats.get(key)
                        if (
                            isinstance(value, bool)
                            or not isinstance(value, numbers.Real)
                            or not math.isfinite(value) or value < 0
                        ):
                            problems.append(f"{path.name}: {key} missing or invalid time")
        except Exception as error:
            problems.append(f"{path.name}: {type(error).__name__}: {error}")
    return {"ok": not problems, "problems": problems}


def check_submission(
    submit_dir: str | Path,
    public_dir: str | Path,
    *,
    skip_tasks_23: bool = False,
) -> dict:
    """Apply estimate, reproduction and statistics gates to all configurations.

    Arguments
    ---------
    submit_dir, public_dir
        Entry product directory and flat public-catalogue directory.
    skip_tasks_23
        Check only premade estimates and their statistics when true.

    Returns
    -------
    dict
        Overall ok boolean, detailed results and diagnostic problems.
    """
    submit_dir = Path(submit_dir)
    public_dir = Path(public_dir)
    results = {}
    for task in TASKSETS:
        for simulation in SIMULATIONS:
            for depth in DEPTHS:
                stem = f"pz_challenge_taskset_{task}_{simulation}"
                name = f"{stem}_pz_estimate_{depth}.hdf5"
                test = public_dir / f"{stem}_test_{depth}.hdf5"
                premade = submit_dir / name
                results[name] = check_estimate(premade, test)
                if skip_tasks_23:
                    continue
                for subtask in (2, 3):
                    key = f"outputs_{subtask}/{name}"
                    results[key] = check_estimate(submit_dir / key, test)
                results[f"pair/{name}"] = check_pair(
                    premade, submit_dir / "outputs_2" / name
                )
    results["stats"] = check_stats(submit_dir, skip_tasks_23=skip_tasks_23)
    problems = [
        f"{key}: {problem}"
        for key, result in results.items()
        for problem in result["problems"]
    ]
    return {"ok": not problems, "problems": problems, "checks": results}


def main(argv: list[str] | None = None) -> int:
    """Run a named estimate gate and print its JSON report.

    Arguments
    ---------
    argv
        Command arguments, defaulting to the process arguments.

    Returns
    -------
    int
        Zero only when the requested gate passes.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    estimate = subparsers.add_parser("estimate")
    estimate.add_argument("--estimate", required=True)
    estimate.add_argument("--test", required=True)
    pair = subparsers.add_parser("pair")
    pair.add_argument("--premade", required=True)
    pair.add_argument("--output", required=True)
    submission = subparsers.add_parser("submission")
    submission.add_argument("--submit-dir", required=True)
    submission.add_argument("--public-dir", required=True)
    submission.add_argument("--skip-tasks-23", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "estimate":
        result = check_estimate(args.estimate, args.test)
    elif args.command == "pair":
        result = check_pair(args.premade, args.output)
    else:
        result = check_submission(
            args.submit_dir, args.public_dir, skip_tasks_23=args.skip_tasks_23
        )
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
