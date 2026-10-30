"""Check build orchestration with synthetic inputs and no estimator fits."""

import ast
import inspect
import tomllib
from pathlib import Path

import numpy as np
import pytest

from pipeline.submission import build, checks, packaging, runtime

ENTRY = "som_augmentation"
RUN = "20261031-01"
SCENARIO_KEYS = (
    "taskset_1_cardinal_1yr",
    "taskset_1_cardinal_10yr",
    "taskset_1_flagship_1yr",
    "taskset_1_flagship_10yr",
    "taskset_2_cardinal_1yr",
    "taskset_2_cardinal_10yr",
    "taskset_2_flagship_1yr",
    "taskset_2_flagship_10yr",
    "taskset_3_cardinal_1yr",
    "taskset_3_cardinal_10yr",
    "taskset_3_flagship_1yr",
    "taskset_3_flagship_10yr",
    "taskset_4_cardinal_1yr",
    "taskset_4_cardinal_10yr",
    "taskset_4_flagship_1yr",
    "taskset_4_flagship_10yr",
)
COMMANDS = ("prepare", "scenario", "check", "seal", "pack", "finalize", "audit")


def _arguments(command: str, tmp_path: Path) -> list[str]:
    """Return a complete invocation whose possible outputs stay in tmp_path."""
    arguments = [command, "--entry", ENTRY, "--run", RUN]
    if command in ("prepare", "scenario", "seal", "finalize"):
        arguments.extend(["--folds-run", RUN])
    if command in ("prepare", "scenario", "check", "seal", "finalize"):
        arguments.extend(["--work", str(tmp_path / "work")])
    if command == "scenario":
        arguments.extend(["--index", "0"])
    if command == "seal":
        arguments.extend(["--check", str(tmp_path / "check-01")])
    if command == "audit":
        arguments.extend(["--submission", str(tmp_path / "submission")])
    return arguments


def test_scenario_indices() -> None:
    """Map all 16 indices to the card's order and reject the next index."""
    assert tuple(build.scenario_at(index).key for index in range(16)) == SCENARIO_KEYS
    with pytest.raises((IndexError, ValueError)):
        build.scenario_at(16)


def test_training_selection() -> None:
    """Keep folds zero and one in file order for every native column."""
    training = {
        "object_id": np.arange(6, dtype=np.int64),
        "magnitude": np.linspace(20.0, 25.0, 6, dtype=np.float32),
        "flag": np.array([True, False, True, False, True, False]),
    }
    fold = np.array([2, 0, -1, 1, 0, 2], dtype=np.int8)
    selected = build.select_training(training, fold)
    assert list(selected) == list(training)
    for name, column in training.items():
        assert selected[name].dtype == column.dtype
        np.testing.assert_array_equal(selected[name], column[[1, 3, 4]])


def test_product_names() -> None:
    """Name exactly the 32 shipped products plus the version marker."""
    names = ["VERSION"]
    for index in range(16):
        scenario = build.scenario_at(index)
        model, estimate = build.product_names(scenario)
        stem = f"pz_challenge_taskset_{scenario.task}_{scenario.simulation}"
        assert model == f"{stem}_pz_model_{scenario.depth}.pkl"
        assert estimate == f"{stem}_pz_estimate_{scenario.depth}.hdf5"
        names.extend([model, estimate])
    assert len(names) == len(set(names)) == 33
    assert sorted(names) == packaging.member_names()


def test_version_is_exclusive(tmp_path: Path) -> None:
    """Write the exact version bytes once and refuse a second write."""
    build.write_version(tmp_path, RUN)
    assert (tmp_path / "VERSION").read_bytes() == b"20261031-01\n"
    with pytest.raises(FileExistsError):
        build.write_version(tmp_path, RUN)
    assert (tmp_path / "VERSION").read_bytes() == b"20261031-01\n"


def test_expected_configuration() -> None:
    """Keep the card's table order and deterministic inner seeds."""
    path = Path(__file__).resolve().parents[1] / "config" / "build.toml"
    with path.open("rb") as stream:
        configuration = tomllib.load(stream)
    assert configuration["fold_codes"] == [0, 1]
    expected = configuration["expected"]
    assert tuple(expected) == SCENARIO_KEYS
    for index, key in enumerate(SCENARIO_KEYS):
        scenario = build.scenario_at(index)
        assert set(expected[key]) == {
            "fold_sha256", "n_selected", "n_labelled", "inner_seed",
        }
        assert expected[key]["inner_seed"] == runtime.derive_seed(
            "inner", scenario.task, scenario.simulation, scenario.depth,
            runtime.LABEL_POLICY[scenario.task],
        )


def test_prepare_refuses_existing_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse an existing destination before reading folds or writing anything."""
    monkeypatch.delenv("DESCPZDC_CI_MAX_TRAIN", raising=False)
    monkeypatch.setenv("PZDC_OUTPUT", str(tmp_path))
    monkeypatch.setattr(build.records, "git_describe", lambda code: "clean-commit")
    staging = tmp_path / "staging" / ENTRY / RUN
    staging.mkdir(parents=True)
    before = set(tmp_path.rglob("*"))
    
    def unexpected_verify(run: str) -> list[str]:
        raise AssertionError("existing staging must be refused before fold reads")
    
    monkeypatch.setattr(build.folds, "verify", unexpected_verify)
    assert build.main(_arguments("prepare", tmp_path)) != 0
    assert set(tmp_path.rglob("*")) == before


def test_pair_delegation() -> None:
    """Use the shared qp comparison without defining another tolerance check."""
    tree = ast.parse(inspect.getsource(build))
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert any(
        isinstance(function, ast.Attribute)
        and isinstance(function.value, ast.Name)
        and function.value.id == "checks"
        and function.attr == "check_pair"
        for function in calls
    )
    assert not any(
        isinstance(function, ast.Attribute) and function.attr == "allclose"
        for function in calls
    )


@pytest.mark.parametrize(
    ("delta", "change_id", "expected_ok"),
    [(5e-7, False, True), (2e-6, False, False), (0.0, True, False)],
)
def test_pair_written_estimates(
    tmp_path: Path, delta: float, change_id: bool, expected_ok: bool
) -> None:
    """Retain the absolute tolerance and exact IDs after qp normalisation."""
    grid = np.linspace(*runtime.ZGRID)
    density = (2.0 - np.abs(grid - 1.5)) / 3.75
    pdfs = np.tile(density, (2, 1))
    identifiers = np.array([11, 17], dtype=np.int64)
    premade = tmp_path / "premade.hdf5"
    output = tmp_path / "output.hdf5"
    runtime.write_estimate(premade, pdfs, identifiers)
    changed = pdfs.copy()
    changed[0, 100] += delta
    changed[0, 101] -= delta
    other_ids = identifiers.copy()
    if change_id:
        other_ids[0] += 1
    runtime.write_estimate(output, changed, other_ids)
    result = checks.check_pair(premade, output)
    assert result["ok"] is expected_ok, result["problems"]
    if expected_ok:
        assert result["bitwise"] is False
    elif change_id:
        assert any("object_id" in problem for problem in result["problems"])
    else:
        assert any("PDFs" in problem for problem in result["problems"])


@pytest.mark.parametrize("command", COMMANDS)
def test_ci_cap_refuses_every_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Refuse even an empty CI cap before querying Git or writing anything."""
    monkeypatch.setenv("PZDC_OUTPUT", str(tmp_path))
    monkeypatch.setenv("DESCPZDC_CI_MAX_TRAIN", "")
    
    def unexpected_git(code: Path) -> str:
        raise AssertionError("CI cap refusal must precede Git inspection")
    
    monkeypatch.setattr(build.records, "git_describe", unexpected_git)
    assert build.main(_arguments(command, tmp_path)) != 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("command", tuple(c for c in COMMANDS if c != "audit"))
def test_dirty_source_refuses_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Refuse every writing subcommand before it creates any output."""
    monkeypatch.delenv("DESCPZDC_CI_MAX_TRAIN", raising=False)
    monkeypatch.setenv("PZDC_OUTPUT", str(tmp_path))
    monkeypatch.setattr(
        build.records, "git_describe", lambda code: "synthetic-commit-dirty"
    )
    assert build.main(_arguments(command, tmp_path)) != 0
    assert list(tmp_path.iterdir()) == []
