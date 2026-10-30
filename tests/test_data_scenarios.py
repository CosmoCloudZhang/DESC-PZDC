"""Check canonical scenario names, order, paths and seeds."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from pipeline.data.scenarios import (
    DEPTHS,
    GLOBAL_SEED,
    SIMULATIONS,
    TASKS,
    Scenario,
    derive_seed,
    parse,
    scenarios,
)


def test_scenario_grid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The scenario grid preserves task, simulation and depth order."""
    monkeypatch.setenv("PZDC_PUBLIC", str(tmp_path))
    grid = scenarios()
    assert GLOBAL_SEED == 20261027
    assert [(s.task, s.simulation, s.depth) for s in grid] == [
        (task, simulation, depth)
        for task in TASKS
        for simulation in SIMULATIONS
        for depth in DEPTHS
    ]
    assert len(grid) == 16
    assert scenarios([4, 1]) == grid[:4] + grid[12:]
    for s in grid:
        assert parse(s.key) == s
        assert parse(s.v1_name) == s
        for split in ("training", "test"):
            assert s.file_name(split) == (
                f"pz_challenge_taskset_{s.task}_{s.simulation}_{split}_{s.depth}.hdf5"
            )
            assert s.public_path(split) == (
                tmp_path / "extracted" / "public" / s.file_name(split)
            )
    with pytest.raises(FrozenInstanceError):
        grid[0].task = 2


def test_seeds() -> None:
    """Seed derivation reproduces both anchors quoted in the card."""
    assert derive_seed("split", 1, "cardinal", "1yr") == 415292696
    assert derive_seed("split", 4, "flagship", "10yr") == 1799025844


def test_invalid_scenarios() -> None:
    """Unknown names, components, task selections and splits fail explicitly."""
    for arguments in (
        (0, "cardinal", "1yr"),
        (1, "other", "1yr"),
        (1, "cardinal", "2yr"),
    ):
        with pytest.raises(ValueError):
            Scenario(*arguments)
    with pytest.raises(ValueError):
        parse("taskset_1_cardinal_2yr")
    with pytest.raises(ValueError):
        scenarios([5])
    with pytest.raises(ValueError):
        Scenario(1, "cardinal", "1yr").file_name("valid")
