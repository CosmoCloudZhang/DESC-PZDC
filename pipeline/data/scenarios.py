"""Canonical public scenarios and reproducible project seeds."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pipeline import paths

TASKS = (1, 2, 3, 4)
SIMULATIONS = ("cardinal", "flagship")
DEPTHS = ("1yr", "10yr")
GLOBAL_SEED = 20261027


@dataclass(frozen=True)
class Scenario:
    """Identify one task set, simulation and observing depth."""
    
    task: int
    simulation: str
    depth: str
    
    def __post_init__(self) -> None:
        """Reject values outside the fixed public scenario grid.

        Raises
        ------
        ValueError
            If the task set, simulation or depth is outside the fixed grid.
        """
        if self.task not in TASKS:
            raise ValueError(f"unknown task set {self.task!r}")
        if self.simulation not in SIMULATIONS:
            raise ValueError(f"unknown simulation {self.simulation!r}")
        if self.depth not in DEPTHS:
            raise ValueError(f"unknown depth {self.depth!r}")
    
    @property
    def key(self) -> str:
        """Return the lower-case scenario key used for product filenames."""
        return f"taskset_{self.task}_{self.simulation}_{self.depth}"
    
    @property
    def v1_name(self) -> str:
        """Return the historical name used in the recorded expectations."""
        return f"T{self.task}_{self.simulation.upper()}_{self.depth.upper()}"
    
    def file_name(self, split: str) -> str:
        """Return the public HDF5 filename for a training or test split.

        Arguments
        ---------
        split
            Either ``training`` or ``test``.

        Returns
        -------
        str
            The canonical filename within the public snapshot.

        Raises
        ------
        ValueError
            If the split is unknown.
        """
        if split not in ("training", "test"):
            raise ValueError(f"unknown split {split!r}")
        return (
            f"pz_challenge_taskset_{self.task}_{self.simulation}_"
            f"{split}_{self.depth}.hdf5"
        )
    
    def public_path(self, split: str) -> Path:
        """Return the read-only snapshot path of the requested split.

        Arguments
        ---------
        split
            Either ``training`` or ``test``.

        Returns
        -------
        Path
            ``$PZDC_PUBLIC/extracted/public/`` followed by the split's filename.
        """
        return paths.public() / "extracted" / "public" / self.file_name(split)


def scenarios(tasks: Iterable[int] | None = None) -> list[Scenario]:
    """Return scenarios in fixed task, simulation and depth order.

    Arguments
    ---------
    tasks
        Task sets to include, or ``None`` for all four.

    Returns
    -------
    list[Scenario]
        The selected scenarios in canonical order.

    Raises
    ------
    ValueError
        If a requested task set is unknown.
    """
    selected = set(TASKS if tasks is None else tasks)
    if not selected.issubset(TASKS):
        raise ValueError(f"unknown task sets {selected.difference(TASKS)!r}")
    return [
        Scenario(task, simulation, depth)
        for task in TASKS
        if task in selected
        for simulation in SIMULATIONS
        for depth in DEPTHS
    ]


def parse(name: str) -> Scenario:
    """Parse a canonical scenario key or historical scenario name.

    Arguments
    ---------
    name
        A lower-case key or upper-case v1 name.

    Returns
    -------
    Scenario
        The matching public scenario.

    Raises
    ------
    ValueError
        If the name matches neither form.
    """
    for scenario in scenarios():
        if name in (scenario.key, scenario.v1_name):
            return scenario
    raise ValueError(f"unknown scenario {name!r}")


def derive_seed(*keys: object) -> int:
    """Derive the fixed rolling-hash seed from the global seed and keys.

    Arguments
    ---------
    *keys
        Ordered values identifying the use of this seed.

    Returns
    -------
    int
        The reproducible value modulo ``2**31 - 1``.
    """
    text = "|".join(str(key) for key in (GLOBAL_SEED, *keys))
    value = 0
    for character in text:
        value = (value * 131 + ord(character)) % (2**31 - 1)
    return value
