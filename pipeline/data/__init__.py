"""Configuration for the verified public-data layer."""

import tomllib
from pathlib import Path
from typing import Any

from pipeline import paths


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load the card constants and reproduction expectations from TOML.

    Arguments
    ---------
    path
        Optional configuration path, defaulting to this checkout's data TOML.

    Returns
    -------
    dict[str, Any]
        Parsed configuration in its declared table order.
    """
    source = paths.code() / "config" / "data.toml" if path is None else path
    with source.open("rb") as stream:
        return tomllib.load(stream)
