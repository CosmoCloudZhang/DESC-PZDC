"""Choose the supplied label source without altering public redshifts."""

from collections.abc import Mapping

import numpy as np

from pipeline.data.catalog import SURVEY_FLAGS

REDSHIFT_MAX = {"cardinal": 2.35, "flagship": 3.0}
MANYBAND_WEIGHT = 0.5
SOURCE_NONE, SOURCE_SPEC, SOURCE_MANYBAND = -1, 0, 1
POLICIES = ("spec", "specmany")
LABEL_POLICY = {1: "spec", 2: "spec", 3: "specmany", 4: "specmany"}


def policies(task: int) -> tuple[str, ...]:
    """Return the label policies available to a task set.

    Arguments
    ---------
    task
        Public task set number.

    Returns
    -------
    tuple[str, ...]
        Spectroscopic labels alone, or both supported policies.

    Raises
    ------
    ValueError
        If the task set is unknown.
    """
    if task not in LABEL_POLICY:
        raise ValueError(f"unknown task set {task!r}")
    return ("spec",) if task in (1, 2) else POLICIES


def quality_weight(
    source: np.ndarray, lam: float = MANYBAND_WEIGHT
) -> np.ndarray:
    """Assign quality weights from the selected supplied label source.

    Arguments
    ---------
    source
        Label source codes, with 0 for spectroscopy and 1 for many-band labels.
    lam
        Weight assigned to the many-band source.

    Returns
    -------
    np.ndarray
        Float64 weights, with zero for rows having no selected label.
    """
    source = np.asarray(source)
    return np.where(
        source == SOURCE_SPEC, 1.0, np.where(source == SOURCE_MANYBAND, lam, 0.0)
    )


def survey_flags(
    train: Mapping[str, np.ndarray],
) -> tuple[list[str], np.ndarray]:
    """Read supplied survey flags in their fixed seven-column order.

    Arguments
    ---------
    train
        Native training catalogue columns, including redshift for row count.

    Returns
    -------
    tuple[list[str], np.ndarray]
        Survey names and an (N, 7) boolean array, false for absent flags.
    """
    size = len(train["redshift"])
    flags = np.column_stack(
        [
            np.asarray(train[name]) > 0.5 if name in train else np.zeros(size, bool)
            for name in SURVEY_FLAGS
        ]
    )
    return list(SURVEY_FLAGS), flags


def labels(
    train: Mapping[str, np.ndarray], simulation: str, policy: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select spectroscopy, then permitted in-range many-band labels.

    Arguments
    ---------
    train
        Native training catalogue columns in public-file row order.
    simulation
        Simulation name used for the many-band redshift range.
    policy
        Either spec or specmany.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Float64 redshifts, int8 source codes and a boolean labelled-row mask.

    Raises
    ------
    ValueError
        If the policy is unknown.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown label policy {policy!r}")
    spec = np.asarray(train["redshift"], dtype=np.float64)
    redshift = np.full(len(spec), np.nan)
    source = np.full(len(spec), SOURCE_NONE, dtype=np.int8)
    has_spec = np.isfinite(spec)
    redshift[has_spec] = spec[has_spec]
    source[has_spec] = SOURCE_SPEC
    if policy == "specmany" and "redshift_manyband" in train:
        many = np.asarray(train["redshift_manyband"], dtype=np.float64)
        use = (
            ~has_spec
            & np.isfinite(many)
            & (many >= 0)
            & (many <= REDSHIFT_MAX[simulation])
        )
        redshift[use] = many[use]
        source[use] = SOURCE_MANYBAND
    keep = source >= 0
    return redshift, source, keep
