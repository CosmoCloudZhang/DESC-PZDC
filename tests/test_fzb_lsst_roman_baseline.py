import os
from pathlib import Path
import pytest

# Put needed import here

# These are used by test scripts
from pz_data_challenge.taskset_1 import run_taskset_1
from pz_data_challenge.taskset_2 import run_taskset_2
from pz_data_challenge.taskset_3 import run_taskset_3
from pz_data_challenge.taskset_4 import run_taskset_4

from pz_data_challenge import submit_utils

# Change these to match the name of the submission
# and a URL to download the sumission data files
# and needed model files
SUBMISSION_NAME: str = "fzb_lsst_roman_baseline"
SUBMISSION_RECIPE: str = "D2"
SUBMISSION_ESTIMATOR: str = "fzb"
SUBMISSION_PROFILE: str = "lsst_roman"
SUBMISSION_SCENARIOS: dict = {'taskset_1_cardinal_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_1_cardinal_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_1_flagship_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_1_flagship_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_2_cardinal_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_2_cardinal_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_2_flagship_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_2_flagship_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_3_cardinal_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_3_cardinal_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_3_flagship_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_3_flagship_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_4_cardinal_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_4_cardinal_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_4_flagship_1yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}, 'taskset_4_flagship_10yr': {'setting': {'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 500}, 'rows': False}}
SUBMISSION_VERSION: str = "20261229-02"
SUBMISSION_URL: str = os.environ.get(
    "FZB_LSST_ROMAN_BASELINE_SUBMISSION_URL",
    "https://github.com/CosmoCloudZhang/DESC-PZDC/releases/download/fzb_lsst_roman_baseline_20261229-02/fzb_lsst_roman_baseline_20261229-02.tgz",
)

# don't change these
SUBMIT_DIR: str = f"submissions/{SUBMISSION_NAME}"
PUBLIC_AREA: str = "tests/public"
VERSION_FILE: str = os.path.join(SUBMIT_DIR, "VERSION")


def _staged_version() -> str:
    """Return the staged version, or an empty string if it is unavailable."""
    try:
        with open(VERSION_FILE, encoding="utf-8") as stream:
            return stream.read().strip()
    except OSError:
        return ""


@pytest.fixture(name="setup_submit_area", scope="module")
def setup_submit_area(request: pytest.FixtureRequest) -> int:
    """
    A pytest fixture to download the submission data

    If all the submission data are in a tar file with the
    proper structure you should not need to change this function.
    """
    
    if _staged_version() != SUBMISSION_VERSION:
        if not SUBMISSION_URL:
            raise ValueError(f"SUBMISSION_URL in tests/test_{SUBMISSION_NAME}.py has not been set")
        submit_utils.download_and_extract_tar(SUBMISSION_URL, SUBMIT_DIR)
        if _staged_version() != SUBMISSION_VERSION:
            raise RuntimeError(f"{VERSION_FILE} does not hold {SUBMISSION_VERSION}")

    def teardown_submit_area() -> None:
        if not os.environ.get("NO_TEARDOWN"):
            os.system(f"\\rm -rf {SUBMIT_DIR}")

    try:
        os.makedirs(os.path.join(SUBMIT_DIR, "outputs_2"))
    except Exception:
        pass

    try:
        os.makedirs(os.path.join(SUBMIT_DIR, "outputs_3"))
    except Exception:
        pass

    request.addfinalizer(teardown_submit_area)

    return 0


# ---- begin pipeline/submission/runtime.py (inlined byte for byte by pipeline/submission/template.py; do not edit) ----
"""Portable submission runtime, inlined without modification into an entry test file."""

Array = "numpy.ndarray"
GLOBAL_SEED = 20261027
BANDS = ("u", "g", "r", "i", "z", "y")
FEATURE_NAMES = ("mag_i", "u-g", "g-r", "r-i", "i-z", "z-y")
LIMITS_M1 = {
    "1yr": {
        "u": 25.65628977366331,
        "g": 26.87873849953088,
        "r": 26.643705761236603,
        "i": 26.09679867080193,
        "z": 25.403078994205828,
        "y": 24.534601402539383,
    },
    "10yr": {
        "u": 26.727674334826055,
        "g": 28.02208082639475,
        "r": 27.967466824465966,
        "i": 27.36379590813405,
        "z": 26.76412091473151,
        "y": 25.822912324378454,
    },
}
PROFILE_BANDS = {"lsst": BANDS, "lsst_roman": (*BANDS, "Y", "J", "H")}
PROFILE_LIMITS = {
    "lsst": LIMITS_M1,
    "lsst_roman": {
        depth: {
            **limits,
            "Y": 28.236741632575836,
            "J": 28.136516609946366,
            "H": 28.14070087427884,
        }
        for depth, limits in LIMITS_M1.items()
    },
}
ONE_SIGMA_ERROR = 0.752574989159953  # Equals 2.5 * log10(2) exactly.
ZGRID = (0.0, 3.0, 301)
FZB_CONFIG = {
    "max_basis": 35,
    "basis_system": "cosine",
    "bump": (0.02, 0.35, 20),
    "sharpen": (0.7, 2.1, 15),
    "regression_params": {
        "max_depth": 8,
        "learning_rate": 0.3,
        "objective": "reg:squarederror",
        "n_jobs": 1,
    },
    "trainfrac": 0.75,
    "retrain_full": True,
    "inputs": "colours",
}
# RAIL's defaults (pz-rail-tpz 2.1.2, pz-rail-gpz-v1 2.0.3) on ZGRID, without limits.
TPZ_CONFIG = {
    "zmin": 0.0,
    "zmax": 3.0,
    "nzbins": 301,
    "nondetect_val": 99.0,
    "bands": [f"mag_{band}_lsst" for band in BANDS],
    "err_bands": [f"mag_{band}_lsst_err" for band in BANDS],
    "redshift_col": "redshift",
    "n_random": 8,
    "n_trees": 5,
    "min_leaf": 5,
    "n_att": 3,
    "sigmafactor": 3.0,
    "rmsfactor": 0.02,
    "tree_strategy": "sklearn",
}
GPZ_CONFIG = {
    "zmin": 0.0,
    "zmax": 3.0,
    "nzbins": 301,
    "nondetect_val": 99.0,
    "bands": [f"mag_{band}_lsst" for band in BANDS],
    "err_bands": [f"mag_{band}_lsst_err" for band in BANDS],
    "redshift_col": "redshift",
    "gpz_method": "VC",
    "n_basis": 50,
    "learn_jointly": True,
    "hetero_noise": True,
    "csl_method": "normal",
    "pca_decorrelate": True,
    "max_iter": 200,
    "max_attempt": 100,
    "log_errors": True,
    "replace_error_vals": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
}
LABEL_POLICY = {1: "spec", 2: "spec", 3: "specmany", 4: "specmany"}
REDSHIFT_MAX = {"cardinal": 2.35, "flagship": 3.0}
DEPTH_WINDOW = (22.4, 22.6)
DEPTH_MIN_ROWS = 50
DEPTH_REFERENCE = {"1yr": 0.043827, "10yr": 0.016916}
DUPLICATE_COLUMNS = (
    "ra", "dec", "mag_u_lsst", "mag_g_lsst", "mag_r_lsst", "mag_i_lsst",
    "mag_z_lsst", "mag_y_lsst", "mag_Y_roman", "mag_J_roman", "mag_H_roman",
)
MODEL_FORMAT = "descpzdc-model"
MODEL_FORMAT_VERSION = 1
SOM_CHUNK = 4096

D_FZB_CONFIG = {
    "basis_system": "cosine",
    "max_basis": 70,
    "trainfrac": 0.75,
    "retrain_full": True,
    "bump": [0.0, 0.3, 31],
    "sharpen": [0.5, 2.5, 101],
    "regression_params": {
        "max_depth": 8,
        "learning_rate": 0.1,
        "n_estimators": 250,
        "objective": "reg:squarederror",
        "n_jobs": 1,
    },
}
D_TPZ_CONFIG = {
    "n_trees": 100,
    "n_random": 1,
    "min_leaf": 5,
    "n_att": 9,
    "tree_strategy": "sklearn",
    "nzbins": 301,
    "sigmafactor": 3.0,
    "rmsfactor": 0.02,
}
D_GPZ_CONFIG = {
    "gpz_method": "VC",
    "n_basis": 100,
    "learn_jointly": True,
    "hetero_noise": True,
    "csl_method": "normal",
    "csl_bin_width": 0.1,
    "pca_decorrelate": True,
    "max_iter": 250,
    "max_attempt": 100,
    "trainfrac": 0.75,
}
D_UGRID = (0.0, 1.3862943611198906, 1001)  # linspace bounds in ln(1 + z)
D_FEATURE_NAMES = (
    "mag_u", "mag_g", "mag_r", "mag_i", "mag_z", "mag_y",
    "u-g", "u-r", "u-i", "u-z", "u-y", "g-r", "g-i", "g-z", "g-y",
    "r-i", "r-z", "r-y", "i-z", "i-y", "z-y",
    "logerr_u", "logerr_g", "logerr_r", "logerr_i", "logerr_z", "logerr_y",
)
D_MOCK_TRAINFRAC = 0.75
_D_TUNE_BATCH = 2048
_D_PREDICTION_BATCH = 2048
_D_SETTING_KEYS = {
    "fzb": {"max_depth", "learning_rate", "n_estimators"},
    "tpz": {"min_leaf", "n_att"},
    "gpz": {"n_basis", "gpz_method"},
}



def derive_seed(*keys: object) -> int:
    """Derive a stable seed from the fixed global seed and ordered keys.

    Arguments
    ---------
    keys
        Values converted to text in their supplied order.

    Returns
    -------
    int
        A seed in the range accepted by the runtime's random generators.
    """
    text = "|".join(str(key) for key in (GLOBAL_SEED, *keys))
    value = 0
    for character in text:
        value = (value * 131 + ord(character)) % (2**31 - 1)
    return value


def d2_seed(task: int, simulation: str, depth: str, estimator: str) -> int:
    """Pair the labelled split and estimator streams across both D2 entries."""
    return derive_seed(
        "inner", task, simulation, depth, LABEL_POLICY[task], "D2", estimator
    )


def read_catalog(path: object) -> dict[str, Array]:
    """Read a flat HDF5 catalogue without reordering its rows.

    Arguments
    ---------
    path
        Path to the catalogue.

    Returns
    -------
    dict
        Root datasets as arrays.

    Raises
    ------
    ValueError
        If a root member is not a row dataset or column lengths differ.
    """
    import os
    
    import h5py
    
    with h5py.File(os.fspath(path), "r") as stream:
        if any(not isinstance(stream[key], h5py.Dataset) for key in stream):
            raise ValueError("catalogue root members must be datasets")
        result = {key: stream[key][...] for key in stream}
    if any(value.ndim == 0 for value in result.values()):
        raise ValueError("catalogue datasets must have a row dimension")
    if len({len(value) for value in result.values()}) > 1:
        raise ValueError("catalogue column lengths differ")
    return result


def fill(mag: Array, err: Array, limits: Array) -> tuple[Array, Array, Array]:
    """Fill non-detections and magnitudes fainter than the supplied limits.

    Arguments
    ---------
    mag, err
        Magnitude and error arrays with matching row and band dimensions.
    limits
        One limiting magnitude per band.

    Returns
    -------
    tuple
        Float64 filled magnitudes, errors and the boolean limited mask.
    """
    import numpy as np
    
    mag = np.asarray(mag, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    limits = np.asarray(limits, dtype=np.float64)
    limited = ~np.isfinite(mag) | (mag > limits)
    mag = np.where(limited, limits, mag)
    err = np.where(limited | ~np.isfinite(err), ONE_SIGMA_ERROR, err)
    return mag, err, limited


def features(catalog: dict[str, Array], depth: str) -> tuple[Array, list[str]]:
    """Build i magnitude and five adjacent Rubin colours.

    Arguments
    ---------
    catalog
        Catalogue containing Rubin magnitude and error columns.
    depth
        The inferred survey depth.

    Returns
    -------
    tuple
        Unstandardised float64 features and their ordered names.

    Raises
    ------
    ValueError
        If any feature is non-finite after filling.
    """
    import numpy as np
    
    mag = np.column_stack([catalog[f"mag_{band}_lsst"] for band in BANDS])
    err = np.column_stack([catalog[f"mag_{band}_lsst_err"] for band in BANDS])
    limits = np.asarray([LIMITS_M1[depth][band] for band in BANDS])
    mag, _, _ = fill(mag, err, limits)
    matrix = np.column_stack([mag[:, 3], mag[:, :-1] - mag[:, 1:]])
    if not np.isfinite(matrix).all():
        raise ValueError("features must be finite")
    return matrix, list(FEATURE_NAMES)


def infer_depth(test: dict[str, Array]) -> str:
    """Infer depth from the median i-band error in the fixed bright window.

    Arguments
    ---------
    test
        Catalogue containing i magnitudes and errors.

    Returns
    -------
    str
        Depth whose reference error is nearest in log space.

    Raises
    ------
    ValueError
        If too few finite window errors exist or their median is not positive.
    """
    import numpy as np
    
    mag = np.asarray(test["mag_i_lsst"], dtype=np.float64)
    err = np.asarray(test["mag_i_lsst_err"], dtype=np.float64)
    selected = (mag > DEPTH_WINDOW[0]) & (mag < DEPTH_WINDOW[1]) & np.isfinite(err)
    if np.count_nonzero(selected) < DEPTH_MIN_ROWS:
        raise ValueError("too few finite i-band errors in the depth window")
    median = float(np.median(err[selected]))
    if median <= 0:
        raise ValueError("the median i-band error must be positive")
    if any(value is None for value in DEPTH_REFERENCE.values()):
        raise ValueError("depth references have not been measured")
    return min(
        DEPTH_REFERENCE,
        key=lambda depth: abs(np.log(median) - np.log(DEPTH_REFERENCE[depth])),
    )


def infer_simulation(train: dict[str, Array]) -> str:
    """Infer simulation from supplied columns and the spectroscopic range.

    Arguments
    ---------
    train
        Training catalogue with supplied redshift information.

    Returns
    -------
    str
        Cardinal, Flagship or unknown, in lower case.
    """
    import numpy as np
    
    if "redshift_manyband" in train:
        return "cardinal" if "DESI_BGS" in train else "flagship"
    redshift = np.asarray(train["redshift"], dtype=np.float64)
    finite = redshift[np.isfinite(redshift)]
    if len(finite):
        return "flagship" if finite.max() > REDSHIFT_MAX["cardinal"] else "cardinal"
    return "unknown"


def labels(
    train: dict[str, Array], policy: str, zmax: float
) -> tuple[Array, Array]:
    """Select supplied spectroscopic and, when allowed, many-band labels.

    Arguments
    ---------
    train
        Training catalogue containing redshift columns.
    policy
        Either spec or specmany.
    zmax
        Largest allowed many-band redshift.

    Returns
    -------
    tuple
        Float64 labels and the boolean labelled mask.

    Raises
    ------
    ValueError
        If the policy is unknown.
    """
    import numpy as np
    
    if policy not in ("spec", "specmany"):
        raise ValueError(f"unknown label policy {policy!r}")
    spec = np.asarray(train["redshift"], dtype=np.float64)
    keep = np.isfinite(spec)
    redshift = np.where(keep, spec, np.nan)
    if policy == "specmany" and "redshift_manyband" in train:
        many = np.asarray(train["redshift_manyband"], dtype=np.float64)
        supplied = ~keep & np.isfinite(many) & (many >= 0) & (many <= zmax)
        redshift = np.where(supplied, many, redshift)
        keep = keep | supplied
    return redshift, keep


def _duplicate_rows(catalog: dict[str, Array]) -> Array:
    """Return canonical float32 position and photometry bit patterns.

    Arguments
    ---------
    catalog
        Catalogue containing every duplicate-comparison column.

    Returns
    -------
    ndarray
        Unsigned integer rows suitable for an exact join.
    """
    import numpy as np
    
    rows = np.asarray(
        np.column_stack([catalog[column] for column in DUPLICATE_COLUMNS]),
        dtype=np.float32,
    )
    rows[np.isnan(rows)] = np.float32(np.nan)
    rows[rows == 0] = np.float32(0.0)
    return np.ascontiguousarray(rows).view(np.uint32)


def duplicate_mask(train: dict[str, Array], test: dict[str, Array]) -> Array:
    """Identify training rows with identical test position and photometry.

    Arguments
    ---------
    train, test
        Catalogues compared without transferring any labels.

    Returns
    -------
    ndarray
        Boolean mask in training-file order.
    """
    import numpy as np
    
    test_rows = _duplicate_rows(test)
    train_rows = _duplicate_rows(train)
    _, inverse = np.unique(
        np.vstack([test_rows, train_rows]), axis=0, return_inverse=True
    )
    inverse = inverse.ravel()
    return np.isin(inverse[len(test_rows):], inverse[:len(test_rows)])


def groups(train: dict[str, Array]) -> Array:
    """Group shared object IDs and equal positions transitively.

    Arguments
    ---------
    train
        Catalogue containing object_id, ra and dec.

    Returns
    -------
    ndarray
        Int64 group identifiers numbered by first appearance.
    """
    import numpy as np
    
    object_id = np.asarray(train["object_id"])
    _, same_id = np.unique(object_id, return_inverse=True)
    same_id = same_id.ravel()
    position = np.column_stack([
        np.asarray(train["ra"], dtype=np.float64),
        np.asarray(train["dec"], dtype=np.float64),
    ])
    _, same_position = np.unique(position, axis=0, return_inverse=True)
    same_position = same_position.ravel()
    label = np.arange(len(object_id), dtype=np.int64)
    while True:
        previous = label.copy()
        for inverse in (same_id, same_position):
            minima = np.full(len(label), len(label), dtype=np.int64)
            np.minimum.at(minima, inverse, label)
            label = minima[inverse]
        if np.array_equal(previous, label):
            break
    return np.unique(label, return_inverse=True)[1].ravel().astype(np.int64)


def grouped_split(
    group: Array, trainfrac: float, seed: int
) -> tuple[Array, Array]:
    """Split permuted groups without separating linked training rows.

    Arguments
    ---------
    group
        One group identifier per training row.
    trainfrac
        Fraction used for fitting, rounded to the nearest row target.
    seed
        Fixed random-generator seed.

    Returns
    -------
    tuple
        Fit and tune row indices in permuted group order.
    """
    import numpy as np
    
    unique, inverse = np.unique(group, return_inverse=True)
    inverse = inverse.ravel()
    ntrain = round(len(group) * trainfrac)
    permutation = np.random.default_rng(seed).permutation(len(unique))
    size = np.bincount(inverse)
    rank = np.empty(len(size), dtype=np.int64)
    rank[permutation] = np.arange(len(size))
    group_fit = np.zeros(len(size), dtype=bool)
    order = np.argsort(rank[inverse], kind="stable")
    before = np.concatenate([[0], np.cumsum(size[permutation])[:-1]])
    group_fit[permutation] = before < ntrain
    member = group_fit[inverse[order]]
    return order[member], order[~member]


def _basis(best: Array, nz: int, basis_system: str) -> Array:
    """Evaluate the retained basis on the unit-box grid.

    Arguments
    ---------
    best
        Indices of retained basis functions.
    nz
        Number of redshift grid points.
    basis_system
        FlexCode basis-system name.

    Returns
    -------
    ndarray
        Basis values with one column per retained index.
    """
    from flexcode.basis_functions import evaluate_basis
    from flexcode.helpers import make_grid
    
    return evaluate_basis(
        make_grid(nz, 0.0, 1.0), int(best.max()) + 1, basis_system
    )[:, best]


def fzb_train(
    x_fit: Array,
    z_fit: Array,
    x_tune: Array,
    z_tune: Array,
    x_all: Array,
    z_all: Array,
    config: dict,
) -> dict:
    """Fit, tune in redshift units and refit the fixed FlexZBoost recipe.

    Arguments
    ---------
    x_fit, z_fit, x_tune, z_tune, x_all, z_all
        Fit, inner-tuning and full labelled feature/label arrays.
    config
        Fixed FlexCode and post-processing configuration.

    Returns
    -------
    dict
        Portable booster bytes, basis indices, tuning details and timings.
    """
    import copy
    import time
    
    import flexcode
    import numpy as np
    from flexcode.helpers import make_grid
    from flexcode.loss_functions import cde_loss
    from flexcode.post_processing import normalize, remove_bumps, sharpen
    from flexcode.regression_models import XGBoost
    
    # Fit the basis regressions, then select basis indices with stock tuning.
    zmin, zmax, nz = ZGRID
    model = flexcode.FlexCodeModel(
        XGBoost,
        max_basis=config["max_basis"],
        basis_system=config["basis_system"],
        z_min=zmin,
        z_max=zmax,
        regression_params=copy.deepcopy(config["regression_params"]),
    )
    started = time.perf_counter()
    model.fit(x_fit, z_fit)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    model.tune(x_tune, z_tune)
    best = np.asarray(model.best_basis, dtype=np.int64)
    fallback = not bool(best.size)
    if fallback:
        best = np.arange(config["max_basis"], dtype=np.int64)
    coefs = model.model.predict(x_tune)[:, best]
    base = np.matmul(coefs, _basis(best, nz, config["basis_system"]).T)
    normalize(base)
    
    # Match RAIL's sequential bump/sharpen search in physical redshift units.
    z_grid = make_grid(nz, zmin, zmax)
    bump_grid = np.linspace(*config["bump"])
    bump_losses = []
    for threshold in bump_grid:
        candidate = base.copy()
        remove_bumps(candidate, threshold)
        candidate /= zmax - zmin
        bump_losses.append(cde_loss(candidate, z_grid, z_tune))
    bump = float(bump_grid[bump_losses.index(min(bump_losses))])
    base2 = base.copy()
    remove_bumps(base2, bump)
    sharpen_grid = np.linspace(*config["sharpen"])
    sharpen_losses = []
    for alpha in sharpen_grid:
        candidate = base2.copy()
        sharpen(candidate, alpha)
        candidate /= zmax - zmin
        sharpen_losses.append(cde_loss(candidate, z_grid, z_tune))
    alpha = float(sharpen_grid[sharpen_losses.index(min(sharpen_losses))])
    tune_seconds = time.perf_counter() - started
    
    # Preserve the original file order for the optional full refit.
    started = time.perf_counter()
    if config["retrain_full"]:
        model.fit(x_all, z_all)
    refit_seconds = time.perf_counter() - started
    boosters = [
        bytes(model.model.models.estimators_[int(index)].get_booster().save_raw(
            raw_format="ubj"
        ))
        for index in best
    ]
    return {
        "boosters": boosters,
        "best_basis": best,
        "best_basis_fallback": fallback,
        "max_basis": config["max_basis"],
        "basis_system": config["basis_system"],
        "zgrid": ZGRID,
        "bump_threshold": bump,
        "sharpen_alpha": alpha,
        "bump_grid": np.asarray(bump_grid, dtype=np.float64),
        "bump_losses": np.asarray(bump_losses, dtype=np.float64),
        "sharpen_grid": np.asarray(sharpen_grid, dtype=np.float64),
        "sharpen_losses": np.asarray(sharpen_losses, dtype=np.float64),
        "n_fit": len(x_fit),
        "n_tune": len(x_tune),
        "n_all": len(x_all),
        "timings": {"fit": fit_seconds, "tune": tune_seconds, "refit": refit_seconds},
    }


def fzb_predict(model: dict, x: Array) -> Array:
    """Predict finite non-negative densities from portable booster bytes.

    Arguments
    ---------
    model
        Portable FlexZBoost payload returned by fzb_train.
    x
        Feature matrix in the recorded feature order.

    Returns
    -------
    ndarray
        Float64 densities normalised on the recorded redshift grid.
    """
    import numpy as np
    import xgboost
    from flexcode.post_processing import normalize, remove_bumps, sharpen
    
    best = np.asarray(model["best_basis"], dtype=np.int64)
    zmin, zmax, nz = model["zgrid"]
    coefs = np.empty((len(x), len(best)), dtype=np.float32)
    for index, raw in enumerate(model["boosters"]):
        booster = xgboost.Booster()
        booster.load_model(bytearray(raw))
        coefs[:, index] = booster.inplace_predict(x)
    cdes = np.matmul(coefs, _basis(best, nz, model["basis_system"]).T)
    normalize(cdes)
    remove_bumps(cdes, model["bump_threshold"])
    sharpen(cdes, model["sharpen_alpha"])
    cdes /= zmax - zmin
    
    grid = np.linspace(*ZGRID)
    values = np.where(np.isfinite(cdes), np.clip(cdes, 0, None), 0)
    norm = np.trapezoid(values, grid, axis=1)
    empty = ~(norm > 0)
    values[empty] = 1.0
    norm[empty] = np.trapezoid(values[empty], grid, axis=1)
    return values / norm[:, None]


def _profile_columns(profile: str) -> tuple[str, ...]:
    """Name the magnitude columns in the profile's band order."""
    if not isinstance(profile, str) or profile not in PROFILE_BANDS:
        raise ValueError(f"unknown photometry profile {profile!r}")
    return tuple(
        f"mag_{band}_lsst" if band in BANDS else f"mag_{band}_roman"
        for band in PROFILE_BANDS[profile]
    )


def photometry(
    catalog: dict[str, Array], depth: str, profile: str = "lsst",
) -> tuple[Array, Array]:
    """Fill magnitude and error columns for the selected survey bands.

    Arguments
    ---------
    catalog
        Native catalogue columns in file order.
    depth, profile
        Survey depth and ordered photometry profile.

    Returns
    -------
    tuple
        Float64 filled magnitudes and errors in the profile's band order.
    """
    import numpy as np
    
    columns = _profile_columns(profile)
    mag = np.column_stack([catalog[name] for name in columns])
    err = np.column_stack([catalog[f"{name}_err"] for name in columns])
    limits = [PROFILE_LIMITS[profile][depth][band] for band in PROFILE_BANDS[profile]]
    mag, err, _ = fill(mag, err, limits)
    return mag, err


def d_features(
    catalog: dict[str, Array], depth: str, profile: str = "lsst",
) -> tuple[Array, list[str]]:
    """Build the D recipes' ordered float64 photometry features.

    Arguments
    ---------
    catalog
        Native magnitude and error columns in file order.
    depth, profile
        Observing depth and photometry profile for the one-sigma limits.

    Returns
    -------
    tuple
        Filled magnitudes, pair colours, log10 errors and ordered names.

    Raises
    ------
    ValueError
        If the profile is unknown or a feature is non-finite.
    """
    from itertools import combinations
    
    import numpy as np
    
    magnitude, error = photometry(catalog, depth, profile)
    bands = PROFILE_BANDS[profile]
    first, second = zip(*combinations(range(len(bands)), 2), strict=True)
    colours = magnitude[:, first] - magnitude[:, second]
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.column_stack((magnitude, colours, np.log10(error)))
    if not np.isfinite(result).all():
        raise ValueError("estimation features must be finite")
    names = [f"mag_{band}" for band in bands]
    names.extend(f"{a}-{b}" for a, b in combinations(bands, 2))
    names.extend(f"logerr_{band}" for band in bands)
    return result, names


def _d_to_u(z: Array) -> Array:
    """Map redshift to u = ln(1 + z)."""
    import numpy as np
    
    return np.log1p(np.asarray(z, dtype=np.float64))


def _d_normalize_pdf(pdfs: Array, grid: Array) -> Array:
    """Normalize finite, non-negative densities along their last axis.

    Arguments
    ---------
    pdfs
        One or more densities evaluated at the grid points.
    grid
        Coordinates along which the integrals are computed.

    Returns
    -------
    Array
        Float64 densities with unit trapezoidal integrals.

    Raises
    ------
    ValueError
        If the input contains invalid density values or integrals.
    """
    import numpy as np
    
    values = np.asarray(pdfs, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("PDF values must be finite and non-negative")
    normalisation = np.trapezoid(values, grid, axis=-1)[..., None]
    if not np.isfinite(normalisation).all() or np.any(normalisation <= 0):
        raise ValueError("PDF integrals must be finite and positive")
    return values / normalisation


def _d_cell_averages(values: Array, grid: Array, zgrid: Array) -> Array:
    """Integrate the piecewise-linear u densities over redshift cells."""
    import numpy as np
    
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("PDF values must be finite and non-negative")
    
    z_edges = np.concatenate((zgrid[:1], (zgrid[:-1] + zgrid[1:]) / 2, zgrid[-1:]))
    u_edges = _d_to_u(z_edges).clip(grid[0], grid[-1])
    knots = np.union1d(grid, u_edges)
    edge_index = np.searchsorted(knots, u_edges)
    nonempty = np.diff(edge_index) > 0
    averages = np.zeros((len(values), len(zgrid)), dtype=np.float64)
    if nonempty.any():
        start, stop = edge_index[0], edge_index[-1]
        knots = knots[start:stop + 1]
        sampled = np.stack([np.interp(knots, grid, row) for row in values])
        segments = (sampled[:, :-1] + sampled[:, 1:]) * (np.diff(knots) / 2)
        # Each segment ends at an original grid point or an output cell edge.
        mass = np.add.reduceat(segments, edge_index[:-1][nonempty] - start, axis=1)
        averages[:, nonempty] = mass / np.diff(z_edges)[nonempty]
    return averages


def d_to_z_pdf(pdfs: Array, grid: "Array | None" = None) -> tuple[Array, int]:
    """Interpolate densities in u, apply the Jacobian and normalise in z.

    Arguments
    ---------
    pdfs
        One or more densities evaluated in u along their last axis.
    grid
        Strictly increasing grid corresponding to the input densities.

    Returns
    -------
    tuple
        Normalised redshift densities and the number of integrated rows.

    Raises
    ------
    ValueError
        If the input grid is invalid or a density cannot be normalised.
    """
    import numpy as np
    
    values = np.asarray(pdfs, dtype=np.float64)
    grid = np.linspace(*D_UGRID) if grid is None else np.asarray(grid, dtype=np.float64)
    zgrid = np.linspace(*ZGRID)
    if (
        grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
        or np.any(np.diff(grid) <= 0) or values.shape[-1:] != grid.shape
    ):
        raise ValueError("density arrays must match a strictly increasing finite grid")
    
    target = _d_to_u(zgrid)
    upper = np.searchsorted(grid, target).clip(1, len(grid) - 1)
    lower = upper - 1
    fraction = (target - grid[lower]) / (grid[upper] - grid[lower])
    fraction = fraction.clip(0, 1)
    interpolated = values[..., lower] * (1 - fraction) + values[..., upper] * fraction
    interpolated[..., (target < grid[0]) | (target > grid[-1])] = 0
    density = interpolated / (1 + zgrid)
    fallback = np.asarray(np.all(density == 0, axis=-1))
    if fallback.any():
        density[fallback] = _d_cell_averages(values[fallback], grid, zgrid)
    return _d_normalize_pdf(density, zgrid), int(np.count_nonzero(fallback))


def _d_choose(
    coefs: Array,
    basis: Array,
    labels: Array,
    grid: Array,
    candidates: Array,
    process: object,
    *,
    bump: float | None = None,
) -> tuple[float, float]:
    """Minimise the mean CDE loss across row batches in candidate order."""
    import numpy as np
    from flexcode.loss_functions import cde_loss
    from flexcode.post_processing import normalize, remove_bumps
    
    losses = np.zeros(len(candidates), dtype=np.float64)
    span = float(np.ptp(grid))
    for start in range(0, len(labels), _D_TUNE_BATCH):
        stop = min(start + _D_TUNE_BATCH, len(labels))
        base = coefs[start:stop] @ basis.T
        normalize(base)
        if bump is not None:
            remove_bumps(base, bump)
        for index, value in enumerate(candidates):
            density = base.copy()
            process(density, value)
            density /= span
            losses[index] += (stop - start) * cde_loss(
                density, grid, labels[start:stop]
            )
    if not np.isfinite(losses).all():
        raise RuntimeError("FlexZBoost tuning produced a non-finite CDE loss")
    best = int(np.argmin(losses))
    return float(candidates[best]), float(losses[best] / len(labels))


def _d_fzb_train(
    x: Array, z: Array, fit: Array, tune: Array, seed: int, config: dict,
) -> dict:
    """Fit portable FlexZBoost boosters and tune in log-redshift coordinates."""
    from collections.abc import Iterator
    from contextlib import contextmanager
    from copy import deepcopy
    from time import perf_counter
    
    import numpy as np
    from flexcode import FlexCodeModel
    from flexcode.helpers import make_grid
    from flexcode.post_processing import remove_bumps, sharpen
    from flexcode.regression_models import XGBoost
    
    timings = {}
    
    @contextmanager
    def stage(name: str) -> Iterator[None]:
        started = perf_counter()
        yield
        timings[name] = perf_counter() - started
    
    x = np.asarray(x)
    z = np.asarray(z, dtype=np.float64)
    if x.ndim != 2 or z.shape != (len(x),) or not len(fit) or not len(tune):
        raise ValueError("FlexZBoost needs a feature matrix and nonempty fit and tune")
    parameters = deepcopy(config["regression_params"])
    coordinates = _d_to_u(z)
    minimum, maximum, points = D_UGRID
    parameters["random_state"] = seed
    grid = make_grid(points, minimum, maximum)
    model = FlexCodeModel(
        XGBoost,
        max_basis=config["max_basis"],
        basis_system=config["basis_system"],
        z_min=minimum,
        z_max=maximum,
        regression_params=parameters,
    )
    x_tune = x[tune]
    y_tune = coordinates[tune]
    
    with stage("fit"):
        model.fit(x[fit], coordinates[fit])
    with stage("basis_selection"):
        model.tune(x_tune, y_tune)
        best = np.asarray(model.best_basis, dtype=np.int64)
        if not best.size:
            best = np.arange(config["max_basis"], dtype=np.int64)
        coefs = model.model.predict(x_tune)[:, best]
        basis = _basis(best, points, config["basis_system"])
    bump_grid = np.linspace(*config["bump"])
    sharpen_grid = np.linspace(*config["sharpen"])
    with stage("bump"):
        bump, _ = _d_choose(coefs, basis, y_tune, grid, bump_grid, remove_bumps)
    with stage("sharpen"):
        alpha, loss = _d_choose(
            coefs, basis, y_tune, grid, sharpen_grid, sharpen, bump=bump
        )
    
    del coefs, x_tune
    if config["retrain_full"]:
        with stage("refit"):
            model.fit(x, coordinates)
    boosters = [
        bytes(model.model.models.estimators_[int(index)].get_booster().save_raw(
            raw_format="ubj"
        ))
        for index in best
    ]
    return {
        "boosters": boosters,
        "best_basis": best,
        "basis_kept": len(best),
        "basis_system": config["basis_system"],
        "max_basis": config["max_basis"],
        "ugrid": D_UGRID,
        "bump_threshold": bump,
        "sharpen_alpha": alpha,
        "bump_at_edge": bool(bump in bump_grid[[0, -1]]),
        "sharpen_at_edge": bool(alpha in sharpen_grid[[0, -1]]),
        "cde_loss": loss,
        "n_fit": len(fit),
        "n_tune": len(tune),
        "n_all": len(x),
        "timings": timings,
    }


def _d_fzb_booster(raw: bytes) -> object:
    """Load one retained FlexZBoost booster."""
    import xgboost
    
    booster = xgboost.Booster()
    booster.load_model(bytearray(raw))
    return booster


def _d_fzb_predict(
    model: dict, x: Array, boosters: list | None = None,
) -> tuple[Array, int]:
    """Predict log-redshift densities and convert to the runtime redshift grid."""
    import numpy as np
    from flexcode.post_processing import normalize, remove_bumps, sharpen
    
    if len(x) == 0:
        return np.empty((0, ZGRID[2]), dtype=np.float64), 0
    best = np.asarray(model["best_basis"], dtype=np.int64)
    coefs = np.empty((len(x), len(model["boosters"])), dtype=np.float32)
    loaded = (
        (_d_fzb_booster(raw) for raw in model["boosters"])
        if boosters is None else boosters
    )
    for index, booster in enumerate(loaded):
        coefs[:, index] = booster.inplace_predict(x)
    minimum, maximum, points = model["ugrid"]
    density = coefs @ _basis(best, points, model["basis_system"]).T
    normalize(density)
    remove_bumps(density, model["bump_threshold"])
    sharpen(density, model["sharpen_alpha"])
    density /= maximum - minimum
    return d_to_z_pdf(density, np.linspace(minimum, maximum, points))


def _tpz_d_train(
    x: Array, z: Array, seed: int, config: dict, *, record_count: bool = False,
) -> dict:
    """Fit the seeded TPZlite bootstrap ensemble on default features."""
    import random
    from collections.abc import Iterator
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice
    from os import environ
    
    import numpy as np
    from sklearn.tree import DecisionTreeRegressor
    
    if config["tree_strategy"] != "sklearn" or config["n_random"] != 1:
        raise ValueError("TPZ requires sklearn trees and n_random=1")
    if len(x) != len(z) or not len(x):
        raise ValueError("TPZ requires one redshift per feature row")
    features = np.asarray(x, dtype=np.float32, order="C")
    labels = _d_to_u(z)
    n_att = min(config["n_att"], features.shape[1])
    n_trees = config["n_trees"]
    workers = min(n_trees, int(environ.get("LOKY_MAX_CPU_COUNT", "1")))
    
    def resamples() -> Iterator[tuple[Array, int]]:
        bootstrap = random.Random(derive_seed("tpz", "bootstrap", seed))
        rng = np.random.default_rng(derive_seed("tpz", "trees", seed))
        n = len(features)
        for _ in range(n_trees):
            indices = np.fromiter(
                (bootstrap.randint(0, n - 1) for _ in range(n)),
                dtype=np.intp,
                count=n,
            )
            yield indices, int(rng.integers(low=0, high=25000, size=1)[0])
    
    def fit(sample: tuple[Array, int]) -> DecisionTreeRegressor:
        indices, tree_seed = sample
        tree = DecisionTreeRegressor(
            random_state=tree_seed, min_samples_leaf=config["min_leaf"],
            max_features=n_att,
        )
        return tree.fit(features[indices], labels[indices])
    
    samples = resamples()
    trees = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in range(0, n_trees, workers):
            trees.extend(pool.map(fit, list(islice(samples, workers))))
    payload = {
        "trees": trees,
        "zmin": D_UGRID[0],
        "zmax": D_UGRID[1],
        "nzbins": config["nzbins"],
        "sigmafactor": config["sigmafactor"],
        "rmsfactor": config["rmsfactor"],
    }
    if record_count:
        payload["n_all"] = len(features)
    return payload


def _tpz_d_predict(model: dict, x: Array) -> tuple[Array, int]:
    """Bin and smooth TPZlite predictions and convert them to redshift."""
    from types import SimpleNamespace
    
    import numpy as np
    import qp
    from rail.estimation.algos.mlz_utils import analysis
    
    pars = SimpleNamespace(
        zmin=model["zmin"], zmax=model["zmax"], nzbins=model["nzbins"],
        sigmafactor=model["sigmafactor"], rmsfactor=model["rmsfactor"],
    )
    estimator = analysis.GetPz_short(pars)
    u_centres = estimator.zfine2[estimator.wzin]
    features = np.asarray(x, dtype=np.float32, order="C")
    rows = np.arange(len(features))
    counts = np.zeros((len(features), estimator.Nbins))
    density = np.empty((len(features), len(u_centres)))
    for tree in model["trees"]:
        prediction = tree.predict(features)
        bins = np.floor(prediction / estimator.resz).astype(np.intp)
        # The rightmost bin includes the upper endpoint of the support.
        bins = np.minimum(bins, estimator.Nbins - 1)
        counts[rows, bins] += 1
    grid = np.linspace(*D_UGRID)
    with np.errstate(divide="ignore", invalid="ignore"):
        for row, histogram in enumerate(counts):
            _, density[row] = estimator.get_pdf(histogram)
        ensemble = qp.Ensemble(qp.interp, data=dict(xvals=u_centres, yvals=density))
        pdfs = np.asarray(ensemble.pdf(grid), dtype=np.float64)
    if not np.isfinite(pdfs).all() or np.any(pdfs.sum(axis=1) <= 0):
        raise RuntimeError("TPZ density rows must be finite with a positive sum")
    return d_to_z_pdf(pdfs)


def _gpz_d_train(
    x: Array, z: Array, fit: Array, tune: Array, seed: int, config: dict,
    *, record_count: bool = False,
) -> dict:
    """Fit GPz on rank-reduced default features with the grouped split."""
    from contextlib import redirect_stdout
    from io import TextIOBase
    
    import numpy as np
    from rail.estimation.algos._gpz_util import GP, getOmega
    
    class Discard(TextIOBase):
        """Suppress GPz iteration diagnostics."""
    
        def write(self, text: str) -> int:
            return len(text)
    
    fit = np.asarray(fit, dtype=np.intp)
    tune = np.asarray(tune, dtype=np.intp)
    if fit.ndim != 1 or tune.ndim != 1 or not len(fit) or not len(tune):
        raise ValueError("GPz requires nonempty one-dimensional fit and tune indices")
    members = np.sort(np.concatenate([fit, tune]))
    if (
        len(x) != len(z) or np.any(members[1:] == members[:-1])
        or members[0] < 0 or members[-1] >= len(x)
    ):
        raise ValueError("GPz fit and tune rows must be distinct row indices")
    
    x_fit = x[fit]
    centre = x_fit.mean(axis=0)
    _, singular, right = np.linalg.svd(x_fit - centre, full_matrices=False)
    keep = singular > 1e-10 * singular[0]
    if not np.any(keep):
        raise ValueError("GPz requires at least one nonconstant feature direction")
    components = right[keep]
    projected = (x[members] - centre) @ components.T
    labels = _d_to_u(z[members])[:, None]
    training = np.zeros(len(members), dtype=bool)
    training[np.searchsorted(members, fit)] = True
    omega = getOmega(
        labels, method=config["csl_method"], binWidth=config["csl_bin_width"],
    )
    core = GP(
        config["n_basis"],
        method=config["gpz_method"],
        joint=config["learn_jointly"],
        heteroscedastic=config["hetero_noise"],
        decorrelate=config["pca_decorrelate"],
        seed=derive_seed("gpz", seed),
    )
    core.init(projected, labels, omega=omega, training=training)
    with redirect_stdout(Discard()):
        core.train(
            projected,
            labels,
            omega=omega,
            training=training,
            validation=~training,
            maxIter=config["max_iter"],
            maxAttempts=config["max_attempt"],
        )
    payload = {"core": core, "centre": centre, "components": components}
    if record_count:
        # Projected includes precisely the fit and validation members sent to GPz.
        payload["n_all"] = len(projected)
    return payload


def _gpz_d_predict(model: dict, x: Array) -> tuple[Array, int]:
    """Evaluate the predictive Gaussian and convert it to redshift."""
    import numpy as np
    
    mean, variance, _, _, _ = model["core"].predict(
        (x - model["centre"]) @ model["components"].T
    )
    mean = np.asarray(mean).reshape(-1)
    variance = np.asarray(variance).reshape(-1)
    ugrid = np.linspace(*D_UGRID)
    zgrid = np.linspace(*ZGRID)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        distance = (ugrid - mean[:, None]) ** 2
        # A per-row scale leaves the normalised Gaussian unchanged.
        distance -= distance.min(axis=1, keepdims=True)
        density = np.exp(-0.5 * (distance / variance[:, None]))
    targets = _d_to_u(zgrid)
    right = np.clip(np.searchsorted(ugrid, targets), 1, len(ugrid) - 1)
    left = right - 1
    support = np.unique(np.r_[
        left[targets < ugrid[right]], right[targets > ugrid[left]],
    ])
    fallback = (
        ~np.isfinite(mean) | ~np.isfinite(variance) | (variance <= 0)
        | ~np.isfinite(density).all(axis=1)
        | (density[:, support].max(axis=1) < np.finfo(float).tiny)
    )
    density[fallback] = 1.0
    pdfs, integrated = d_to_z_pdf(density)
    if np.any(fallback):
        clipped = np.clip(np.nan_to_num(mean[fallback]), ugrid[0], ugrid[-1])
        nearest = np.argmin(np.abs(zgrid - np.expm1(clipped)[:, None]), axis=1)
        point_mass = np.zeros((len(nearest), len(zgrid)))
        point_mass[np.arange(len(nearest)), nearest] = 1.0
        pdfs[fallback] = _d_normalize_pdf(point_mass, zgrid)
    return pdfs, integrated + int(np.count_nonzero(fallback))


def _d_configuration(estimator: str, setting: dict[str, object] | None) -> dict:
    """Apply menu overrides to a copy of the default estimator configuration."""
    from copy import deepcopy
    
    if setting is not None and (
        not isinstance(setting, dict) or setting.keys() - _D_SETTING_KEYS[estimator]
    ):
        raise ValueError(f"{estimator}: invalid setting keys")
    reference = {"fzb": D_FZB_CONFIG, "tpz": D_TPZ_CONFIG, "gpz": D_GPZ_CONFIG}
    config = deepcopy(reference[estimator])
    target = config["regression_params"] if estimator == "fzb" else config
    target.update(setting or {})
    return config


def d_tuned(model: dict) -> dict[str, object]:
    """Return the tuned values of a D0 or D1 model in the runner's layout."""
    estimator = model.get("estimator", "fzb")
    payload = model[estimator]
    if estimator == "fzb":
        return {
            "n_basis_kept": len(payload["best_basis"]),
            **{name: payload[name] for name in (
                "bump_threshold", "sharpen_alpha", "bump_at_edge",
                "sharpen_at_edge", "cde_loss",
            )},
        }
    if estimator == "tpz":
        trees = payload["trees"]
        return {
            "n_trees": len(trees),
            "min_leaf": trees[0].min_samples_leaf,
            "n_att": int(trees[0].max_features_),
        }
    config = model["configuration"]
    return {
        "rank": len(payload["components"]),
        "n_basis": config["n_basis"],
        "gpz_method": config["gpz_method"],
    }


def _d_predict(model: dict, x: Array) -> tuple[Array, int]:
    """Predict in the runner's batches for configured D models."""
    from functools import partial
    
    import numpy as np
    
    estimator = model.get("estimator", "fzb")
    payload = model[estimator]
    if estimator == "fzb":
        if "setting" not in model:
            return _d_fzb_predict(payload, x)
        boosters = [_d_fzb_booster(raw) for raw in payload["boosters"]]
        predict = partial(_d_fzb_predict, payload, boosters=boosters)
    else:
        predict = partial({"tpz": _tpz_d_predict, "gpz": _gpz_d_predict}[estimator], payload)
    pdfs = np.empty((len(x), ZGRID[2]), dtype=np.float64)
    fallback = 0
    for start in range(0, len(x), _D_PREDICTION_BATCH):
        batch = slice(start, min(start + _D_PREDICTION_BATCH, len(x)))
        pdfs[batch], count = predict(x[batch])
        fallback += count
    return pdfs, fallback


def _stack_photometry(
    subset: dict[str, Array], mocks: list[dict], depth: str, zmax: float
) -> tuple[Array, Array, Array]:
    """Stack training and kept mock photometry in the augmentation's row order.

    Arguments
    ---------
    subset, mocks
        Selected training rows and validated ordered mock inputs.
    depth, zmax
        Depth inferred from the test catalogue and the mock redshift bound.

    Returns
    -------
    tuple
        Filled magnitudes, errors and redshifts of the stacked rows.
    """
    import numpy as np
    
    mag, err = photometry(subset, depth)
    mags, errs = [mag], [err]
    redshifts = [labels(subset, "specmany", zmax)[0]]
    for mock in mocks:
        catalog = mock["catalog"]
        redshift = np.asarray(catalog["redshift"], dtype=np.float64)
        keep = np.isfinite(redshift) & (redshift > 0) & (redshift <= zmax)
        kept = {name: np.asarray(catalog[name])[keep] for name in (
            column for band in BANDS
            for column in (f"mag_{band}_lsst", f"mag_{band}_lsst_err")
        )}
        mag, err = photometry(kept, depth)
        mags.append(mag)
        errs.append(err)
        redshifts.append(redshift[keep])
    return (
        np.concatenate(mags, axis=0), np.concatenate(errs, axis=0),
        np.concatenate(redshifts),
    )


def _rail_limits(depth: str) -> dict[str, float]:
    """Return RAIL's per-band magnitude limits for one runtime depth.

    Arguments
    ---------
    depth
        Either 1yr or 10yr.

    Returns
    -------
    dict
        The limits that features uses, keyed by RAIL band column.

    Raises
    ------
    ValueError
        If the depth is unknown.
    """
    if depth not in ("1yr", "10yr"):
        raise ValueError("depth must be 1yr or 10yr")
    return {f"mag_{band}_lsst": LIMITS_M1[depth][band] for band in BANDS}


def _rail_table(mag: Array, err: Array, config: dict) -> dict[str, Array]:
    """Copy filled photometry into RAIL's named band and error columns.

    Arguments
    ---------
    mag, err
        Filled magnitudes and errors, one column per band in BANDS order.
    config
        TPZ or GPz configuration naming the columns.

    Returns
    -------
    dict
        Independent float64 columns, each band followed by its error.

    Raises
    ------
    ValueError
        If the photometry does not have one column per band.
    """
    import numpy as np
    
    mag = np.asarray(mag, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    if mag.ndim != 2 or mag.shape[1] != len(BANDS) or err.shape != mag.shape:
        raise ValueError("photometry must have one column per band")
    table = {}
    for index, (band, error) in enumerate(
        zip(config["bands"], config["err_bands"], strict=True)
    ):
        table[band] = mag[:, index].copy()
        table[error] = err[:, index].copy()
    return table


def tpz_train(mag: Array, err: Array, z: Array, seed: int, *, depth: str) -> dict:
    """Train RAIL's TPZlite trees on filled rows with three seeded generators.

    Arguments
    ---------
    mag, err
        Filled magnitudes and errors, one column per band in BANDS order.
    z
        One training redshift per row.
    seed
        Model seed from which the bootstrap, realisation and tree seeds derive.
    depth
        Survey depth whose feature limits become RAIL's mag_limits.

    Returns
    -------
    dict
        RAIL's TPZlite model dictionary.

    Raises
    ------
    ValueError
        If the depth, photometry shape or tree strategy is invalid.
    """
    import copy
    import random
    import types
    
    import numpy as np
    from rail.estimation.algos.mlz_utils import data
    from rail.estimation.algos.tpz_lite import make_index_dict
    from sklearn.tree import DecisionTreeRegressor
    
    config = copy.deepcopy(TPZ_CONFIG)
    if config["tree_strategy"] != "sklearn":
        raise ValueError("TPZ uses sklearn decision trees")
    mag_limits = _rail_limits(depth)
    redshift_col = config["redshift_col"]
    training_data = _rail_table(mag, err, config)
    training_data[redshift_col] = np.array(z, dtype=np.float64)
    state = random.getstate()
    try:
        # TPZliteInformer.run without MPI, with its three generators seeded.
        random.seed(derive_seed("tpz", "bootstrap", seed))
        rng = np.random.default_rng(seed=derive_seed("tpz", "trees", seed))
        err_dict = {redshift_col: None}
        for band, error in zip(config["bands"], config["err_bands"], strict=True):
            err_dict[band] = error
        for bandname, errname in err_dict.items():
            if bandname == redshift_col:
                continue
            magmask = np.isclose(training_data[bandname], config["nondetect_val"])
            errmask = np.isclose(training_data[errname], config["nondetect_val"])
            detmask = np.logical_or(magmask, errmask)
            training_data[bandname][detmask] = mag_limits[bandname]
            training_data[errname][detmask] = 1.0
        pars = types.SimpleNamespace(
            **config, mag_limits=mag_limits, keyatt=redshift_col,
            atts=config["bands"],
        )
        trainkeys = pars.bands + pars.err_bands
        trainkeys.append(redshift_col)
        npdata = np.zeros([len(trainkeys), len(training_data[redshift_col])])
        for ii, key in enumerate(trainkeys):
            npdata[ii] = training_data[key]
        train_att_dict = make_index_dict(err_dict, trainkeys)
        traindata = data.catalog(
            pars, npdata.T, trainkeys, pars.atts, train_att_dict,
            rng=np.random.default_rng(derive_seed("tpz", "realisations", seed)),
        )
        if pars.n_random > 1:
            traindata.make_random(ntimes=int(pars.n_random))
        ntot = int(pars.n_random * pars.n_trees)
        treedict = {}
        for kss in range(ntot):
            if pars.n_random > 1:
                ir = kss // int(pars.n_trees)
                if ir != 0:
                    traindata.newcat(ir)
            traindata.get_XY(bootstrap="yes", curr_at="all")
            randx = rng.integers(low=0, high=25000, size=1)[0]
            tree = DecisionTreeRegressor(
                random_state=randx, min_samples_leaf=pars.min_leaf,
                max_features=int(pars.n_att),
            )
            tree.fit(traindata.X, traindata.Y)
            treedict[f"tree_{kss}"] = tree
    finally:
        random.setstate(state)
    return dict(
        trainkeys=trainkeys, treedict=treedict, use_atts=pars.atts,
        zmin=pars.zmin, zmax=pars.zmax, nzbins=pars.nzbins,
        redshift_col=redshift_col, att_dict=train_att_dict, keyatt=pars.keyatt,
        n_random=pars.n_random, n_trees=pars.n_trees, min_leaf=pars.min_leaf,
        n_att=pars.n_att, sigmafactor=pars.sigmafactor, bands=pars.bands,
        rmsfactor=pars.rmsfactor, tree_strategy=pars.tree_strategy,
    )


def tpz_predict(model: dict, mag: Array, err: Array, *, depth: str) -> Array:
    """Estimate TPZlite densities on the runtime grid as RAIL's estimator does.

    Arguments
    ---------
    model
        RAIL's TPZlite model dictionary returned by tpz_train.
    mag, err
        Filled target magnitudes and errors, one column per band in BANDS order.
    depth
        Training depth whose feature limits become RAIL's mag_limits.

    Returns
    -------
    ndarray
        Float64 densities on ZGRID, one row per target.

    Raises
    ------
    ValueError
        If the depth, photometry shape or tree strategy is invalid.
    RuntimeError
        If a density row is not finite or sums to zero.
    """
    import copy
    import types
    
    import numpy as np
    import qp
    from rail.estimation.algos.mlz_utils import analysis, data
    from rail.estimation.algos.tpz_lite import make_index_dict
    
    config = copy.deepcopy(TPZ_CONFIG)
    if model.get("tree_strategy") != "sklearn":
        raise ValueError("TPZ models must use sklearn decision trees")
    mag_limits = _rail_limits(depth)
    inputdata = _rail_table(mag, err, config)
    
    # TPZliteEstimator._process_chunk on every target row at once.
    attpars = types.SimpleNamespace(**model)
    err_dict = {config["redshift_col"]: None}
    for band, error in zip(config["bands"], config["err_bands"], strict=True):
        err_dict[band] = error
    testkeys = list(inputdata.keys())
    for bandname, errname in err_dict.items():
        if bandname == attpars.redshift_col:
            continue
        magmask = np.isclose(inputdata[bandname], config["nondetect_val"])
        errmask = np.isclose(inputdata[errname], config["nondetect_val"])
        detmask = np.logical_or(magmask, errmask)
        inputdata[bandname][detmask] = mag_limits[bandname]
        inputdata[errname][detmask] = 1.0
    test_att_dict = make_index_dict(err_dict, testkeys)
    zfine, zfine2, _, _, wzin = analysis.get_zbins(attpars)
    zfine2 = zfine2[wzin]
    ntot = int(attpars.n_random * attpars.n_trees)
    ng_temp = np.array(list(inputdata.values()))
    test = data.catalog(attpars, ng_temp.T, testkeys, attpars.use_atts, test_att_dict)
    test.get_XY()
    yvals = test.Y if test.has_Y() else np.zeros(test.nobj)
    bp0 = np.zeros((test.nobj, len(zfine2)))
    bp0raw = np.zeros((test.nobj, len(zfine) - 1))
    test_s = analysis.GetPz_short(attpars)
    rows = np.arange(test.nobj)
    for k in range(ntot):
        # One predict per tree gives each row's value; bin it as get_hist does.
        temp = model["treedict"][f"tree_{k}"].predict(test.X)
        valid = temp != -1.0
        mybin = np.floor(temp[valid] / test_s.resz).astype(np.int64)
        inside = mybin <= test_s.Nbins - 1
        np.add.at(bp0raw, (rows[valid][inside], mybin[inside]), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(test.nobj):
            _, pdf_phot = test_s.get_pdf(bp0raw[k], yvals[k])
            bp0[k, :] = pdf_phot
    with np.errstate(divide="ignore", invalid="ignore"):
        ensemble = qp.Ensemble(qp.interp, data=dict(xvals=zfine2, yvals=bp0))
        pdfs = np.asarray(ensemble.pdf(np.linspace(*ZGRID)), dtype=np.float64)
    if (
        pdfs.shape != (test.nobj, ZGRID[2]) or not np.isfinite(pdfs).all()
        or not np.all(pdfs.sum(axis=1) > 0)
    ):
        raise RuntimeError("TPZ density rows must be finite with a positive sum")
    return pdfs


def gpz_train(
    mag: Array, err: Array, z: Array, fit: Array, tune: Array, seed: int, *,
    depth: str,
) -> object:
    """Train RAIL's GPz on the fit rows and validate it on the tune rows.

    Arguments
    ---------
    mag, err
        Filled magnitudes and errors, one column per band in BANDS order.
    z
        One training redshift per row.
    fit, tune
        Distinct row indices of the inner fit and tuning parts.
    seed
        Model seed from which the GPz seed derives.
    depth
        Survey depth whose feature limits become RAIL's mag_limits.

    Returns
    -------
    object
        RAIL's trained GP model.

    Raises
    ------
    ValueError
        If the depth, photometry shape or partition is invalid.
    """
    import copy
    
    import numpy as np
    from rail.estimation.algos._gpz_util import GP, getOmega
    from rail.estimation.algos.gpz import _prepare_data
    
    config = copy.deepcopy(GPZ_CONFIG)
    mag_limits = _rail_limits(depth)
    training_data = _rail_table(mag, err, config)
    training_data[config["redshift_col"]] = np.array(z, dtype=np.float64)
    ngal = len(training_data[config["redshift_col"]])
    fit = np.asarray(fit, dtype=np.int64)
    tune = np.asarray(tune, dtype=np.int64)
    both = np.concatenate([fit, tune])
    if (
        fit.ndim != 1 or tune.ndim != 1 or not len(fit) or not len(tune)
        or len(np.unique(both)) != len(both) or np.any(both < 0)
        or np.any(both >= ngal) or len(mag) != ngal
    ):
        raise ValueError("GPz fit and tune rows must be distinct row indices")
    
    # GPzInformer.run with this card's split in place of RAIL's permutation.
    input_array = _prepare_data(
        training_data, config["bands"], config["err_bands"],
        config["nondetect_val"], mag_limits, config["log_errors"],
        config["replace_error_vals"],
    )
    sz = np.expand_dims(training_data[config["redshift_col"]], -1)
    train_mask = np.zeros(ngal, dtype=bool)
    val_mask = np.zeros(ngal, dtype=bool)
    train_mask[fit] = True
    val_mask[tune] = True
    omega_weights = getOmega(sz, method=config["csl_method"])
    model = GP(
        config["n_basis"],
        method=config["gpz_method"],
        joint=config["learn_jointly"],
        heteroscedastic=config["hetero_noise"],
        decorrelate=config["pca_decorrelate"],
        seed=derive_seed("gpz", seed),
    )
    model.train(
        input_array,
        sz,
        omega=omega_weights,
        training=train_mask,
        validation=val_mask,
        maxIter=config["max_iter"],
        maxAttempts=config["max_attempt"],
    )
    return model


def _gpz_moments(
    model: object, mag: Array, err: Array, *, depth: str
) -> tuple[Array, Array]:
    """Predict GPz means and total variances as RAIL's estimator does.

    Arguments
    ---------
    model
        RAIL's trained GP model.
    mag, err
        Filled target magnitudes and errors, one column per band in BANDS order.
    depth
        Training depth whose feature limits become RAIL's mag_limits.

    Returns
    -------
    tuple
        Float64 means and total variances, one per target row.
    """
    import copy
    
    import numpy as np
    from rail.estimation.algos.gpz import _prepare_data
    
    config = copy.deepcopy(GPZ_CONFIG)
    mag_limits = _rail_limits(depth)
    inputdata = _rail_table(mag, err, config)
    test_array = _prepare_data(
        inputdata, config["bands"], config["err_bands"], config["nondetect_val"],
        mag_limits, config["log_errors"], config["replace_error_vals"],
    )
    mu, total_v, _, _, _ = model.predict(test_array)
    return (
        np.asarray(mu, dtype=np.float64).reshape(-1),
        np.asarray(total_v, dtype=np.float64).reshape(-1),
    )


def gpz_predict(
    model: object, mag: Array, err: Array, *, depth: str
) -> tuple[Array, int]:
    """Evaluate GPz normal densities on the runtime grid with a one-hot fallback.

    Arguments
    ---------
    model
        RAIL's trained GP model.
    mag, err
        Filled target magnitudes and errors, one column per band in BANDS order.
    depth
        Training depth whose feature limits become RAIL's mag_limits.

    Returns
    -------
    tuple
        Float64 densities on ZGRID and the number of one-hot fallback rows.
    """
    import numpy as np
    
    mu, total_v = _gpz_moments(model, mag, err, depth=depth)
    grid = np.linspace(*ZGRID)
    with np.errstate(all="ignore"):
        pdfs = np.exp(
            -(grid[None, :] - mu[:, None]) ** 2 / (2 * total_v[:, None])
        ) / np.sqrt(2 * np.pi * total_v[:, None])
        fallback = ~np.isfinite(pdfs).all(axis=1) | ~(pdfs.sum(axis=1) > 0)
    rows = np.flatnonzero(fallback)
    nearest = np.argmin(np.abs(
        grid[None, :] - np.clip(mu[rows], ZGRID[0], ZGRID[1])[:, None]
    ), axis=1)
    pdfs[rows] = 0.0
    pdfs[rows, nearest] = 1.0
    return pdfs, int(len(rows))


def _rail_payload(
    estimator: str, subset: dict[str, Array], mocks: object, depth: str,
    zmax: float, redshift: Array, fit: Array, tune: Array, actual_seed: int,
    stacked: object,
) -> tuple[dict, dict]:
    """Train TPZ or GPz on the rows that FlexZBoost would use for the recipe.

    Arguments
    ---------
    estimator
        Either tpz or gpz.
    subset, mocks, depth, zmax
        Selected training rows, validated mocks, depth and mock redshift bound.
    redshift, fit, tune, actual_seed
        Selected labels, original inner partitions and deterministic model seed.
    stacked
        None for the selected rows, else the augmentation's z, take_fit, take_tune.

    Returns
    -------
    tuple
        The estimator payload and its derived seeds.

    Raises
    ------
    RuntimeError
        If the stacked photometry's redshifts differ from the augmentation's.
    """
    import time
    
    import numpy as np
    
    if stacked is None:
        mag, err = photometry(subset, depth)
        z = np.asarray(redshift, dtype=np.float64)
        take_fit, take_tune = fit, tune
        everything = np.arange(len(z))
    else:
        expected, take_fit, take_tune = stacked
        mag, err, z = _stack_photometry(subset, mocks, depth, zmax)
        if not np.array_equal(z, expected):
            raise RuntimeError("stacked photometry redshifts differ from augmentation")
        everything = np.concatenate([take_fit, take_tune])
    started = time.perf_counter()
    if estimator == "tpz":
        fitted = tpz_train(
            mag[everything], err[everything], z[everything], actual_seed, depth=depth,
        )
        seeds = {
            name: derive_seed("tpz", name, actual_seed)
            for name in ("bootstrap", "realisations", "trees")
        }
    else:
        order = np.concatenate([take_fit, take_tune])
        fitted = gpz_train(
            mag[order], err[order], z[order], np.arange(len(take_fit)),
            np.arange(len(take_fit), len(order)), actual_seed, depth=depth,
        )
        seeds = {"model": derive_seed("gpz", actual_seed)}
    payload = {
        "model": fitted,
        "n_fit": int(len(take_fit)),
        "n_tune": int(len(take_tune)),
        "n_all": int(len(take_fit) + len(take_tune)),
        "timings": {"train": time.perf_counter() - started},
    }
    return payload, seeds


def som_assign(
    codebook: Array, feature: Array, chunk: int = SOM_CHUNK
) -> tuple[Array, Array]:
    """Assign finite feature rows by element-wise squared Euclidean distance.

    Arguments
    ---------
    codebook, feature
        Cell vectors and feature rows with the same feature dimension.
    chunk
        Maximum number of rows in each distance calculation.

    Returns
    -------
    tuple
        Int64 first-minimum cell indices and float64 distances.

    Raises
    ------
    ValueError
        If dimensions, chunk size or finite-value requirements are violated.
    """
    import numpy as np
    
    codebook = np.asarray(codebook, dtype=np.float64)
    feature = np.asarray(feature, dtype=np.float64)
    if (
        codebook.ndim != 2 or feature.ndim != 2 or not len(codebook)
        or not codebook.shape[1] or feature.shape[1] != codebook.shape[1]
        or not np.isfinite(codebook).all() or not np.isfinite(feature).all()
        or isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer))
        or chunk <= 0
    ):
        raise ValueError("invalid SOM assignment dimensions or values")
    cell = np.empty(len(feature), dtype=np.int64)
    distance = np.empty(len(feature), dtype=np.float64)
    for start in range(0, len(feature), chunk):
        x = feature[start:start + chunk]
        d2 = (x[:, 0, None] - codebook[None, :, 0]) ** 2
        for k in range(1, codebook.shape[1]):
            d2 += (x[:, k, None] - codebook[None, :, k]) ** 2
        assigned = np.argmin(d2, axis=1)
        cell[start:start + len(x)] = assigned
        distance[start:start + len(x)] = np.sqrt(d2[np.arange(len(x)), assigned])
    return cell, distance


def target_fraction(cell: Array, n_cells: int) -> Array:
    """Compute target occupancy fractions.

    Arguments
    ---------
    cell
        One non-negative cell index per target row.
    n_cells
        Number of cells in the map.

    Returns
    -------
    ndarray
        One target fraction per cell.
    """
    import numpy as np
    
    return np.bincount(cell, minlength=n_cells) / len(cell)


def systematic(
    weight: Array, size: int, seed: int, cell: object = None
) -> Array:
    """Systematically resample in random order within each optional cell.

    Arguments
    ---------
    weight
        Non-negative relative weights.
    size, seed
        Requested row count and deterministic generator seed.
    cell
        Optional ordering cell for each candidate.

    Returns
    -------
    ndarray
        Candidate multiplicities summing to size.
    """
    import numpy as np
    
    generator = np.random.default_rng(seed)
    key = generator.random(len(weight))
    order = np.lexsort((key, cell)) if cell is not None else np.argsort(key)
    cumulative = np.cumsum(weight[order]) / np.sum(weight)
    cumulative[-1] = 1.0
    position = (generator.random() + np.arange(size)) / size
    chosen = order[np.searchsorted(cumulative, position, side="right")]
    return np.bincount(chosen, minlength=len(weight))


def _validate_som(som: object, depth: str) -> dict:
    """Validate the portable SOM contract before R1 reads training columns.

    Arguments
    ---------
    som, depth
        Supplied map and depth inferred from test photometry.

    Returns
    -------
    dict
        Validated map with a float64 codebook.

    Raises
    ------
    ValueError
        If the map disagrees with the runtime feature contract.
    """
    import hashlib
    
    import numpy as np
    
    if not isinstance(som, dict):
        raise ValueError("R1 requires a SOM dictionary")
    rows = som.get("rows")
    columns = som.get("columns")
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
           or value <= 0 for value in (rows, columns)):
        raise ValueError("invalid SOM grid dimensions")
    try:
        codebook = np.asarray(som.get("codebook"), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid SOM codebook") from error
    if (
        codebook.shape != (rows * columns, 6) or not np.isfinite(codebook).all()
        or som.get("gridtype") != "rectangular" or som.get("maptype") != "toroid"
        or som.get("features") != list(FEATURE_NAMES) or som.get("depth") != depth
        or som.get("limits") != LIMITS_M1[depth]
    ):
        raise ValueError("SOM metadata or codebook does not match runtime features")
    digest = hashlib.sha256(np.asarray(codebook, dtype="<f8").tobytes("C")).hexdigest()
    if som.get("codebook_sha256") != digest:
        raise ValueError("SOM codebook checksum differs")
    if "group" in som:
        group = np.asarray(som["group"])
        n_groups = som.get("n_groups")
        if (
            not np.issubdtype(group.dtype, np.integer)
            or group.shape != (rows * columns,)
            or isinstance(n_groups, bool) or not isinstance(n_groups, int)
            or not 0 < n_groups <= rows * columns
            or np.any(group < 0) or np.any(group >= n_groups)
        ):
            raise ValueError("invalid SOM grouping")
        group = group.astype(np.int64, copy=False)
        if np.any(np.bincount(group, minlength=n_groups) == 0):
            raise ValueError("SOM grouping contains an unused group")
        group_digest = hashlib.sha256(group.astype("<i8").tobytes("C")).hexdigest()
        if som.get("group_sha256") != group_digest:
            raise ValueError("SOM group checksum differs")
        return dict(som, codebook=codebook, group=group)
    if "n_groups" in som or "group_sha256" in som:
        raise ValueError("SOM grouping metadata requires group")
    return dict(som, codebook=codebook)


def mock_digest(catalog: dict[str, Array], profile: str = "lsst") -> str:
    """Hash ordered magnitude/error pairs followed by mock redshifts.

    Arguments
    ---------
    catalog, profile
        Unfilled mock columns and the photometry profile to include.

    Returns
    -------
    str
        SHA256 of the C-ordered little-endian float64 column stack.

    Raises
    ------
    ValueError
        If any required column is missing, multidimensional or misaligned.
    """
    import hashlib
    
    import numpy as np
    
    names = [
        name for column in _profile_columns(profile)
        for name in (column, f"{column}_err")
    ] + ["redshift"]
    try:
        columns = [np.asarray(catalog[name]) for name in names]
    except KeyError as error:
        raise ValueError(f"missing mock column {error.args[0]}") from error
    if any(c.ndim != 1 or c.shape != columns[0].shape for c in columns):
        raise ValueError("mock columns must be aligned one-dimensional arrays")
    matrix = np.asarray(np.column_stack(columns), dtype="<f8")
    return hashlib.sha256(matrix.tobytes("C")).hexdigest()


def _validate_mocks(mocks: object, depth: str) -> list[dict]:
    """Validate one or two named mock catalogues without changing their rows.

    Arguments
    ---------
    mocks, depth
        Ordered mock dictionaries and depth inferred from the test catalogue.

    Returns
    -------
    list[dict]
        Validated mock dictionaries in their supplied order.

    Raises
    ------
    ValueError
        If names, depths, column shapes or content digests disagree.
    """
    import numpy as np
    
    if not isinstance(mocks, list) or not 1 <= len(mocks) <= 2:
        raise ValueError("augmentation requires one or two mock dictionaries")
    columns = [
        name for band in BANDS
        for name in (f"mag_{band}_lsst", f"mag_{band}_lsst_err")
    ] + ["redshift"]
    names = set()
    result = []
    for item in mocks:
        if not isinstance(item, dict):
            raise ValueError("each mock must be a dictionary")
        name = item.get("name")
        catalog = item.get("catalog")
        if (
            not isinstance(name, str) or name in names
            or item.get("depth") != depth or not isinstance(catalog, dict)
        ):
            raise ValueError("mock name, depth or catalogue is invalid")
        try:
            arrays = [np.asarray(catalog[column]) for column in columns]
            if (
                any(array.ndim != 1 for array in arrays)
                or len({len(array) for array in arrays}) != 1
                or len(arrays[0]) < 1
            ):
                raise ValueError("mock columns must have one common nonzero length")
            digest = mock_digest(catalog)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid mock catalogue columns") from error
        if item.get("sha256") != digest:
            raise ValueError("mock catalogue checksum differs")
        names.add(name)
        result.append(dict(item))
    return result


def _augment_samples(
    som: dict, matrix: Array, subset: dict[str, Array], test_catalog: dict[str, Array],
    depth: str, fit: Array, tune: Array, actual_seed: int, mocks: list[dict],
    recipe: str, zmax: float,
) -> tuple[Array, Array, Array, Array, dict]:
    """Keep training rows once and draw mocks into eligible SOM groups.

    Arguments
    ---------
    som, matrix, subset, test_catalog, depth
        Validated grouped map, selected training rows and target photometry.
    fit, tune, actual_seed
        Original inner partitions and deterministic model seed.
    mocks, recipe, zmax
        Validated ordered mock inputs, augmentation recipe and redshift bound.

    Returns
    -------
    tuple
        Stacked features and labels, shuffled part indices and diagnostics.

    Raises
    ------
    ValueError
        If a positive eligible target share has no outside training population.
    """
    import numpy as np
    
    if recipe not in ("R1", "R2"):
        raise ValueError("augmentation recipe must be R1 or R2")
    codebook = som["codebook"]
    group = som["group"]
    n_units = som["n_groups"]
    unit = group[som_assign(codebook, matrix)[0]]
    test_unit = group[som_assign(codebook, features(test_catalog, depth)[0])[0]]
    q = target_fraction(test_unit, n_units)
    source = np.where(np.isfinite(np.asarray(subset["redshift"], float)), 0, 1)
    selected_redshift = labels(subset, "specmany", zmax)[0]
    matrices = [matrix]
    redshifts = [selected_redshift]
    owners = [np.full(len(matrix), -1, dtype=np.int64)]
    members = []
    available = np.zeros(n_units, dtype=bool)
    offset = len(matrix)
    diagnostics = {
        "recipe": recipe,
        "eligible": (
            "no training object" if recipe == "R1" else "no spectroscopic label"
        ),
        "scheme": "group fill v1", "units": "groups", "n_units": int(n_units),
        "zmax": float(zmax), "mocks": [],
    }
    for mock_index, mock in enumerate(mocks):
        catalog = mock["catalog"]
        redshift = np.asarray(catalog["redshift"], dtype=np.float64)
        keep = np.isfinite(redshift) & (redshift > 0) & (redshift <= zmax)
        kept = {name: np.asarray(catalog[name])[keep] for name in (
            [column for band in BANDS
             for column in (f"mag_{band}_lsst", f"mag_{band}_lsst_err")]
            + ["redshift"]
        )}
        mock_matrix = features(kept, depth)[0]
        mock_unit = group[som_assign(codebook, mock_matrix)[0]]
        order = np.argsort(mock_unit, kind="stable")
        boundary = np.searchsorted(mock_unit[order], np.arange(n_units + 1))
        members.append([
            offset + order[boundary[g]:boundary[g + 1]] for g in range(n_units)
        ])
        available[np.unique(mock_unit)] = True
        matrices.append(mock_matrix)
        redshifts.append(redshift[keep])
        owners.append(np.full(len(mock_matrix), mock_index, dtype=np.int64))
        offset += len(mock_matrix)
        diagnostics["mocks"].append({
            "name": mock["name"], "sha256": mock["sha256"],
            "n_kept": int(np.count_nonzero(keep)),
        })
    x = np.concatenate(matrices, axis=0)
    z = np.concatenate(redshifts)
    owner = np.concatenate(owners)
    takes = []
    for part, index in (("fit", fit), ("tune", tune)):
        index = np.asarray(index, dtype=np.int64)
        n_group = np.bincount(unit[index], minlength=n_units)
        spec_group = np.bincount(unit[index[source[index] == 0]], minlength=n_units)
        eligible = (q > 0) & ((n_group == 0) if recipe == "R1" else (spec_group == 0))
        mass = float(np.sum(q[eligible]))
        outside = int(np.sum(n_group[~eligible]))
        if mass > 0 and (mass >= 1 or outside == 0):
            raise ValueError(
                "eligible target mass leaves no outside training population"
            )
        fillable = eligible & available
        deficit = np.zeros(n_units, dtype=np.float64)
        if mass > 0:
            total = outside / (1 - mass)
            deficit[eligible] = np.maximum(q[eligible] * total - n_group[eligible], 0)
        size = round(float(np.sum(deficit[fillable])))
        drawn = []
        if size > 0:
            units = np.flatnonzero(fillable)
            count = systematic(
                deficit[units], size,
                derive_seed("augment", recipe, actual_seed, part, "groups"),
            )
            generator = np.random.default_rng(
                derive_seed("augment", recipe, actual_seed, part, "rows")
            )
            for g, number in zip(units, count, strict=True):
                if number == 0:
                    continue
                pools = [rows[g] for rows in members if len(rows[g]) > 0]
                candidates = np.concatenate(pools)
                probability = np.concatenate([
                    np.full(len(pool), 1 / (len(pools) * len(pool))) for pool in pools
                ])
                drawn.append(generator.choice(
                    candidates, size=int(number), replace=True, p=probability
                ))
        draw = np.concatenate(drawn) if drawn else np.empty(0, dtype=np.int64)
        take = np.concatenate([index, draw])
        take = take[np.random.default_rng(
            derive_seed("augment-shuffle", recipe, actual_seed, part)
        ).permutation(len(take))]
        takes.append(take)
        diagnostics[part] = {
            "n_train": int(len(index)),
            "n_eligible_groups": int(np.count_nonzero(eligible)),
            "eligible_mass": mass,
            "unfilled_mass": float(np.sum(q[eligible & ~available])),
            "n_fillable_groups": int(np.count_nonzero(fillable)),
            "n_mock_rows": int(len(draw)),
            "n_mock_rows_by_mock": {
                mock["name"]: int(np.count_nonzero(owner[draw] == k))
                for k, mock in enumerate(mocks)
            },
            "n_unique_mock_rows": int(len(np.unique(draw))),
        }
    return x, z, takes[0], takes[1], diagnostics


def _d_stack_rows(
    x: Array, z: Array, fit: Array, tune: Array, shipped: dict[str, Array],
    depth: str, zmax: float, seed: int, profile: str = "lsst",
) -> tuple[Array, Array, Array, Array, dict]:
    """Append the shipped rows and their deterministic inner partition."""
    import numpy as np
    
    digest = mock_digest(shipped, profile)
    z_mock = np.asarray(shipped["redshift"], dtype=np.float64)
    if z_mock.ndim != 1 or not (
        np.isfinite(z_mock) & (0 < z_mock) & (z_mock <= zmax)
    ).all():
        raise ValueError("shipped rows contain an ineligible redshift")
    x_mock, _ = d_features(shipped, depth, profile)
    if len(x_mock) != len(z_mock):
        raise ValueError("shipped photometry and redshifts must have matching rows")
    
    mock_seed = derive_seed("augment", "D1", seed)
    order = np.random.default_rng(mock_seed).permutation(len(z_mock))
    n_fit = round(D_MOCK_TRAINFRAC * len(z_mock))
    offset = len(x)
    return (
        np.concatenate((x, x_mock)),
        np.concatenate((z, z_mock)),
        np.concatenate((fit, order[:n_fit] + offset)),
        np.concatenate((tune, order[n_fit:] + offset)),
        {
            "n_mock_rows": len(z_mock),
            "mock_digest": digest,
            "seed": mock_seed,
        },
    )


def train(
    train_catalog: dict[str, Array],
    test_catalog: dict[str, Array],
    task: int,
    recipe: str = "R0",
    seed: object = None,
    *,
    entry: str = "",
    version: str = "",
    som: object = None,
    mocks: object = None,
    estimator: str = "fzb",
    rows: dict[str, Array] | None = None,
    setting: dict[str, object] | None = None,
    profile: str = "lsst",
    record_count: bool = False,
) -> dict:
    """Train the baseline or augmented estimator for the requested recipe.

    Arguments
    ---------
    train_catalog, test_catalog
        Supplied catalogues with their original file row order.
    task
        Task-set number, from 1 through 4.
    recipe
        R0 original rows, R1/R2 SOM augmentation, or D0/D1 default features.
    seed
        Integer inner-split seed, or None for the deterministic derived seed.
    entry, version
        Build metadata stored exactly as supplied.
    som, mocks
        Grouped map and named mocks required for R1/R2, forbidden for R0.
    estimator
        FlexZBoost (fzb), TPZ (tpz) or GPz (gpz).
    rows
        Flat catalogue of the shipped mock rows for D1.
    setting
        Optional menu overrides for the selected D0 or D1 estimator.
    profile
        Photometry profile for D0 or D1. The R recipes use Rubin only.
    record_count
        Include the actual TPZ or GPz input count for a build audit.

    Returns
    -------
    dict
        Portable model and its complete configuration and row accounting.

    Raises
    ------
    ValueError
        If the task, recipe or estimator is unsupported.
    TypeError
        If the seed or build metadata has the wrong type.
    RuntimeError
        If TPZ or GPz stacked redshifts differ from the augmentation's.
    """
    import copy
    import importlib.metadata
    import numbers
    
    import numpy as np
    
    default_recipe = recipe in ("D0", "D1")
    if task not in LABEL_POLICY or recipe not in ("R0", "R1", "R2", "D0", "D1"):
        raise ValueError("unsupported task set or training recipe")
    if estimator not in ("fzb", "tpz", "gpz"):
        raise ValueError("estimator must be fzb, tpz or gpz")
    if seed is not None and (isinstance(seed, bool) or not isinstance(
        seed, numbers.Integral
    )):
        raise TypeError("seed must be an integer or None")
    if not isinstance(entry, str) or not isinstance(version, str):
        raise TypeError("entry and version must be strings")
    
    if profile != "lsst" and (not default_recipe or profile != "lsst_roman"):
        raise ValueError(f"unsupported profile {profile!r} for {recipe}")
    if not default_recipe and setting is not None:
        raise ValueError("estimator settings are only supported by D0 and D1")
    shipped = rows
    if (recipe == "D1" and not isinstance(shipped, dict)) or (
        recipe != "D1" and shipped is not None
    ):
        raise ValueError("shipped catalogue rows are required for D1 only")
    if default_recipe:
        from time import perf_counter
        
        if som is not None or mocks is not None:
            raise ValueError("D0 and D1 do not use a SOM or named mocks")
        config = _d_configuration(estimator, setting)
        started = perf_counter()
    elif recipe == "R0":
        if som is not None or mocks is not None:
            raise ValueError("R0 forbids a SOM and mocks")
    elif som is None or mocks is None:
        raise ValueError("R1 and R2 require a grouped SOM and mocks")
    
    # Select labelled rows without test duplicates, retaining file order.
    depth = infer_depth(test_catalog)
    if recipe in ("R1", "R2"):
        som = _validate_som(som, depth)
        if "group" not in som:
            raise ValueError("augmentation requires a grouped SOM")
        mocks = _validate_mocks(mocks, depth)
    simulation = infer_simulation(train_catalog)
    policy = LABEL_POLICY[task]
    zmax = REDSHIFT_MAX.get(simulation, 3.0)
    redshift, keep = labels(train_catalog, policy, zmax)
    duplicate = duplicate_mask(train_catalog, test_catalog)
    rows = np.flatnonzero(keep & ~duplicate)
    subset = {key: value[rows] for key, value in train_catalog.items()}
    if default_recipe:
        matrix, names = d_features(subset, depth, profile)
    else:
        matrix, names = features(subset, depth)
    selected_redshift = redshift[rows]
    group = groups(subset)
    seed_keys = ("inner", task, simulation, depth, policy)
    if default_recipe:
        seed_keys += (recipe,)
    actual_seed = derive_seed(*seed_keys) if seed is None else int(seed)
    split_config = config if default_recipe and estimator != "tpz" else FZB_CONFIG
    fit, tune = grouped_split(group, split_config["trainfrac"], actual_seed)
    if default_recipe:
        x, z, take_fit, take_tune = matrix, selected_redshift, fit, tune
        if recipe == "D1":
            x, z, take_fit, take_tune, augmentation = _d_stack_rows(
                x, z, fit, tune, shipped, depth, zmax, actual_seed, profile,
            )
        prepare_seconds = perf_counter() - started
        started = perf_counter()
        if estimator == "fzb":
            payload = _d_fzb_train(x, z, take_fit, take_tune, actual_seed, config)
        elif estimator == "tpz":
            payload = _tpz_d_train(
                x, z, actual_seed, config, record_count=record_count,
            )
            seeds = {
                name: derive_seed("tpz", name, actual_seed)
                for name in ("bootstrap", "trees")
            }
        else:
            payload = _gpz_d_train(
                x, z, take_fit, take_tune, actual_seed, config,
                record_count=record_count,
            )
            seeds = {"model": derive_seed("gpz", actual_seed)}
        model = _model_metadata(
            entry, version, task, simulation, depth, recipe, policy, zmax, actual_seed,
            names, keep, duplicate, rows, fit, tune, group, payload,
        )
        model["configuration"] = config
        if profile != "lsst":
            model["profile"] = profile
            model["bands"] = PROFILE_BANDS[profile]
            model["limits"] = PROFILE_LIMITS[profile][depth].copy()
        model["timings"] = {"prepare": prepare_seconds}
        if setting is not None:
            model["setting"] = setting.copy()
        if estimator != "fzb":
            package = "pz-rail-tpz" if estimator == "tpz" else "pz-rail-gpz-v1"
            model[estimator] = model.pop("fzb")
            model["build_versions"].update({
                name: importlib.metadata.version(name) for name in ("pz-rail-base", package)
            })
            model["estimator"] = estimator
            model["seeds"] = seeds
            model["timings"]["train"] = perf_counter() - started
        if recipe == "D1":
            model["augmentation"] = augmentation
        return model
    diagnostics = None
    if recipe != "R0":
        x, z, take_fit, take_tune, diagnostics = _augment_samples(
            som, matrix, subset, test_catalog, depth, fit, tune, actual_seed,
            mocks, recipe, zmax,
        )
    plain = recipe == "R0" or all(
        diagnostics[part]["eligible_mass"] == 0 for part in ("fit", "tune")
    )
    if estimator != "fzb":
        payload, seeds = _rail_payload(
            estimator, subset, mocks, depth, zmax, selected_redshift, fit, tune,
            actual_seed, None if plain else (z, take_fit, take_tune),
        )
    elif plain:
        payload = fzb_train(
            matrix[fit], selected_redshift[fit], matrix[tune], selected_redshift[tune],
            matrix, selected_redshift, FZB_CONFIG,
        )
    else:
        take_all = np.concatenate([take_fit, take_tune])
        payload = fzb_train(
            x[take_fit], z[take_fit], x[take_tune], z[take_tune],
            x[take_all], z[take_all], FZB_CONFIG,
        )
    
    model = _model_metadata(
        entry, version, task, simulation, depth, recipe, policy, zmax, actual_seed,
        names, keep, duplicate, rows, fit, tune, group, payload,
    )
    if estimator != "fzb":
        package = "pz-rail-tpz" if estimator == "tpz" else "pz-rail-gpz-v1"
        model[estimator] = model.pop("fzb")
        model["configuration"] = copy.deepcopy(
            TPZ_CONFIG if estimator == "tpz" else GPZ_CONFIG
        )
        model["build_versions"].update({
            name: importlib.metadata.version(name) for name in ("pz-rail-base", package)
        })
        model["estimator"] = estimator
        model["seeds"] = seeds
    if diagnostics is not None:
        model["augment"] = diagnostics
    return model


def _model_metadata(
    entry: str, version: str, task: int, simulation: str, depth: str, recipe: str,
    policy: str, zmax: float, actual_seed: int, names: list[str], keep: Array,
    duplicate: Array, rows: Array, fit: Array, tune: Array, group: Array, fzb: dict,
) -> dict:
    """Build the unchanged R0 model dictionary shared by both recipes.

    Arguments
    ---------
    entry, version, task, simulation, depth, recipe, policy, zmax, actual_seed
        Original scenario and build metadata computed by train.
    names, keep, duplicate, rows, fit, tune, group, fzb
        Original feature names, selections, partitions and estimator payload.

    Returns
    -------
    dict
        The original R0 model keys and values.
    """
    import copy
    import importlib.metadata
    import sys
    
    import numpy as np
    
    packages = ("numpy", "h5py", "qp-prob", "flexcode", "xgboost", "scikit-learn")
    versions = {"python": sys.version}
    versions.update({name: importlib.metadata.version(name) for name in packages})
    return {
        "format": MODEL_FORMAT,
        "format_version": MODEL_FORMAT_VERSION,
        "entry": entry,
        "version": version,
        "task": task,
        "simulation": simulation,
        "depth": depth,
        "recipe": recipe,
        "label_policy": policy,
        "redshift_max": zmax,
        "seed": actual_seed,
        "bands": BANDS,
        "features": names,
        "limits": copy.deepcopy(LIMITS_M1[depth]),
        "zgrid": ZGRID,
        "configuration": copy.deepcopy(FZB_CONFIG),
        "rows": {
            "n_input": len(keep),
            "n_labelled": int(keep.sum()),
            "n_duplicate": int(duplicate.sum()),
            "n_train": len(rows),
            "n_fit": len(fit),
            "n_tune": len(tune),
            "n_groups": len(np.unique(group)),
        },
        "fzb": fzb,
        "build_versions": versions,
    }


def estimate(
    model: dict, test_catalog: dict[str, Array], *, diagnostics: object = None
) -> tuple[Array, Array, Array]:
    """Estimate densities and grid modes in test-file row order.

    Arguments
    ---------
    model
        Portable trained runtime model.
    test_catalog
        Test catalogue with integer object identifiers.
    diagnostics
        Optional dictionary that receives the fallback row count.

    Returns
    -------
    tuple
        PDFs, redshift modes and int64 object identifiers.

    Raises
    ------
    TypeError
        If test object identifiers are not integer typed.
    ValueError
        If the model's estimator is unknown.
    """
    import numpy as np
    
    object_id = np.asarray(test_catalog["object_id"])
    if not np.issubdtype(object_id.dtype, np.integer):
        raise TypeError("test object_id must have integer dtype")
    estimator = model.get("estimator", "fzb")
    profile = model.get("profile", "lsst")
    if profile != "lsst" and model.get("recipe") not in ("D0", "D1"):
        raise ValueError("non-Rubin profiles require a D0 or D1 model")
    if model.get("recipe") in ("D0", "D1"):
        matrix, _ = d_features(test_catalog, model["depth"], profile)
        pdfs, fallback = _d_predict(model, matrix)
        model["estimate"] = {"n_fallback_rows": fallback}
        if isinstance(diagnostics, dict):
            diagnostics["n_fallback_rows"] = fallback
    elif estimator == "fzb":
        matrix, _ = features(test_catalog, model["depth"])
        pdfs = fzb_predict(model["fzb"], matrix)
    elif estimator == "tpz":
        mag, err = photometry(test_catalog, model["depth"])
        pdfs = tpz_predict(model["tpz"]["model"], mag, err, depth=model["depth"])
    elif estimator == "gpz":
        mag, err = photometry(test_catalog, model["depth"])
        pdfs, fallback = gpz_predict(
            model["gpz"]["model"], mag, err, depth=model["depth"]
        )
        if isinstance(diagnostics, dict):
            diagnostics["n_fallback_rows"] = int(fallback)
    else:
        raise ValueError("unknown model estimator")
    grid = np.linspace(*ZGRID)
    zmode = grid[np.argmax(pdfs, axis=1)]
    return pdfs, zmode, object_id.astype(np.int64)


def write_estimate(path: object, pdfs: Array, object_id: Array) -> None:
    """Write validated densities and ordered identifiers in qp interp format.

    Arguments
    ---------
    path
        Estimate output path, replacing an existing estimate when present.
    pdfs
        Finite non-negative densities with one positive row per object.
    object_id
        Identifiers in test-file order.

    Raises
    ------
    ValueError
        If the density shape or values are invalid.
    """
    import os
    from pathlib import Path
    
    import numpy as np
    import qp
    
    pdfs = np.asarray(pdfs, dtype=np.float64)
    object_id = np.asarray(object_id, dtype=np.int64)
    grid = np.linspace(*ZGRID)
    if (
        object_id.ndim != 1 or pdfs.shape != (len(object_id), ZGRID[2])
        or not np.isfinite(pdfs).all() or np.any(pdfs < 0)
        or np.any(pdfs.sum(axis=1) <= 0)
    ):
        raise ValueError("invalid PDF shape or values")
    zmode = grid[np.argmax(pdfs, axis=1)]
    destination = Path(os.fspath(path))
    if destination.exists():
        destination.unlink()
    ensemble = qp.Ensemble(qp.interp, data={"xvals": grid, "yvals": pdfs})
    ensemble.set_ancil({"zmode": zmode[:, None], "object_id": object_id})
    ensemble.write_to(str(destination))


def save_model(path: object, model: dict) -> None:
    """Save a model once using pickle protocol 5.

    Arguments
    ---------
    path
        New model path.
    model
        Portable runtime model dictionary.

    Raises
    ------
    FileExistsError
        If the model path already exists.
    ValueError
        If a TPZ or GPz model uses a recipe other than D0 or D1.
    """
    import os
    import pickle
    
    if isinstance(model, dict) and model.get("estimator", "fzb") != "fzb" and not (
        model.get("recipe") in ("D0", "D1") and model["estimator"] in ("tpz", "gpz")
    ):
        raise ValueError("TPZ and GPz models can be saved only for D0 or D1")
    with open(os.fspath(path), "xb") as stream:
        pickle.dump(model, stream, protocol=5)


def load_model(path: object) -> dict:
    """Load a runtime model with restricted array and estimator globals.

    Arguments
    ---------
    path
        Model path.

    Returns
    -------
    dict
        Portable model dictionary.

    Raises
    ------
    pickle.UnpicklingError
        If a pickle requests a foreign global.
    ValueError
        If the format, version or estimator and recipe combination is unsupported.
    """
    import os
    import pickle
    
    class _ModelUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> object:
            if module == "numpy" or module.startswith("numpy.") or (
                module == "builtins" and name in {
                    "bytearray", "complex", "frozenset", "set", "slice"
                }
            ) or (module, name) in {
                ("sklearn.tree._classes", "DecisionTreeRegressor"),
                ("sklearn.tree._tree", "Tree"),
                ("sklearn.decomposition._pca", "PCA"),
                ("rail.estimation.algos._gpz_util", "GP"),
            }:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"forbidden pickle global {module}.{name}")
    
    with open(os.fspath(path), "rb") as stream:
        model = _ModelUnpickler(stream).load()
    if (
        not isinstance(model, dict) or model.get("format") != MODEL_FORMAT
        or model.get("format_version") != MODEL_FORMAT_VERSION
    ):
        raise ValueError("unsupported model format or version")
    if model.get("estimator", "fzb") != "fzb" and not (
        model.get("recipe") in ("D0", "D1") and model["estimator"] in ("tpz", "gpz")
    ):
        raise ValueError("TPZ and GPz models can be loaded only for D0 or D1")
    return model


def save_som(path: object, som: dict) -> None:
    """Save one validated grouped runtime map without pickle data.

    Arguments
    ---------
    path
        New portable SOM archive path.
    som
        Runtime map containing its codebook and complete cell grouping.

    Raises
    ------
    ValueError
        If the map is invalid or has no complete cell grouping.
    FileExistsError
        If the destination already exists.
    """
    import json
    import os
    import zipfile
    
    import numpy as np
    
    if not isinstance(som, dict) or som.get("depth") not in LIMITS_M1:
        raise ValueError("invalid portable SOM depth")
    validated = _validate_som(som, som["depth"])
    if "group" not in validated:
        raise ValueError("portable augmentation SOM requires grouping")
    metadata = {key: value for key, value in validated.items()
                if key not in ("codebook", "group")}
    metadata["rows"] = int(metadata["rows"])
    metadata["columns"] = int(metadata["columns"])
    encoded = json.dumps(metadata, sort_keys=True)
    arrays = {
        "metadata": np.asarray(encoded), "codebook": validated["codebook"],
        "group": validated["group"],
    }
    with open(os.fspath(path), "xb") as stream:
        with zipfile.ZipFile(stream, "w") as archive:
            for name, value in arrays.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                    np.save(member, value, allow_pickle=False)


def load_som(path: object) -> dict:
    """Load and validate a grouped runtime map without enabling pickle data.

    Arguments
    ---------
    path
        Portable SOM archive written by save_som.

    Returns
    -------
    dict
        Validated runtime map, including its cell grouping.

    Raises
    ------
    ValueError
        If the archive or its runtime map contract is invalid.
    """
    import json
    import os
    
    import numpy as np
    
    with np.load(os.fspath(path), allow_pickle=False) as archive:
        if set(archive.files) != {"metadata", "codebook", "group"}:
            raise ValueError("portable SOM archive members differ")
        metadata = archive["metadata"]
        if metadata.shape != () or metadata.dtype.kind != "U":
            raise ValueError("portable SOM metadata must be a Unicode scalar")
        som = json.loads(str(metadata))
        if not isinstance(som, dict) or som.get("depth") not in LIMITS_M1:
            raise ValueError("invalid portable SOM metadata or depth")
        som["codebook"] = archive["codebook"]
        som["group"] = archive["group"]
    return _validate_som(som, som["depth"])


def read_mock(path: object, name: str, depth: str) -> dict:
    """Read a named mock with the canonical runtime content digest.

    Arguments
    ---------
    path
        Flat HDF5 mock catalogue path.
    name, depth
        Registry mock name and survey depth.

    Returns
    -------
    dict
        Mock identity, depth, content checksum and unchanged catalogue rows.
    """
    catalog = read_catalog(path)
    return {
        "name": name, "depth": depth,
        "sha256": mock_digest(catalog), "catalog": catalog,
    }


def run_estimation_only(
    model_file: object, test_file: object, output_file: object
) -> None:
    """Load a portable model and write estimates for a supplied test file.

    Arguments
    ---------
    model_file, test_file, output_file
        Paths supplied positionally by the harness.
    """
    model = load_model(model_file)
    test_catalog = read_catalog(test_file)
    pdfs, _, object_id = estimate(model, test_catalog)
    write_estimate(output_file, pdfs, object_id)


def _validate_d2(scenarios: dict | None, estimator: str) -> None:
    """Check all scenario keys and their runtime settings before reading files."""
    expected = {
        f"taskset_{task}_{simulation}_{depth}"
        for task in LABEL_POLICY
        for simulation in REDSHIFT_MAX
        for depth in LIMITS_M1
    }
    if not isinstance(scenarios, dict) or set(scenarios) != expected:
        raise ValueError("D2 requires exactly the 16 scenarios")
    if estimator not in _D_SETTING_KEYS:
        raise ValueError("unknown D2 estimator")
    for key, values in scenarios.items():
        if (
            not isinstance(values, dict) or set(values) != {"setting", "rows"}
            or not isinstance(values["rows"], bool)
            or not isinstance(values["setting"], dict)
            or values["setting"].keys() - _D_SETTING_KEYS[estimator]
        ):
            raise ValueError(f"{key}: invalid D2 scenario table")


def _run_d_training_and_estimation(
    task: int, train_file: object, test_file: object, output_file: object,
    recipe: str, folder: object, estimator: str, setting: dict[str, object] | None,
    profile: str = "lsst", scenarios: dict[str, dict] | None = None,
) -> dict:
    """Train a default-feature recipe and time the harness stages."""
    from pathlib import Path
    from time import perf_counter
    
    started = perf_counter()
    train_catalog = read_catalog(train_file)
    test_catalog = read_catalog(test_file)
    shipped = None
    seed = None
    if recipe in ("D1", "D2"):
        simulation = infer_simulation(train_catalog)
        depth = infer_depth(test_catalog)
        key = f"taskset_{task}_{simulation}_{depth}"
        if recipe == "D2":
            if scenarios is None or key not in scenarios:
                raise ValueError(f"missing D2 scenario {key}")
            scenario = scenarios[key]
            recipe = "D1" if scenario["rows"] else "D0"
            setting = scenario["setting"]
            seed = d2_seed(task, simulation, depth, estimator)
        if recipe == "D1":
            shipped = read_catalog(Path(folder) / f"rows_{key}.hdf5")
    read_seconds = perf_counter() - started
    
    model = train(
        train_catalog, test_catalog, task, recipe=recipe, rows=shipped,
        estimator=estimator, setting=setting, profile=profile, seed=seed,
    )
    started = perf_counter()
    pdfs, _, object_id = estimate(model, test_catalog)
    estimate_seconds = perf_counter() - started
    started = perf_counter()
    write_estimate(output_file, pdfs, object_id)
    model["timings"].update(
        read=read_seconds, estimate=estimate_seconds, write=perf_counter() - started,
    )
    return model


def run_training_and_estimation(
    task: int, train_file: object, test_file: object, output_file: object,
    *, recipe: str = "R0", mock: str = "", folder: object = "",
    estimator: str = "fzb", setting: dict[str, object] | None = None,
    profile: str = "lsst", scenarios: dict[str, dict] | None = None,
) -> dict:
    """Train the fixed recipe and write a supplied test file's estimates.

    Arguments
    ---------
    task
        Task-set number supplied by the entry wrapper.
    train_file, test_file, output_file
        Paths supplied positionally by the harness.
    recipe
        R0 original rows, R1/R2 SOM augmentation, D0/D1 or per-scenario D2.
    mock, folder
        Named mock for R1/R2 and the staged folder for shipped files.
    estimator, setting
        D estimator and optional D0 or D1 menu overrides.
    profile, scenarios
        Photometry profile and, for D2, each scenario's settings and row flag.

    Returns
    -------
    dict
        Portable trained model, ignored by the harness.

    Raises
    ------
    ValueError
        If the recipe or augmentation mock is unsupported.
    """
    import os
    from pathlib import Path
    
    if recipe == "D2":
        if setting is not None:
            raise ValueError("D2 settings belong in the scenario tables")
        _validate_d2(scenarios, estimator)
    elif scenarios is not None:
        raise ValueError("scenarios require recipe D2")
    if recipe in ("D0", "D1", "D2"):
        if profile not in ("lsst", "lsst_roman"):
            raise ValueError(f"unknown photometry profile {profile!r}")
        return _run_d_training_and_estimation(
            task, train_file, test_file, output_file, recipe, folder, estimator, setting,
            profile, scenarios,
        )
    if profile != "lsst":
        raise ValueError("non-Rubin profiles require a D recipe")
    if estimator != "fzb" or setting is not None:
        raise ValueError("selecting a shipping estimator and setting requires D0 or D1")
    if recipe not in ("R0", "R1", "R2"):
        raise ValueError("unsupported shipping recipe")
    train_catalog = read_catalog(train_file)
    test_catalog = read_catalog(test_file)
    if recipe == "R0":
        model = train(train_catalog, test_catalog, task)
    else:
        if mock not in ("diffsky", "cosmodc2"):
            raise ValueError("unsupported augmentation mock")
        simulation = infer_simulation(train_catalog)
        depth = infer_depth(test_catalog)
        root = Path(os.fspath(folder))
        som = load_som(root / f"som_taskset_{task}_{simulation}_{depth}.npz")
        mocks = [read_mock(root / f"mock_{mock}_{depth}.hdf5", mock, depth)]
        model = train(
            train_catalog, test_catalog, task, recipe=recipe, som=som, mocks=mocks,
        )
    pdfs, _, object_id = estimate(model, test_catalog)
    write_estimate(output_file, pdfs, object_id)
    return model
# ---- end pipeline/submission/runtime.py ----


CHECK_ROWS: int = 10000


def _train_taskset(
    task: int,
    train_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
    *,
    folder: str | Path,
    **options: object,
) -> None:
    """Train on a random subset of the training file and added rows for the
    automated check on a GitHub-hosted runner to stay within its time limit.
    Every other run trains on the full files. Inputs pass through unchanged
    unless GITHUB_ACTIONS is true and neither NO_TEARDOWN nor PZ_DATA_PATH
    is set. The organisers' evaluation uses both of the latter variables.
    """
    if not (
        os.environ.get("GITHUB_ACTIONS") == "true"
        and "NO_TEARDOWN" not in os.environ
        and "PZ_DATA_PATH" not in os.environ
    ):
        run_training_and_estimation(
            task, train_file, test_file, output_file, folder=folder, **options
        )
        return

    import shutil
    import tempfile
    import warnings

    import h5py
    import numpy as np

    train = read_catalog(train_file)
    n = len(next(iter(train.values())))
    simulation = infer_simulation(train)
    source = Path(train_file)
    rows = sorted(Path(folder).glob(f"rows_taskset_{task}_*.hdf5"))
    if rows:
        depth = infer_depth(read_catalog(test_file))
        active = f"rows_taskset_{task}_{simulation}_{depth}.hdf5"
    rng = np.random.default_rng(42)

    def write(path: Path, columns: dict[str, Array], indices: Array) -> None:
        with h5py.File(path, "x") as stream:
            for name, column in columns.items():
                stream[name] = column[indices]

    kept = n
    added = ""
    temporary = None
    try:
        if n > CHECK_ROWS:
            temporary = Path(tempfile.mkdtemp())
            mask = np.zeros(n, dtype=bool)
            mask[rng.choice(n, CHECK_ROWS, replace=False)] = True
            # Keep the spectroscopic tail that distinguishes the simulations.
            if "redshift" in train:
                z = np.asarray(train["redshift"], dtype=np.float64)
                mask |= np.isfinite(z) & (z > REDSHIFT_MAX["cardinal"])
            kept = int(mask.sum())
            train_file = temporary / source.name
            write(train_file, train, mask)
            if infer_simulation(read_catalog(train_file)) != simulation:
                raise RuntimeError("Training sample changed the inferred simulation")
            if rows:
                folder = temporary

        for path in rows:
            columns = read_catalog(path)
            m = len(next(iter(columns.values())))
            count = m
            if temporary is not None:
                count = max(1, m * CHECK_ROWS // n)
                indices = np.sort(rng.choice(m, count, replace=False))
                write(temporary / path.name, columns, indices)
            if path.name == active:
                added = f" and {count} of {m} added galaxies"

        warnings.warn(
            f"GitHub check: {source.name}, training on {kept} of {n} galaxies{added}",
            UserWarning,
            stacklevel=2,
        )
        run_training_and_estimation(
            task, train_file, test_file, output_file, folder=folder, **options
        )
    finally:
        if temporary is not None:
            shutil.rmtree(temporary)


def run_taskset_1_estimation_only(
    model_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Run estimation with the saved task-set 1 model."""
    run_estimation_only(model_file, test_file, output_file)


def run_taskset_1_training_and_estimation(
    train_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Train and estimate task set 1 with the fixed recipe."""
    _train_taskset(1, train_file, test_file, output_file, recipe=SUBMISSION_RECIPE, folder=SUBMIT_DIR, estimator=SUBMISSION_ESTIMATOR, profile=SUBMISSION_PROFILE, scenarios=SUBMISSION_SCENARIOS)


def run_taskset_2_estimation_only(
    model_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Run estimation with the saved task-set 2 model."""
    run_estimation_only(model_file, test_file, output_file)


def run_taskset_2_training_and_estimation(
    train_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Train and estimate task set 2 with the fixed recipe."""
    _train_taskset(2, train_file, test_file, output_file, recipe=SUBMISSION_RECIPE, folder=SUBMIT_DIR, estimator=SUBMISSION_ESTIMATOR, profile=SUBMISSION_PROFILE, scenarios=SUBMISSION_SCENARIOS)


def run_taskset_3_estimation_only(
    model_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Run estimation with the saved task-set 3 model."""
    run_estimation_only(model_file, test_file, output_file)


def run_taskset_3_training_and_estimation(
    train_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Train and estimate task set 3 with the fixed recipe."""
    _train_taskset(3, train_file, test_file, output_file, recipe=SUBMISSION_RECIPE, folder=SUBMIT_DIR, estimator=SUBMISSION_ESTIMATOR, profile=SUBMISSION_PROFILE, scenarios=SUBMISSION_SCENARIOS)


def run_taskset_4_estimation_only(
    model_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Run estimation with the saved task-set 4 model."""
    run_estimation_only(model_file, test_file, output_file)


def run_taskset_4_training_and_estimation(
    train_file: str | Path,
    test_file: str | Path,
    output_file: str | Path,
) -> None:
    """Train and estimate task set 4 with the fixed recipe."""
    _train_taskset(4, train_file, test_file, output_file, recipe=SUBMISSION_RECIPE, folder=SUBMIT_DIR, estimator=SUBMISSION_ESTIMATOR, profile=SUBMISSION_PROFILE, scenarios=SUBMISSION_SCENARIOS)


def test_example_taskset_1(
    setup_public_area: int,
    setup_submit_area: int,
) -> None:
    """
    Test fuction to validate a submisson for Taskset 1

    You should not need to change this function
    """
    
    assert setup_public_area == 0
    assert setup_submit_area == 0

    run_taskset_1(
        PUBLIC_AREA,
        SUBMISSION_NAME,
        run_taskset_1_estimation_only,
        run_taskset_1_training_and_estimation,
    )


def test_example_taskset_2(
    setup_public_area: int,
    setup_submit_area: int,
) -> None:
    """
    Test fuction to validate a submisson for Taskset 2

    You should not need to change this function
    """

    assert setup_public_area == 0
    assert setup_submit_area == 0

    run_taskset_2(
        PUBLIC_AREA,
        SUBMISSION_NAME,
        run_taskset_2_estimation_only,
        run_taskset_2_training_and_estimation,
    )

    
def test_example_taskset_3(
    setup_public_area: int,
    setup_submit_area: int,
) -> None:
    """
    Test fuction to validate a submisson for Taskset 3

    You should not need to change this function
    """
    
    assert setup_public_area == 0
    assert setup_submit_area == 0

    run_taskset_3(
        PUBLIC_AREA,
        SUBMISSION_NAME,
        run_taskset_3_estimation_only,
        run_taskset_3_training_and_estimation,
    )


def test_example_taskset_4(
    setup_public_area: int,
    setup_submit_area: int,
) -> None:
    """
    Test fuction to validate a submisson for Taskset 4

    You should not need to change this function
    """

    assert setup_public_area == 0
    assert setup_submit_area == 0

    run_taskset_4(
        PUBLIC_AREA,
        SUBMISSION_NAME,
        run_taskset_4_estimation_only,
        run_taskset_4_training_and_estimation,
    )
