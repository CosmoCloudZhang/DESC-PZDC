"""Portable R0 runtime, inlined without modification into an entry test file."""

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
R1_CAP = 5
R1_MANYBAND_WEIGHT = 0.5
SOM_CHUNK = 4096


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


def cap_weights(
    weight: Array, size: int, cap: int = R1_CAP
) -> tuple[Array, float, int]:
    """Project non-negative weights onto the fixed multiplicity cap.

    Arguments
    ---------
    weight
        Relative weights with positive total mass.
    size, cap
        Resample size and maximum copies of each candidate.

    Returns
    -------
    tuple
        Normalised projected weights, moved mass and capped candidate count.

    Raises
    ------
    ValueError
        If weights are invalid, the cap is infeasible or iteration fails.
    """
    import numpy as np
    
    weight = np.asarray(weight, dtype=np.float64)
    if (
        weight.ndim != 1 or not np.isfinite(weight).all() or np.any(weight < 0)
        or not weight.sum() > 0 or size <= 0 or cap <= 0
    ):
        raise ValueError("invalid cap_weights input")
    w0 = weight / weight.sum()
    w = w0.copy()
    capped = np.zeros(w.size, bool)
    limit = cap / size
    for _ in range(100):
        over = w > limit * (1 + 1e-12)
        if not over.any():
            break
        capped |= over
        w[capped] = limit
        free = ~capped & (w > 0)
        if not free.any() or free.sum() * cap < size - capped.sum() * cap:
            raise ValueError("cap_weights is infeasible")
        w[free] *= (1 - capped.sum() * limit) / w[free].sum()
    else:
        raise ValueError("cap_weights did not converge")
    moved_mass = float(np.clip(w0 - w, 0, None).sum())
    return w, moved_mass, int(capped.sum())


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


def kish(weight: Array) -> float:
    """Return the Kish effective sample size.

    Arguments
    ---------
    weight
        Positive weights or multiplicities.

    Returns
    -------
    float
        Squared total weight divided by the squared-weight sum.
    """
    import numpy as np
    
    weight = np.asarray(weight, dtype=np.float64)
    return float(np.sum(weight) ** 2 / np.sum(weight ** 2))


def r1_multiplicity(
    q: Array, ref_cell: Array, ref_source: Array, size: int, seed: int,
    lam: float = R1_MANYBAND_WEIGHT, cap: int = R1_CAP,
) -> tuple[Array, dict]:
    """Resample one inner part with quality shares and capped occupancy weights.

    Arguments
    ---------
    q
        Target fractions for every SOM cell.
    ref_cell, ref_source
        Candidate cells and supplied label-source codes.
    size, seed
        Part size and fixed resampling seed.
    lam, cap
        Many-band quality share and maximum candidate multiplicity.

    Returns
    -------
    tuple
        Multiplicities and JSON-compatible diagnostics.

    Raises
    ------
    RuntimeError
        If systematic resampling violates its size or cap.
    ValueError
        If the cap is infeasible or the weights are invalid.
    """
    import numpy as np
    
    q = np.asarray(q, dtype=np.float64)
    ref_cell = np.asarray(ref_cell, dtype=np.int64)
    ref_source = np.asarray(ref_source)
    quality = np.where(ref_source == 0, 1.0, np.where(ref_source == 1, lam, 0.0))
    neff = np.bincount(ref_cell, quality, minlength=len(q))
    supported = neff > 0
    budget = np.where(supported, q, 0)
    w0 = np.divide(budget, neff, out=np.zeros(len(q)), where=supported)[ref_cell]
    w0 *= quality
    if not w0.sum() > 0:
        raise ValueError("R1 has no supported target mass")
    w0 /= w0.sum()
    w, moved, n_capped = cap_weights(w0, size, cap)
    mult = systematic(w, size, seed, ref_cell)
    if mult.sum() != size or mult.max() > cap:
        raise RuntimeError("R1 multiplicity violates its size or cap")
    realised = np.bincount(ref_cell, mult, minlength=len(q)) / size
    ess = kish(mult[mult > 0])
    unique = int(np.count_nonzero(mult))
    diag = {
        "n_candidates": int(len(ref_cell)), "size": int(size), "cap": int(cap),
        "lambda": float(lam), "seed": int(seed),
        "unsupported_mass": float(q[~supported].sum()),
        "unsupported_cells": int(np.count_nonzero((q > 0) & ~supported)),
        "moved_mass": moved, "n_capped": n_capped,
        "ess_weights": kish(w[w > 0]), "ess": ess, "ess_fraction": ess / size,
        "unique": unique, "unique_fraction": unique / size,
        "max_multiplicity": int(mult.max()),
        "cell_tv_distance": float(0.5 * np.abs(realised - budget / budget.sum()).sum()),
        "neff_ge_1": float(q[neff >= 1].sum()),
        "neff_ge_5": float(q[neff >= 5].sum()),
        "spec_share_after": float(mult[ref_source == 0].sum() / size),
        "manyband_share_after": float(mult[ref_source == 1].sum() / size),
    }
    return mult, diag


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


def _r1_samples(
    som: dict, matrix: Array, subset: dict[str, Array], test_catalog: dict[str, Array],
    depth: str, fit: Array, tune: Array, actual_seed: int,
) -> tuple[Array, Array, dict]:
    """Build separately resampled fit and tuning indices from their shared split.

    Arguments
    ---------
    som, matrix, subset, test_catalog, depth
        Validated map, labelled feature rows and scenario catalogues.
    fit, tune, actual_seed
        Shared inner partitions and their fixed seed.

    Returns
    -------
    tuple
        Shuffled fit indices, shuffled tuning indices and part diagnostics.
    """
    import numpy as np
    
    source = np.where(
        np.isfinite(np.asarray(subset["redshift"], dtype=np.float64)), 0, 1
    )
    codebook = som["codebook"]
    cell = som_assign(codebook, matrix)[0]
    test_cell = som_assign(codebook, features(test_catalog, depth)[0])[0]
    if "group" in som:
        unit = som["group"][cell]
        test_unit = som["group"][test_cell]
        n_units = som["n_groups"]
    else:
        unit = cell
        test_unit = test_cell
        n_units = som["rows"] * som["columns"]
    q = target_fraction(test_unit, n_units)
    takes = []
    diagnostics = {"cap": R1_CAP, "lambda": R1_MANYBAND_WEIGHT}
    if "group" in som:
        diagnostics["units"] = "groups"
        diagnostics["n_units"] = n_units
    for part, index in (("fit", fit), ("tune", tune)):
        mult, diag = r1_multiplicity(
            q, unit[index], source[index], len(index),
            derive_seed("r1", actual_seed, part),
        )
        take = np.repeat(index, mult)
        take = take[np.random.default_rng(
            derive_seed("r1-shuffle", actual_seed, part)
        ).permutation(take.size)]
        takes.append(take)
        diagnostics[part] = diag
    return takes[0], takes[1], diagnostics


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
) -> dict:
    """Train an R0 or R1 model after label selection and duplicate exclusion.

    Arguments
    ---------
    train_catalog, test_catalog
        Supplied catalogues with their original file row order.
    task
        Task-set number, from 1 through 4.
    recipe
        R0 original rows or R1 capped SOM occupancy resampling.
    seed
        Integer inner-split seed, or None for the deterministic derived seed.
    entry, version
        Build metadata stored exactly as supplied.
    som
        Portable SOM required for R1 and forbidden for R0.

    Returns
    -------
    dict
        Portable model and its complete configuration and row accounting.

    Raises
    ------
    ValueError
        If the task or recipe is unsupported.
    TypeError
        If the seed or build metadata has the wrong type.
    """
    import numbers
    
    import numpy as np
    
    if task not in LABEL_POLICY or recipe not in ("R0", "R1"):
        raise ValueError("only task sets 1-4 and recipes R0 or R1 are supported")
    if seed is not None and (isinstance(seed, bool) or not isinstance(
        seed, numbers.Integral
    )):
        raise TypeError("seed must be an integer or None")
    if not isinstance(entry, str) or not isinstance(version, str):
        raise TypeError("entry and version must be strings")
    
    if (recipe == "R0" and som is not None) or (recipe == "R1" and som is None):
        raise ValueError("R1 requires a SOM; R0 forbids a SOM")
    
    # Select labelled rows without test duplicates, retaining file order.
    depth = infer_depth(test_catalog)
    if recipe == "R1":
        som = _validate_som(som, depth)
    simulation = infer_simulation(train_catalog)
    policy = LABEL_POLICY[task]
    zmax = REDSHIFT_MAX.get(simulation, 3.0)
    redshift, keep = labels(train_catalog, policy, zmax)
    duplicate = duplicate_mask(train_catalog, test_catalog)
    rows = np.flatnonzero(keep & ~duplicate)
    subset = {key: value[rows] for key, value in train_catalog.items()}
    matrix, names = features(subset, depth)
    selected_redshift = redshift[rows]
    group = groups(subset)
    actual_seed = (
        derive_seed("inner", task, simulation, depth, policy)
        if seed is None else int(seed)
    )
    fit, tune = grouped_split(group, FZB_CONFIG["trainfrac"], actual_seed)
    if recipe == "R1":
        take_fit, take_tune, r1 = _r1_samples(
            som, matrix, subset, test_catalog, depth, fit, tune, actual_seed
        )
        take_all = np.concatenate([take_fit, take_tune])
        fzb = fzb_train(
            matrix[take_fit], selected_redshift[take_fit],
            matrix[take_tune], selected_redshift[take_tune],
            matrix[take_all], selected_redshift[take_all], FZB_CONFIG,
        )
    else:
        fzb = fzb_train(
            matrix[fit], selected_redshift[fit], matrix[tune], selected_redshift[tune],
            matrix, selected_redshift, FZB_CONFIG,
        )
    
    model = _model_metadata(
        entry, version, task, simulation, depth, recipe, policy, zmax, actual_seed,
        names, keep, duplicate, rows, fit, tune, group, fzb,
    )
    if recipe == "R1":
        model["som"] = som
        model["r1"] = r1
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
    model: dict, test_catalog: dict[str, Array]
) -> tuple[Array, Array, Array]:
    """Estimate densities and grid modes in test-file row order.

    Arguments
    ---------
    model
        Portable trained runtime model.
    test_catalog
        Test catalogue with integer object identifiers.

    Returns
    -------
    tuple
        PDFs, redshift modes and int64 object identifiers.

    Raises
    ------
    TypeError
        If test object identifiers are not integer typed.
    """
    import numpy as np
    
    object_id = np.asarray(test_catalog["object_id"])
    if not np.issubdtype(object_id.dtype, np.integer):
        raise TypeError("test object_id must have integer dtype")
    matrix, _ = features(test_catalog, model["depth"])
    pdfs = fzb_predict(model["fzb"], matrix)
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
    """
    import os
    import pickle
    
    with open(os.fspath(path), "xb") as stream:
        pickle.dump(model, stream, protocol=5)


def load_model(path: object) -> dict:
    """Load a runtime model with restricted NumPy and builtin globals.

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
        If the runtime format or version is unsupported.
    """
    import os
    import pickle
    
    class _ModelUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> object:
            if module == "numpy" or module.startswith("numpy.") or (
                module == "builtins" and name in {
                    "bytearray", "complex", "frozenset", "set", "slice"
                }
            ):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"forbidden pickle global {module}.{name}")
    
    with open(os.fspath(path), "rb") as stream:
        model = _ModelUnpickler(stream).load()
    if (
        not isinstance(model, dict) or model.get("format") != MODEL_FORMAT
        or model.get("format_version") != MODEL_FORMAT_VERSION
    ):
        raise ValueError("unsupported model format or version")
    return model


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


def run_training_and_estimation(
    task: int, train_file: object, test_file: object, output_file: object
) -> dict:
    """Train with default metadata and write a supplied test file's estimates.

    Arguments
    ---------
    task
        Task-set number supplied by the entry wrapper.
    train_file, test_file, output_file
        Paths supplied positionally by the harness.

    Returns
    -------
    dict
        Portable trained model, ignored by the harness.
    """
    train_catalog = read_catalog(train_file)
    test_catalog = read_catalog(test_file)
    model = train(train_catalog, test_catalog, task)
    pdfs, _, object_id = estimate(model, test_catalog)
    write_estimate(output_file, pdfs, object_id)
    return model
