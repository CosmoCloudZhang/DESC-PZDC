"""Check the card's constants without reading public data."""

import re
from pathlib import Path

from pipeline.data import load_config
from pipeline.data.scenarios import derive_seed, scenarios


def test_config_tables() -> None:
    """The data configuration preserves every expected table and key order."""
    config = load_config()
    assert list(config) == ["snapshot", "limits", "folds", "features"]
    for digest in (
        config["snapshot"]["checksums_sha256"],
        config["limits"]["source_sha256"],
        config["folds"]["summary_sha256"],
    ):
        assert re.fullmatch("[0-9a-f]{64}", digest)
    expected = config["folds"]["expected"]
    names = [
        f"T{task}_{simulation}_{depth}"
        for task in (1, 2, 3, 4)
        for simulation in ("CARDINAL", "FLAGSHIP")
        for depth in ("1YR", "10YR")
    ]
    assert list(expected) == names
    keys = ["seed", "n_rows", "n_leak", "n_groups", "n_multi_row_groups"]
    for fold in ("excluded", "train", "valid", "holdout"):
        keys.extend([f"n_{fold}", f"n_{fold}_spec", f"n_{fold}_manyband"])
    keys.append("n_strata")
    keys.extend(
        f"{name}_sha256" for name in ("fold", "leak", "group", "stratum", "file")
    )
    for values in expected.values():
        assert list(values) == keys
        assert values["n_excluded"] == values["n_leak"]
        assert sum(
            values[f"n_{fold}"] for fold in ("excluded", "train", "valid", "holdout")
        ) == 100000
        for key in keys[-5:]:
            assert re.fullmatch("[0-9a-f]{64}", values[key])
    for depth in ("1yr", "10yr"):
        assert list(config["limits"]["m1"][depth]) == list("ugrizyYJH")
    features = config["features"]["expected"]
    assert sum(len(value) for value in features.values()) == 18
    for surveys in features.values():
        for survey, values in surveys.items():
            assert re.fullmatch("[0-9a-f]{16}", values["f16"])
            assert re.fullmatch("[0-9a-f]{16}", values["e16"])
            assert len(values["n_limited"]) == (6 if survey == "rubin" else 9)


def test_config_explicit_path(tmp_path: Path) -> None:
    """A caller can supply an independent TOML path."""
    source = tmp_path / "data.toml"
    source.write_text("answer = 42\n")
    assert load_config(source) == {"answer": 42}


def test_config_seeds() -> None:
    """Every configured fold seed agrees with canonical scenario derivation."""
    expected = load_config()["folds"]["expected"]
    for scenario in scenarios():
        assert expected[scenario.v1_name]["seed"] == derive_seed(
            "split", scenario.task, scenario.simulation, scenario.depth
        )
