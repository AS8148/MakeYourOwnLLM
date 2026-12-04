"""The data config configs/data/math_code.json passes the catalog checks and its filters load."""

import json
import os

import pytest

from nanochat.datapipe import load_filter
from scripts.prepare_data import check_catalog

CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "data"
)


def read_config(name):
    """The data config configs/data/<name>.json."""
    with open(os.path.join(CONFIG_DIR, f"{name}.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def config_sources(name):
    """(kind, alias, spec) for every source of a data config."""
    config = read_config(name)
    return [
        (kind, alias, spec) for kind in ("pretrain", "sft") for alias, spec in config[kind].items()
    ]


@pytest.mark.parametrize("kind, alias, spec", config_sources("math_code"))
def test_math_code_config_uses_only_catalog_datasets(kind, alias, spec):
    check_catalog(kind, alias, spec)


@pytest.mark.parametrize("kind, alias, spec", config_sources("math_code"))
def test_math_code_config_filters_resolve_to_functions(kind, alias, spec):
    if "filter" in spec:
        assert callable(load_filter(spec["filter"]))


def test_math_code_config_shares_only_identical_sources_with_baseline():
    # The pipeline rebuilds a source whose spec changed, so an alias with two specs would be
    # rebuilt whenever the other config is used.
    baseline = {(kind, alias): spec for kind, alias, spec in config_sources("baseline")}
    for kind, alias, spec in config_sources("math_code"):
        assert baseline.get((kind, alias), spec) == spec, (
            f"{kind} alias {alias} differs from the baseline config"
        )
