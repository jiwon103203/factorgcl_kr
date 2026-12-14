import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from factorgcl.data.prepare import prepare_panel  # noqa: E402
from factorgcl.data.synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def small_raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    make_synthetic(d, n_stocks=80, start="2016-01-01", end="2017-12-31", seed=3)
    return d


@pytest.fixture(scope="session")
def small_panel_dir(small_raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    prepare_panel(small_raw / "prices.parquet", small_raw / "industry.csv", out)
    return out
