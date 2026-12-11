import datetime
import json
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REFERENCE_DIR = Path(__file__).parent / "reference_data"


def pytest_addoption(parser):
    parser.addoption(
        "--plot", action="store_true", default=False, help="produce plots for the tests that support them"
    )
    parser.addoption(
        "--update-reference",
        action="store_true",
        default=False,
        help=(
            "overwrite the stored reference values in tests/reference_data/ with the "
            "current output instead of comparing against them. Use only in a dedicated "
            "commit that explains why the numbers changed."
        ),
    )


@pytest.fixture
def plot(request):
    return request.config.getoption("--plot")


def _provenance():
    """Where the stored numbers came from, so a reviewer can judge a change."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=Path(__file__).parent, check=True,
        ).stdout.strip()
    except Exception:
        commit = "unknown"
    versions = {}
    for package in ["numpy", "scipy", "astropy", "lalsuite"]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "generated_at_commit": commit,
        "generated_on": datetime.date.today().isoformat(),
        "package_versions": versions,
    }


class ReferenceStore:
    """Compare numbers against a JSON file in tests/reference_data/, or rewrite it.

    Usage in a test::

        reference.check("fisher_ET_TaylorF2", labels, values, rtol=1e-4)

    Normal run: fail if any value differs beyond the tolerance, printing a table
    of the stored value, the new value and the relative difference.
    With ``pytest --update-reference``: write the current values to the file and
    skip the test, so the change shows up as a readable diff in the pull request.
    """

    def __init__(self, request):
        self.update = request.config.getoption("--update-reference")

    def check(self, name, labels, values, rtol, atol=0.0):
        labels = list(labels)
        values = np.asarray(values, dtype=float).ravel()
        assert len(labels) == len(values), "one label per value"
        path = REFERENCE_DIR / f"{name}.json"

        if self.update:
            REFERENCE_DIR.mkdir(exist_ok=True)
            content = {
                "description": f"Reference values for {name}; regenerate with pytest --update-reference",
                **_provenance(),
                "values": {label: float(value) for label, value in zip(labels, values)},
            }
            path.write_text(json.dumps(content, indent=2) + "\n")
            pytest.skip(f"reference values written to {path.relative_to(REFERENCE_DIR.parent.parent)}")

        if not path.exists():
            pytest.fail(
                f"no stored reference {path.name}; create it with "
                f"pytest {path.parent.parent.name}/... --update-reference"
            )

        stored = json.loads(path.read_text())["values"]
        assert list(stored) == labels, (
            f"stored labels {list(stored)} differ from computed labels {labels}"
        )
        expected = np.array(list(stored.values()))
        close = np.isclose(values, expected, rtol=rtol, atol=atol)
        if not close.all():
            rows = [
                f"  {label:28s} stored {old: .6e}  new {new: .6e}  rel.diff {abs(new - old) / max(abs(old), 1e-300):.2e}"
                + ("  <--" if not ok else "")
                for label, old, new, ok in zip(labels, expected, values, close)
            ]
            pytest.fail(
                f"values differ from {path.name} (rtol={rtol}, atol={atol}):\n"
                + "\n".join(rows)
                + "\nIf the change is intended, run pytest --update-reference and commit the new file."
            )


@pytest.fixture
def reference(request):
    return ReferenceStore(request)


@pytest.fixture
def gw170817_params():
    params = {
        'mass_1_source': 1.4957673,
        'mass_2_source': 1.24276395,
        'redshift': 0.00980,
        'luminosity_distance': 43.74755446,
        'theta_jn': 2.545065595974997,
        'ra': 3.4461599999999994,
        'dec': -0.4080839999999999,
        'psi': 0.,
        'phase': 0.,
        'geocent_time': 1187008882.4,
        'a_1':0.005136138323169717,
        'a_2':0.003235146993487445,
        'lambda_1':368.17802383555687,
        'lambda_2':586.5487031450857,
    }
    return pd.DataFrame.from_dict({
        param: np.array([value])
        for param, value in params.items()}
    )
