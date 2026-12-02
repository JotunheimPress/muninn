"""The version is set once, is valid PEP 440, and every release has a changelog entry."""
import importlib.metadata
import pathlib
import re

import muninn

ROOT = pathlib.Path(__file__).resolve().parent.parent

# PEP 440 public versions, the forms Muninn uses: N.N.N, then aN / bN / rcN, .postN, .devN.
PEP440 = re.compile(r"^\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$")


def test_version_is_pep440():
    assert PEP440.match(muninn.__version__), muninn.__version__


def test_installed_metadata_matches():
    assert importlib.metadata.version("muninn") == muninn.__version__


def test_changelog_has_this_version_and_an_unreleased_section():
    text = (ROOT / "CHANGELOG.md").read_text()
    assert re.search(rf"^## {re.escape(muninn.__version__)} - \d{{4}}-\d{{2}}-\d{{2}}$", text, re.M)
    assert "## Unreleased" in text.split(f"## {muninn.__version__}")[0]
