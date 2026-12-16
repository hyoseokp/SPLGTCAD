"""Validate the user-visible release and offline citations."""

import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import splgtcad

ROOT = Path(__file__).resolve().parents[1]


def test_packaged_citations():
    rec = splgtcad.citation()
    assert rec["version"] == metadata.version("splgtcad")
    assert rec["repository"] == "https://github.com/hyoseokp/SPLGTCAD"
    assert rec["url"] == rec["repository"] + "/releases/tag/v" + rec["version"]
    assert rec["doi"] is None
    for fmt, suffix in [("cff", "cff"), ("bibtex", "bib")]:
        p = subprocess.run(
            [sys.executable, "-m", "splgtcad", "cite", "--format", fmt],
            stdout=subprocess.PIPE,
            check=True,
            text=True,
        )
        assert p.stdout.strip() == (ROOT / ("CITATION." + suffix)).read_text(encoding="utf8").strip()
    assert splgtcad.capabilities()["citation"] == rec


def test_cli_ownership_and_help():
    entries = metadata.distribution("splgtcad").entry_points
    assert {e.name for e in entries if e.group == "console_scripts"} == {"splgtcad"}
    result = subprocess.check_output([sys.executable, "-m", "splgtcad", "--version"], text=True)
    assert result.strip() == "SPLGTCAD " + splgtcad.__version__
    cfg = json.loads((ROOT / "mcp.example.json").read_bytes())
    assert "splgtcad[mcp]==" + splgtcad.__version__ in cfg["mcpServers"]["splgtcad"]["args"]
