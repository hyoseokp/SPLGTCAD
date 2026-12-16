# SPLGTCAD

[![Check installed packages](https://github.com/hyoseokp/SPLGTCAD/actions/workflows/test.yml/badge.svg)](https://github.com/hyoseokp/SPLGTCAD/actions/workflows/test.yml)
[PyPI](https://pypi.org/project/splgtcad/) · [Releases](https://github.com/hyoseokp/SPLGTCAD/releases) · [Agent guide](AGENTS.md) · [MCP](docs/AGENT_QUICKSTART.md) · [Model card](MODEL_CARD.md) · [Citation](CITATION.cff)

**SPLGTCAD** predicts bounded corrections to a coarse semiconductor mesh and solves the resulting drift–diffusion equations. One face contributes opposite fluxes to its two neighbors. The corrections remain fixed across voltage steps. Compare a corrected result and the uncorrected grid against a direct, denser calculation before using the design.

![Independent current and charge comparison for three GAA operators](docs/images/TorchTCAD_Validation_summary.png)

## Start on CPU

~~~console
python -m pip install splgtcad
splgtcad capabilities
splgtcad smoke --closure balanced
splgtcad solve --closure balanced --gate 0 0.35 0.7
splgtcad check --closure balanced
splgtcad cite --format bibtex
~~~

This installs the [matching TorchTCAD engine](https://github.com/hyoseokp/TorchTCAD) and its shared weight registry. No training, external model service or GPU is needed. An alternative installation from the two GitHub release wheels is available.

~~~console
python -m pip install https://github.com/hyoseokp/TorchTCAD/releases/download/v0.2.0/torchtcad-0.2.0-py3-none-any.whl https://github.com/hyoseokp/SPLGTCAD/releases/download/v0.2.0/splgtcad-0.2.0-py3-none-any.whl
~~~

## Python

~~~python
from splgtcad import Nanosheet, citation

d = Nanosheet(length_nm=20.0, height_nm=6.0, underlap_nm=0.0, workfunction_V=-0.08)
r = d.solve(gate_V=[0, 0.35, 0.7], closure="balanced")
assert r.ok
print(r.current("drain").tolist())
print(r.charge("gate").tolist())
print(d.coefficients("balanced")["weights_sha256"])
print(citation())
~~~

## Select an operator

| Name | Drain | Supported use |
|---|---|---|
| current | 0.70 V | DC transfer current |
| balanced | 0.70 V | Joint DC current and charge |
| sweep | 0 to 0.70 V | DC and exploratory 1 MHz small-signal AC |

All three models assume a 300 K n-channel rectangular silicon sheet, fixed 40 nm extent, 90 nm² cross-section and 1 nm EOT. Gate bias stays between 0 and 0.7 V. See [exact limits and model fingerprints](MODEL_CARD.md). Outside this family use the direct solver. The calibration targets are synthetic numerical solutions. These experiments do not establish advanced-node process accuracy.

## CUDA, gradients and inverse design

~~~console
python -m pip install "splgtcad[cuda12]"
torchtcad doctor
splgtcad smoke --backend cuda --closure sweep
splgtcad solve --backend cuda --closure sweep --drain 0.35 --ac -o sweep1
torchtcad verify sweep1
splgtcad gradient --closure balanced
splgtcad inverse --closure balanced --geometry-only --verify-resolution 2.25 -o design1
~~~

An inverse run searches the coarse model and re-solves the starting and selected designs with the correction disabled on a finer mesh. Inspect the verified flag and the original curves. A static gate-charge change divided by drive current is a proxy for switching time.

![Drive current, leakage and charge at independently verified geometries](docs/images/TorchTCAD_GAA_tradeoffs.png)

## Reuse

- [Training and validation](docs/REPRODUCE.md) contains the actual scripts, seeds and independent controls.
- [Agent instructions](AGENTS.md) and a [local MCP example](mcp.example.json) cover machine discovery and result verification.
- Install the MCP extra and run `splgtcad mcp` to expose eight local tools. The server takes JSON inputs and does not execute supplied code.
- For an editable checkout, install the matching engine first and run `python -m pip install -e ".[test,mcp]"` and `python -m pytest -m "not cuda"`.

## Citation

Park, Hyoseok (2026). *SPLGTCAD*, version 0.2.0. [Software release](https://github.com/hyoseokp/SPLGTCAD/releases/tag/v0.2.0). Record the operator digest and the TorchTCAD version. The [BibTeX entry](CITATION.bib) and the [CFF record](CITATION.cff) refer to this software. No DOI is assigned.

Alpha research software. See [license](LICENSE) and [notices](NOTICES.md).
