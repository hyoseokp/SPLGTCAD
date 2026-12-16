# SPLGTCAD

[GitHub](https://github.com/hyoseokp/SPLGTCAD) · [Agent instructions](https://github.com/hyoseokp/SPLGTCAD/blob/main/AGENTS.md) · [Model card](https://github.com/hyoseokp/SPLGTCAD/blob/main/MODEL_CARD.md) · [Validation](https://github.com/hyoseokp/SPLGTCAD/blob/main/docs/REPRODUCE.md) · [Cite](https://github.com/hyoseokp/SPLGTCAD/blob/main/CITATION.cff)

**SPLGTCAD** uses geometry-conditioned, positive coefficients in a finite-volume semiconductor solver. Each face contributes equal and opposite flux to adjacent control volumes. The electrical state is solved with the corrected operators on a 270-node mesh.

## Install and verify

```console
python -m pip install splgtcad
splgtcad info
splgtcad check --closure balanced
splgtcad solve --closure sweep --drain 0.35 --ac
splgtcad cite --format bibtex
```

Installing SPLGTCAD pulls in the matched [TorchTCAD](https://github.com/hyoseokp/TorchTCAD) engine and frozen operator weights. No model download or training is needed at runtime. The default is CPU. Install `splgtcad[cuda12]` to enable NVIDIA CUDA or `splgtcad[mcp]` for the local stdio tool server.

```python
from splgtcad import Nanosheet, citation

sheet = Nanosheet(length_nm=20, height_nm=6, underlap_nm=0, workfunction_V=-0.08)
r = sheet.solve(gate_V=[0, 0.35, 0.7], closure="balanced")
assert r.ok
print(r.current("drain").tolist())
print(r.charge("gate").tolist())
print(citation())
```

## Use within the supported family

One synthetic rectangular Si n-channel nanosheet at 300 K with a grounded source, fixed 90 nm² cross-section, 40 nm extent and 1 nm EOT. The current and balanced models use 0.7 V drain. The sweep model covers 0 to 0.7 V drain and an exploratory 1 MHz AC check. Gate voltages span 0 to 0.7 V. Inspect the exact geometry limits with `splgtcad info` and compare against a direct fine solve before drawing design conclusions.

This is **alpha research software**. The reference curves come from numerical simulations. They do not establish agreement with measured advanced-node silicon. Code is MIT licensed.

## Citation

Park, Hyoseok (2026). *SPLGTCAD*, version 0.2.0. [Software and citation metadata](https://github.com/hyoseokp/SPLGTCAD/releases/tag/v0.2.0). For a device study, record the operator name, SHA-256 and the TorchTCAD version.
