# SPLGTCAD

[GitHub](https://github.com/hyoseokp/SPLGTCAD) · [Agent instructions](https://github.com/hyoseokp/SPLGTCAD/blob/main/AGENTS.md) · [Model card](https://github.com/hyoseokp/SPLGTCAD/blob/main/MODEL_CARD.md) · [Validation](https://github.com/hyoseokp/SPLGTCAD/blob/main/docs/REPRODUCE.md) · [Cite](https://github.com/hyoseokp/SPLGTCAD/blob/main/CITATION.cff)

**SPLGTCAD** uses geometry-conditioned, positive coefficients in a finite-volume semiconductor solver. Each face contributes equal and opposite flux to adjacent control volumes. The electrical state is solved with the corrected operators on a 270-node single-sheet or 8,759-node three-sheet mesh.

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

## Single-sheet family

One synthetic rectangular Si n-channel nanosheet at 300 K with a grounded source, fixed 90 nm² cross-section, 40 nm extent and 1 nm EOT. The current and balanced models use 0.7 V drain. The sweep model covers 0 to 0.7 V drain and an exploratory 1 MHz AC check. Gate voltages span 0 to 0.7 V. Inspect the exact geometry limits with `splgtcad info` and compare against a direct fine solve before drawing design conclusions.

This is **alpha research software**. The reference curves come from numerical simulations. They do not establish agreement with measured advanced-node silicon. Code is MIT licensed.

## Citation

Park, Hyoseok (2026). *SPLGTCAD*, version 0.4.0. [Software and citation metadata](https://github.com/hyoseokp/SPLGTCAD/releases/tag/v0.4.0). For a device study, record the operator name, SHA-256 and the TorchTCAD version.

## Three-sheet DC models

The additional StackDG API provides positive corrections for an isolated three-sheet nFET with electron and hole density gradients. The package includes a geometry-only fit and a nominal low-drain intercept update. Request a direct fine-grid correction or retain the 8,759-node result.

~~~console
splgtcad stack --info
splgtcad stack --coefficients
splgtcad stack --gate 0 0.35 0.7 --drain 0.05 --fields -o stack
torchtcad export stack --all-points -o stack.html
~~~

The supported drain voltages are 0.05 V and 0.70 V. See the [StackDG model scope](https://github.com/hyoseokp/SPLGTCAD/blob/v0.4.0/docs/STACKDG.md) for the three geometry coordinates, numerical validation and limitations. Use direct TorchTCAD for a connected substrate and leakage physics.

## Three-sheet inverse design

Run `splgtcad stack-design --gradients` for OFF and ON sensitivities. Remove `--gradients` to optimize the gate length, sheet width and thickness. Add `--reference-grid control` to check the initial and final geometries on an independent grid. The [first-order DC guide](https://github.com/hyoseokp/SPLGTCAD/blob/v0.4.0/docs/STACK_DESIGN.md) explains the mesh restrictions and the optional PyTorch adapter.
