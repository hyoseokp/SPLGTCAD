# Release notes

## Unreleased

- solvers.json lists the five related solvers (TorchFDTD, SPLG-FDTD, SPECTRA-RCWA, TorchTCAD, SPLGTCAD) with scope, install, MCP command and citation; AGENTS.md points to it.

## 0.4.0

- Add StackDG.gradients, inverse_design, layer and field_layer for geometry-conditioned corrections on the isolated three-sheet device.
- Add stack-design and two new MCP tools. Compare initial and selected geometries on finer grids through the matched TorchTCAD 0.4.0 engine.
- The two published StackDG checkpoints and their training records are unchanged.

## 0.3.0

- Added StackDG for the isolated three-sheet DG family. The stack CLI and solve_stack MCP tool report model digests and per-sheet currents.
- Compare the two positive operators against direct and two-grid controls. Reproduce fitting and gradient checks with benchmarks/train_stackdg.py.
- Requires the matched TorchTCAD 0.3.0 engine. The original Nanosheet API retains its own domain.

## 0.2.0

First public, independently installable SPLGTCAD distribution. Includes the Nanosheet API, operator inspection, DC and 1 MHz AC calls, refined comparisons, terminal gradients, inverse design, CLI, MCP and offline citation records. The matched TorchTCAD release owns the shared device solver and frozen runtime weights. The repository includes training and numerical validation scripts.
