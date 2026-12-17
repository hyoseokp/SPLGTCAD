# Release notes

## 0.3.0

- Added StackDG for the isolated three-sheet DG family. The stack CLI and solve_stack MCP tool report model digests and per-sheet currents.
- Compare the two positive operators against direct and two-grid controls. Reproduce fitting and gradient checks with benchmarks/train_stackdg.py.
- Requires the matched TorchTCAD 0.3.0 engine. The original Nanosheet API retains its own domain.

## 0.2.0

First public, independently installable SPLGTCAD distribution. Includes the Nanosheet API, operator inspection, DC and 1 MHz AC calls, refined comparisons, terminal gradients, inverse design, CLI, MCP and offline citation records. The matched TorchTCAD release owns the shared device solver and frozen runtime weights. The repository includes training and numerical validation scripts.
