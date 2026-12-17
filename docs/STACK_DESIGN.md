# Inverse design with the three-sheet StackDG model

The learned operator adjusts a fixed, isolated three-sheet mesh. The coefficients depend on geometry. StackDG keeps the supplied checkpoint fixed, rebuilds the corrected transport and confinement operators for each geometry and differentiates the resulting DC solution. The admitted device and bias window are documented in the [model description](STACKDG.md).

## First calculation

~~~console
splgtcad stack-design --gradients -o sensitivity.json
splgtcad stack-design --backend cuda --reference-grid control -o inverse.json
~~~

The optimizer varies gate length, width and thickness to maximize ON drain current. The gate moves between 0 and 0.70 V at Vd = 0.70 V. The default OFF current limit is 70% of the starting value. The combined silicon area cannot increase. The default starting dimensions of 12, 15 and 5 nm give 219 nm² across the three chamfered sheets. The optimizer uses a local gradient method and reports feasibility separately from the drive ratio.

Use the matched TorchTCAD installation for a conducting substrate or for coupled interband and gate tunneling. StackDG has no training data for those physical variants.

## Sensitivities

~~~python
from splgtcad import StackDG

p = StackDG()
r = p.gradients(
    gate_V=[0., .35, .7], drain_V=.7,
    variables=("length_nm","width_nm","height_nm","gate_shift_V"),
)
for point in r["points"]:
    drain, gate = point["sensitivities"]
    print(point["V"]["gate"], drain["gradient"]["length_nm"])  # A/nm
    print(gate["gradient"]["gate_shift_V"])                    # F
print(r["stats"]["weights_sha256"])
~~~

The input dimensions are in nm. The returned gate slope is a DC derivative. The optional gate voltage shift moves the complete bias path within the supported range. Drain voltage takes one of two discrete values. No drain derivative is provided in this family.

At each bias the implementation solves the transposed, row-scaled DD and two-potential DG system. It evaluates the design partials at the same free state with perturbed mesh coordinates, material weights and StackDG coefficients. An endpoint of the training domain uses an inward difference. There is no differentiation through remeshing or Newton iteration choices. See the [derivation and field units](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/docs/ADJOINT.md).

## Fit or optimize a custom loss

Install the torch extra and use FP64 tensors. The terminal layer accepts one sample or a leading batch shape. Its default output has the two bias points on the penultimate axis, with drain current and gate charge on the last axis.

~~~python
import torch
from splgtcad import StackDG

p = StackDG()
x = torch.tensor([12., 15., 5.], dtype=torch.float64, requires_grad=True)
terminal = p.layer()
y = terminal(x)
off, on = y[:, 0]
loss = -torch.log(on / 5e-4) + 0.10 * torch.log(off / 1e-10)
loss.backward()
print(x.grad)
~~~

To incorporate fields directly, select a subset of outputs. This layer takes one sample and applies the combined pullback of the scalar loss once per contributing bias.

~~~python
x.grad = None
fields = p.field_layer(gate_V=[.7], fields=("sheet_A", "active_volume_nm3", "n_cm3"))
a = fields(x)
electrons = (a["active_volume_nm3"] * a["n_cm3"]).sum() * 1e-21
objective = -torch.log(a["sheet_A"].sum() / 5e-4) + 0.03 * torch.log(electrons)
objective.backward()
print(x.grad)
~~~

The PyTorch adapters implement first derivatives only. A batched terminal call still solves samples sequentially. Training the operator weights, differentiating topology changes and AC or transient sensitivities are outside the current API.

## Verify and re-optimize

~~~python
from splgtcad import StackDG
from torchtcad.gaa3d import verify_design, refine_design

solution = StackDG().inverse_design(backend="cuda", off_fraction=.70)
if not solution["success"]:
    raise RuntimeError(solution["message"])
candidate = solution["history"][solution["selected"]]
print(candidate["geometry_nm"], candidate["charge_over_drive_s"])

# The initial search has a margin relative to a separate 75% limit.
test = verify_design(solution, grid="control", backend="cuda", off_fraction=.75)
print(test["feasible"], test["drive_improved"], test["ratio"])
polished = refine_design(solution, grid="control", backend="cuda", off_fraction=.745)
if polished["success"]:
    print(polished["history"][polished["selected"]]["geometry_nm"])
~~~

The first direct verification runs both starting and selected devices on the same finer mesh without learned corrections. The optional refinement recalculates the reference and uses adjoints of those direct equations to change the dimensions again. The previous converged state is only an initial guess. Every new shape must pass Newton convergence, current, charge and cross-section checks.

Inspect the charge swing alongside the current gain. The static charge-to-drive ratio excludes the circuit load and switching trajectory. The [measured design study](ADJOINT_RESULTS.md) reports actual results for both families, including cases where the two metrics favor different geometries.

## Reproduction

Use the [matched engine benchmark](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/benchmarks/stack_adjoint.py) with the family set to `stackdg-anchored` or `stackdg`. The [standalone check](../benchmarks/stack_design_check.py) compares the geometry derivatives against independent forward solutions. For local agents the two stdio tools are `stack_gradients` and `stack_inverse_design`. Capture the package version, weight digest, command, grid and voltage path with the result.
