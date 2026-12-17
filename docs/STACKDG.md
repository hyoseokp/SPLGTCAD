# StackDG for a three-sheet transistor

StackDG predicts seven positive spatial operator multipliers, then solves the coupled device equations. The forward model computes drain current, terminal charges and internal states from the corrected fluxes. Each edge enters its two endpoint equations with opposite signs. There is no current lookup table or output correction at inference.

Start with a small DC run. The package installs its matching TorchTCAD version and the two frozen checkpoints. No network access is needed after installation.

~~~python
from splgtcad import StackDG
from torchtcad import load

n = StackDG(length_nm=12, width_nm=15, height_nm=5)
r = n.solve([0.0, 0.35, 0.7], drain_V=0.7, keep_fields=True)
assert r.ok
print(r.current(), r.charge("gate"))
print(r.points[0]["sheet_A"])
print(n.coefficients()["weights_sha256"])
load(r.save("three-sheet")).export_html("three-sheet.html", point=None)
~~~

~~~console
splgtcad stack --info
splgtcad stack --coefficients
splgtcad stack --drain 0.05 --gate 0 0.35 0.7 --fields -o device
torchtcad verify device
torchtcad export device --all-points -o device.html
splgtcad cite --format bibtex
~~~

For high throughput, install the cuda12 extra, run `torchtcad doctor` and confirm CUDA and cuDSS. The default backend is CPU. Use the following commands in a fresh directory, with sufficient GPU memory for the selected grid.

~~~console
splgtcad stack --backend cuda --method direct --grid coarse --steps 31 -o plain
splgtcad stack --backend cuda --closure stackdg --steps 31 -o geometry
splgtcad stack --backend cuda --closure stackdg-anchored --steps 31 -o anchored
splgtcad stack --backend cuda --method direct --grid control --steps 31 -o control
splgtcad stack --backend cuda --method ramp --grid control --steps 31 -o ramp
torchtcad compare ramp control --rtol 1e-6
~~~

The control grid has 36,987 vertices and 196,896 elements. The full grid uses 456,370 vertices and 2,592,483 elements. Large solves can require tens of GB of GPU and host memory. Keep fields disabled for large sweeps unless the volume data are needed.

## Family and inputs

This is an isolated silicon nFET with three chamfered sheets, shared contacts, explicit oxide and spacer regions, a grounded isolated handle and 3D density-gradient equations for both carrier types. The direct device generator also supports a connected substrate, a punch-through stopper and leakage. StackDG does not apply to those variants. Run [TorchTCAD GAA3D](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/docs/GAA3D.md) for that physics. The legacy Nanosheet class has different geometry and bias limits.

| Input | Supported values |
|---|---|
| length_nm | 10.75 to 13.25 |
| width_nm | 13.25 to 16.75 |
| height_nm | 4.5 to 5.5 |
| Other geometry and physics | Isolated GAA3D defaults, 300 K, no additional tunneling |
| Gate | 0 to 1.5 V, DC |
| Drain | 0.05 or 0.70 V |
| Source and body | Ground |
| Operator grid | coarse, 8,759 vertices, 43,626 tetrahedra, 23,606 free unknowns |

`StackDG` rejects geometry outside this numerical design box. Its boundaries are input guards. They do not guarantee a given accuracy inside the box.

## Methods

| method | Equations used for output | grid |
|---|---|---|
| learned | Corrected coarse DG equations, default | coarse |
| direct | Original equations, no learned correction | Any |
| guided | Original equations after a learned coarse predictor at each step | intermediate through full |
| ramp | Learned prediction during initialization and drain ramp, native predictor on gate changes | intermediate through full |
| two-grid | Original equations with untrained coarse prediction | intermediate through full |

The initial guess changes the Newton trajectory. The guided, ramp and two-grid options enforce the original equations on the requested output mesh. For a direct comparison, `n.compare(gate_V=[0, 0.35, 0.7], backend="cuda")` solves three separate curves and reports relative errors, including Qg. Its single-run timings include first-use overhead. Use repeated, warmed runs for performance studies.

## Checkpoints and data split

Let x be the deviations from (12, 15, 5) nm divided by (1.25, 1.75, 0.5) nm. The feature vector contains a constant, tanh of each coordinate and tanh of the length–height and width–height products. A 6 × 7 fitted matrix and bounded tanh output produce log corrections. The seven controls act on junction, shell and channel electrostatics, channel and extension transport, DG stiffness and the interface term. The model hash and actual coefficients are retained in the run. The fine-grid guidance metadata also includes its coarse-grid solve.

- `stackdg` was fitted on 11 geometries including the nominal geometry, using 13 gate points per device at drain 0.05 V. Reference targets were computed on the control grid.
- `stackdg-anchored` keeps the geometry slopes and updates only the seven intercepts using 13 low-drain I and Q points from the nominal full mesh. It was an exploratory follow-up after reviewing the initial results. No 0.70 V current was used in the fit.
- The two held-out geometries were excluded from both optimization steps. On their 26 low-drain validation samples, the unmodified coarse, geometry-only and anchored models gave current MAREs of 7.49%, 1.29% and 4.52% relative to the control grid. The full grid is a different reference. Full-mesh evaluations used the same physical assumptions and a fresh equilibrium on each bias path.

Run the following from the SPLGTCAD checkout or source distribution after installing the release.

~~~console
python benchmarks/train_stackdg.py --check-gradients --backend cuda
python benchmarks/train_stackdg.py --backend cuda --out fit
python benchmarks/train_stackdg.py --regenerate --backend cuda --out fresh
~~~

The first command checks implicit derivatives against central differences. On an RTX 5880 Ada the 0.3.0 reproduction driver refitted the two weight matrices using the bundled numerical controls. The largest parameter difference from the frozen matrices was below 3 × 10⁻⁸. Small floating-point differences are expected across sparse solvers and library versions. The second starts from the bundled numerical targets, solves the coarse PDE for each update, and writes both fitted matrices and validation errors to fit/fit.json. The third also regenerates the control and full-mesh targets. The installed checkpoints are never overwritten.

## Interpretation of numerical controls

The following results describe the original reconstruction experiment on one NVIDIA RTX 5880 Ada. They are comparisons with a numerical full-grid solution. No foundry measurements were used. The first two numeric columns are 31-point mean absolute relative differences (MARE) in drain current, in percent. The other columns give the same metric for each held-out geometry.

| Method | Nominal 0.05 V | Nominal 0.70 V | Case A 0.05 V | Case A 0.70 V | Case B 0.05 V | Case B 0.70 V |
|---|---:|---:|---:|---:|---:|---:|
| Direct coarse | 11.24 | 5.48 | 13.10 | 6.57 | 9.26 | 4.65 |
| StackDG | 5.26 | 7.61 | 5.67 | 6.96 | 5.13 | 8.65 |
| Anchored | 1.93 | 2.84 | 1.98 | 2.49 | 2.41 | 3.56 |

Case A has (length, width, thickness) = (12.5, 14.3, 4.75) nm. Case B uses (11.425, 15.98, 5.21) nm. The maximum absolute relative OFF-current deviation of the anchored model across those four conditions was 17.58%. A low mean error can hide a much larger OFF error.

At the nominal 0.70 V drain, the full direct solve took 1,492.9 s in one run. Median coarse times after warm-up were 4.02 s direct and 3.96 s anchored, three trials per method. Most of the time reduction came from reducing the grid. The anchored method improved accuracy in these examples. Generating the initial reference controls and fitting the first operator took 466.1 s. The follow-up fit used a precomputed full reference and took 17.1 s, excluding generation of that reference. The complete guided solve took 1,556.9 s at this drain voltage. Restricting prediction to initialization and the drain ramp took 1,416.0 s. These timings are hardware and solver dependent.

Report the actual package versions, model digest, geometry, grid, bias list, initialization policy and conservation checks when reusing these results.
