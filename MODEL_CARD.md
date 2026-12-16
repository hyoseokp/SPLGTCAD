# SPLGTCAD model card

The 3D operator takes a vector of four physical coordinates. A tanh network produces seven bounded log multipliers. Geometry-dependent basis functions weight longitudinal and transverse electrostatics, transport near source and drain, channel transport and Robin gate capacitance. Exponentiation preserves positive couplings. Each face supplies one flux and opposite endpoint contributions. No multiplier is fitted to the drain current after solving.

This construction preserves local flux cancellation. It does not guarantee Newton convergence, mesh-independent fields, universal accuracy, passive small-signal response or agreement with an actual manufacturing process. No voltage is a feature. All coefficients remain fixed over a sweep.

### Admitted inputs

| Quantity | Supported value |
|---|---|
| Device | One rectangular silicon n-channel nanosheet, standard template profiles |
| Gate length | 14 to 24 nm |
| Sheet thickness | 4.8 to 7.5 nm |
| Width | 90 nm² divided by thickness |
| Junction underlap | −1.5 to 1.5 nm. A negative value means overlap |
| Gate offset | −0.17 to 0.02 V relative to intrinsic Si |
| Extent and oxide | 40 nm total length and 1 nm EOT |
| Temperature and source | 300 K and grounded source |
| Gate | 0 to 0.7 V |
| Physics | Classical Boltzmann drift–diffusion, template doping and mobility, SRH and electric-field saturation |
| Mesh | Exact fixed topology at scale 0.68 with eight nominal channel intervals, 270 nodes |

Use `splgtcad.Nanosheet` or `torchtcad example splg-gaa` to construct this family. Renaming another deck or editing its metadata cannot put it into the training domain. Arbitrary materials, stacked sheets, other temperatures, p-channel, DG, Fermi statistics and different grids require a direct calculation or a separately developed operator.

### Model registry

| CLI closure | File | Operating domain | SHA-256 |
|---|---|---|---|
| current | gaa_dd.npz | DC, drain 0.70 V | f6a0b1173a688ac56d964cf10c2abefe027cae3f69a452e3faf6a474bd9c8edf |
| balanced | gaa_balanced.npz | DC, drain 0.70 V | 0b0da7fd92c0d17ad6ef92ca32cf445ddc5961cb3b4e6a17f595a87934a6ed37 |
| sweep | gaa_sweep.npz | DC, drain 0 to 0.70 V. Exploratory AC at 1 MHz | 6f2abdf251b9f0c69b2c16d63380e6d1ed6db5ba869ee4da5b51dd9e9745ec3d |

The first network has 20 hidden units. The other two have 24. Training uses 128 scrambled Sobol geometries and 32 separate validation geometries. Each geometry supplies seven reference gate voltages at a fixed drain setting from the 3,311-node numerical model. The sweep operator shares parameters across low and high drain voltages of 0.05 and 0.70 V. Training alternates discrete sensitivity computations with regularized, trust-region-weighted local response fits. Fitting has a finite iteration budget. The networks may reach that limit before optimizer convergence.

### Numerical evaluation

| Test | Reference | Mean absolute relative drain-current error | Relative gate-charge L2 error |
|---|---|---:|---:|
| Current operator, 64 unseen shapes × 29 gate points | 8,235 nodes | 0.436% | 3.10% |
| Same shapes and coarse grid without correction | 8,235 nodes | 2.546% | 4.32% |
| Balanced operator, new 32 shapes × 29 gate points | 8,235 nodes | 0.396% | 0.536% |
| Current operator on that same new split | 8,235 nodes | 0.438% | 3.115% |
| Sweep operator, new 16 shapes × 6 drain voltages × 15 gate points | 3,311 nodes | 0.502% | 0.707% |

At zero drain bias, a relative current error is undefined. The sweep metric uses the remaining 1,200 points. All 1,440 points enter gate charge and small-signal comparisons. At 1 MHz the relative L2 errors were 1.92% for Cgg, 2.06% for signed Cgd, 1.08% for gm and 0.446% for gds. The maximum relative current error at nonzero drain bias was 2.69%. Discrete interpolation tests do not establish accuracy at all points in the input interval.

Timing, control devices, held-out partitions, failed checks and hardware are described in the [benchmark guide](docs/REPRODUCE.md). Compare against an uncorrected grid at the same cost. Most of the speed benefit is from fewer mesh points. The learned correction reduces discretization bias. Reference grids themselves have numerical error. All training and evaluation data in this section come from the same classical model family. The public IHP measurements are a separate, planar calibration study.
