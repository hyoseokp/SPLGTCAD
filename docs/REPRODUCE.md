# Fitting and validation

Install the matching release of TorchTCAD and this checkout. Use a separate working directory for new experiments. The commands below run from the repository root. Numerical training uses a fine-grid reference and sensitivities on the coarse grid. No commercial executable or private data is required. Timing claims must state mesh size, bias count, hardware, compiler warm-up and output policy.

The matched low-level implementation and checksummed runtime weights live in [TorchTCAD](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/src/torchtcad/splg.py). This repository contains the independent input grids, response-based fitting, validation drivers and Nanosheet API. Keep all versions with your result. Direct and learned comparisons solve different discretizations.

~~~console
python -m pip install ".[test,benchmarks,cuda12]"
python -c "from pathlib import Path; Path('validation').mkdir(exist_ok=True)"
python benchmarks/adjoint.py cpu .68
python benchmarks/gaa_design.py validation/design cuda .68
~~~

## Learning and inverse design


```console
python benchmarks/gaa_corpus.py validation/gaa_corpus --backend cuda
python benchmarks/gaa_train.py validation verify
python benchmarks/gaa_train.py validation prepare --stage 0
python benchmarks/gaa_train.py validation train --stage 0
python benchmarks/gaa_train.py validation prepare --stage 1
python benchmarks/gaa_train.py validation train --stage 1
python benchmarks/gaa_train.py validation prepare --stage 2
python benchmarks/gaa_validate.py validation cuda
python benchmarks/gaa_dense.py validation/dense --backend cuda
python benchmarks/train_balanced.py validation
python benchmarks/validate_balanced.py validation/balanced --backend cuda
python benchmarks/sweep_corpus.py
python benchmarks/train_sweep.py validation
python benchmarks/validate_sweep.py
```

The training commands fit independent copies. The validation commands use the frozen models in the installed distribution and check their digests. Reproducing a fit does not replace those weights. A newly trained model needs its own registered digest, evaluation split and provenance. The precomputed sensitivity fit is limited to 800 L-BFGS-B steps per stage. The archive includes checkpoint and stage records. Slight arithmetic changes in the CPU, BLAS and compiler can change the final bits or fitted parameters.

The original 64-device split uses independent scrambled Sobol seeds 912651, 762365 and 121667 for training, selection and test. The finer evaluation uses 29 gate points, 26 of which are absent from the training grid. A new seed 410839 covers 32 devices for current and charge. The quadratic continuation test exposed a converged Newton update with insufficient current balance at a low current. That operating point was retained as a regression. The full 32-device test was rerun after the additional convergence check, with no case dropped.

The third fit uses the same 128 structures, each at two drain voltages, 0.05 and 0.70 V. The 16 new test structures use seed 262941 and drain values 0, 0.05, 0.20, 0.35, 0.50 and 0.70 V. The gate grid has 15 points. The warm paired time ratio for a DC and 1 MHz AC sweep was 7.47× against a direct 3,311-node reference. Accuracy is summarized in the [model card](../MODEL_CARD.md).

Warm paired times for the 64- and 32-device tests use the median of same-geometry fine/coarse ratios. Both campaigns compared 270 and 8,235 nodes on the RTX 3060. The original operator gave 35.94×. A second campaign on a more heavily loaded workstation gave 19.00× with the balanced operator and 26.20× with the same operator and extrapolation. These are end-to-end numerical sweeps before file writing. The plain coarse model can be faster while less accurate. No speedups from separate hardware or algorithm comparisons are multiplied.

```console
python benchmarks/compare_design.py dd cuda 2.25
python benchmarks/compare_design.py dd cuda 1.4
python benchmarks/compare_design.py dg cuda 1
python benchmarks/compare_design.py learned cuda .68
torchtcad inverse --learned --leakage-fraction .73 --verify-resolution 2.25 --backend cuda -o validation/learned_design
torchtcad inverse --learned --closure balanced --geometry-only --leakage-fraction .73 --verify-resolution 2.25 --backend cuda -o validation/dimensions
torchtcad inverse --learned --closure balanced --objective delay --leakage-fraction .73 --verify-resolution 2.25 --backend cuda -o validation/delay
python benchmarks/refine_designs.py
```

Each optimization starts at a 20 nm gate, 6 nm thickness, 15 nm width, zero underlap and −80 mV offset. Total extent, cross-sectional area and EOT stay fixed. The optimizer searches on a coarse mesh. The two endpoint sweeps are solved independently at 8,235 nodes. A separate endpoint study uses 23,751 and 44,625 nodes. The design objective involving ΔQg/Ion is a static indicator at fixed drain voltage. It does not include parasitic capacitances, a driving circuit or a transient. The geometry-only and delay studies illustrate different objectives and should not be ranked by drive current alone.


## Timing and accuracy

The [matched benchmark methodology](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/docs/BENCHMARKS.md) describes representative measurements obtained before the packages were split. The weights and numerical algorithms are retained. A benchmark is specific to its machine and problem.

~~~console
python benchmarks/paired_speed.py --out validation/paired_speed.json
~~~

The publication figure uses files from two different hosts. Run the second experiment on its own host with the output name paired_5880.json before running benchmarks/plot_paired.py.

![Paired timing study](images/TorchTCAD_Paired.png)

## Three-sheet DG

See [StackDG](STACKDG.md) for the geometry split, optional nominal calibration and fitted operator tests. The standalone driver is [train_stackdg.py](../benchmarks/train_stackdg.py).
