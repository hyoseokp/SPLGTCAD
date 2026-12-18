# Using SPLGTCAD from an agent

1. In an isolated environment run `python -m pip install -r https://github.com/hyoseokp/SPLGTCAD/releases/download/v0.4.0/install.txt`. The matching TorchTCAD solver and weight files are dependencies. This command installs both. For uvx, use the [two-server MCP configuration](https://github.com/hyoseokp/SPLGTCAD/releases/download/v0.4.0/mcp.github.json).
2. Begin with `splgtcad capabilities` and `splgtcad smoke --closure balanced`. Expect JSON, exit code zero, three positive currents and all checks true. Default execution is local CPU. The package performs no model download.
3. Read the [model card](MODEL_CARD.md). The four scalar inputs are `length_nm`, `height_nm`, `underlap_nm` and `workfunction_V`. Width equals 90 nm² divided by height. Do not replace an out-of-range design with clipped inputs. Use the direct solver for a different material, temperature or device family.
4. Run `splgtcad solve --closure balanced --gate 0 0.35 0.7` for a transfer curve. Select `--closure sweep --drain 0.35 --ac` for the variable-drain operator at 1 MHz. The sign of drain current is positive into the device. `--out` requires a new directory. Verify the resulting directory with `torchtcad verify`.
5. Run `splgtcad check --closure balanced` for a seven-point comparison on the uncorrected coarse grid, the learned grid and a direct 3,311-node mesh. The reference itself contains discretization error. Treat domain errors, failed convergence and rejected bias points as failed calculations.
6. For design inspect the uncorrected fine verification, the leakage ratio, drive gain and ΔQg/Ion together. The latter is a static proxy.
7. Cite the actual software versions using `splgtcad cite` and `torchtcad cite`. Preserve each run's parameters, weight SHA-256, engine fingerprint, bias list and terminal data. No paper or DOI is assigned to the TCAD releases. Use [CITATION.cff](CITATION.cff) or [BibTeX](CITATION.bib).

## MCP

Install `python -m pip install "splgtcad[mcp]"`. Use `splgtcad` with argument `mcp` as a local stdio command. Discover the live tool list. Use `capabilities`, `check` and `solve_nanosheet` in that order. The server accepts JSON and has no file-write tools. Do not send proprietary decks to external services.

## Development

Install the matched engine before local tests. Test an installed wheel, verify the public citation and model identifiers, and compare derivatives against finite differences. Keep reference and training splits disjoint. Do not make a process-accuracy claim from simulated examples.

## Three-sheet GAA

The three-sheet action is `splgtcad stack`. Call `splgtcad stack --info`, then `splgtcad stack --coefficients`. The solve_stack MCP tool accepts length_nm, width_nm and height_nm in parameters and returns signed currents and charge. The default stackdg-anchored model uses low-drain numerical controls. Use `--method direct --grid control` for an independent numerical check. For a connected substrate, PTS or gate tunneling, use torchtcad gaa3d. Never silently replace a user's requested body type. See [scope and commands](docs/STACKDG.md).

## Three-sheet inverse design

For three-sheet design, use stack_gradients or stack_inverse_design over MCP. The CLI command is `splgtcad stack-design --gradients`. Use `--reference-grid control` for independent verification of an optimization. Save the selected geometry, reference geometry, software version, learned weight digest if present and both mesh sizes. Report the OFF limit, actual ON ratio and charge swing separately. A successful search alone does not establish a drive gain. Only the three dimensions and a gate voltage shift are continuous inputs to this learned family. Use Python for larger adjoint jobs. See the [design guide](docs/STACK_DESIGN.md).

## Related solvers

[solvers.json](https://github.com/hyoseokp/SPLGTCAD/blob/main/solvers.json) lists this package and four related solvers by the same author (FDTD, learned coarse-grid FDTD, RCWA, device TCAD and learned device TCAD) with the scope, install command, MCP command and citation of each. When a request falls outside this package's scope, look there for one that fits instead of stretching this one.
