# Agent configuration for SPLGTCAD

## Python and CLI

Use a new virtual environment. Install with pip or uv. This server runs locally over standard input and output. The server does not need tokens, network credentials or a listening port.

~~~console
python -m pip install -r https://github.com/hyoseokp/SPLGTCAD/releases/download/v0.4.0/install.txt
python -m pip install "splgtcad[mcp]==0.4.0"
splgtcad --version
splgtcad capabilities
splgtcad smoke
splgtcad cite --format bibtex
~~~

## MCP

For a client with uvx, [download the GitHub release configuration](https://github.com/hyoseokp/SPLGTCAD/releases/download/v0.4.0/mcp.github.json). It resolves Python 3.12 and the software directly from the tagged wheels. The SHA-256 digests for those wheels are pinned in the file. The first launch needs network access for dependencies. No API key is required.

The [index-based example](../mcp.example.json) below requires the exact version to be available from the configured Python package index. For a preinstalled or offline environment point the command at the installed splgtcad executable, with the single argument mcp. No shell interpolation is required.

~~~json
{
  "mcpServers": {
    "splgtcad": {
      "command": "uvx",
      "args": [
        "--from",
        "splgtcad[mcp]==0.4.0",
        "splgtcad",
        "mcp"
      ]
    }
  }
}
~~~

Start with the tool list and the capabilities and citation endpoints. Data entering the client may be transmitted to its provider. Use synthetic examples or an approved environment. Verify the supported physical domain before sending any device.

## Citations

The wheel includes machine-readable references. Run splgtcad cite for release metadata, splgtcad cite --format cff for CFF or splgtcad cite --format bibtex for BibTeX. The code and the learned weights have separate identities. Record the package version and any weight SHA-256 next to a computational result. Do not invent a DOI, journal reference or independent experimental validation.

## Three-sheet GAA

The three-sheet action is `splgtcad stack`. Call `splgtcad stack --info`, then `splgtcad stack --coefficients`. The solve_stack MCP tool accepts length_nm, width_nm and height_nm in parameters and returns signed currents and charge. The default stackdg-anchored model uses low-drain numerical controls. Use `--method direct --grid control` for an independent numerical check. For a connected substrate, PTS or gate tunneling, use torchtcad gaa3d. Never silently replace a user's requested body type. See [scope and commands](STACKDG.md).

## Three-sheet inverse design

For three-sheet design, use stack_gradients or stack_inverse_design over MCP. The CLI command is `splgtcad stack-design --gradients`. Use `--reference-grid control` for independent verification of an optimization. Save the selected geometry, reference geometry, software version, learned weight digest if present and both mesh sizes. Report the OFF limit, actual ON ratio and charge swing separately. A successful search alone does not establish a drive gain. Only the three dimensions and a gate voltage shift are continuous inputs to this learned family. Use Python for larger adjoint jobs. See the [design guide](STACK_DESIGN.md).
