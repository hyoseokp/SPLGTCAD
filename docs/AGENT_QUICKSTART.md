# Agent configuration for SPLGTCAD

## Python and CLI

Use a new virtual environment. Install with pip or uv. This server runs locally over standard input and output. The server does not need tokens, network credentials or a listening port.

~~~console
python -m pip install "splgtcad[mcp]==0.2.0"
splgtcad --version
splgtcad capabilities
splgtcad smoke
splgtcad cite --format bibtex
~~~

## MCP

For an MCP client that accepts an mcpServers dictionary, copy the [example](../mcp.example.json) into the client's supported configuration. With uvx available the example resolves the exact published package on first run. For a preinstalled or offline environment point the command at the installed splgtcad executable, with the single argument mcp. No shell interpolation is required.

~~~json
{
  "mcpServers": {
    "splgtcad": {
      "command": "uvx",
      "args": [
        "--from",
        "splgtcad[mcp]==0.2.0",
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
