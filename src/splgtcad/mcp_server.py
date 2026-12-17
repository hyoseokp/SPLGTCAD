"""Read-only stdio server for the released nanosheet family."""

from __future__ import annotations

from typing import Literal

from . import Nanosheet, capabilities, citation
from .diagnostics import smoke

Operator = Literal["current", "balanced", "sweep"]
Backend = Literal["cpu", "cuda"]


def check(backend: Backend = "cpu", closure: Operator = "balanced") -> dict:
    """Check the installed learned operator against the actual runtime coefficients and KCL."""
    return smoke(backend=backend, closure=closure)


def coefficients(parameters: dict | None = None, closure: Operator = "balanced") -> dict:
    """Inspect the seven geometry-dependent coefficients, bounds and checkpoint SHA-256."""
    return Nanosheet(**(parameters or {})).coefficients(closure)


def solve_nanosheet(
    parameters: dict | None = None,
    gate_V: list[float] | None = None,
    drain_V: float = 0.7,
    closure: Operator = "balanced",
    backend: Backend = "cpu",
    ac_1MHz: bool = False,
    predictor: Literal["tangent", "extrapolate"] = "tangent",
) -> dict:
    """Return a DC curve in A and C. Use sweep for variable drain or 1 MHz AC. Inputs use nm and V."""
    if gate_V is not None and not 1 <= len(gate_V) <= 101:
        raise ValueError("Use 1 to 101 gate samples")
    r = Nanosheet(**(parameters or {})).solve(
        gate_V=gate_V,
        drain_V=drain_V,
        closure=closure,
        backend=backend,
        frequencies=[1.0e6] if ac_1MHz else None,
        fields=False,
        predictor=predictor,
    )
    return dict(**r.summary(), citation=citation())


def compare(
    parameters: dict | None = None, closure: Operator = "balanced", backend: Backend = "cpu"
) -> dict:
    """Compare seven gate voltages against a direct 3,311-node solution on a matched geometry."""
    return Nanosheet(**(parameters or {})).compare(closure=closure, backend=backend)


def gradients(
    parameters: dict | None = None, closure: Operator = "balanced", backend: Backend = "cpu"
) -> dict:
    """Compute first-order derivatives of drain currents at gate endpoints, with units A/nm or A/V."""
    return dict(
        **Nanosheet(**(parameters or {})).gradients(closure=closure, backend=backend),
        citation=citation(),
    )


def inverse_design(
    leakage_fraction: float = 0.73,
    geometry_only: bool = True,
    max_iterations: int = 12,
    closure: Operator = "balanced",
    backend: Backend = "cpu",
) -> dict:
    """Search for drive gain under a leakage budget. Recompute endpoints on a denser uncorrected grid."""
    from torchtcad.mcp_server import gaa_design

    result = gaa_design(
        leakage_fraction=leakage_fraction,
        geometry_only=geometry_only,
        max_iterations=max_iterations,
        backend=backend,
        closure=closure,
        learned=True,
    )
    result["citation"] = citation()
    return result


def solve_stack(
    parameters: dict | None = None,
    gate_V: list[float] | None = None,
    drain_V: float = 0.70,
    closure: Literal["stackdg", "stackdg-anchored"] = "stackdg-anchored",
    backend: Backend = "cpu",
) -> dict:
    """Solve isolated 3-sheet Si on the corrected coarse grid. Length, width and height in nm."""
    import json

    from torchtcad.device import canonical

    from . import StackDG

    if gate_V is not None and not 1 <= len(gate_V) <= 101:
        raise ValueError("Use 1 to 101 gate samples")
    obj = StackDG(**(parameters or {}))
    r = obj.solve(gate_V or [0.0], drain_V, closure=closure, backend=backend)
    return json.loads(canonical(dict(**r.summary(), citation=citation())))


def stack_gradients(
    parameters: dict | None = None,
    variables: list[str] | None = None,
    gate_V: list[float] | None = None,
    drain_V: float = 0.70,
    closure: Literal["stackdg", "stackdg-anchored"] = "stackdg-anchored",
    backend: Backend = "cpu",
) -> dict:
    """Differentiate StackDG DC currents and gate charge. Use shape variables or gate_shift_V."""
    from torchtcad.gaa3d.agent import slopes

    from . import StackDG

    return slopes(
        StackDG(**(parameters or {})).structure(),
        variables,
        gate_V,
        drain_V,
        backend,
        citation(),
        closure,
    )


def stack_inverse_design(
    parameters: dict | None = None,
    off_fraction: float = 0.70,
    max_iterations: int = 20,
    closure: Literal["stackdg", "stackdg-anchored"] = "stackdg-anchored",
    backend: Backend = "cpu",
) -> dict:
    """Search the isolated StackDG family with a fixed silicon area budget at Vd=0.7 V."""
    from torchtcad.gaa3d.agent import search

    from . import StackDG

    return search(
        StackDG(**(parameters or {})).structure(),
        off_fraction,
        max_iterations,
        backend,
        citation(),
        closure,
    )


def build():
    try:
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server
        except ImportError as exc:
            raise ImportError("Install splgtcad[mcp] to use the stdio server.") from exc
    server = Server(
        "splgtcad",
        instructions="Read capabilities before solving. For solve_stack use length_nm, width_nm, height_nm. For solve_nanosheet use length_nm, height_nm, underlap_nm and workfunction_V. Return the software citation and model digest alongside results. Use a direct TorchTCAD solve outside the admitted family.",
    )
    for f in (
        capabilities,
        citation,
        check,
        coefficients,
        solve_nanosheet,
        solve_stack,
        stack_gradients,
        stack_inverse_design,
        compare,
        gradients,
        inverse_design,
    ):
        server.tool()(f)
    return server
