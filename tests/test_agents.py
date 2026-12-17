import asyncio
import json
import os
import sysconfig
from pathlib import Path

import numpy as np
import pytest
from splgtcad import Nanosheet, capabilities, citation, engine_version
from splgtcad.__main__ import main
from splgtcad.diagnostics import smoke
from torchtcad.results import verify


@pytest.mark.parametrize("closure", ["current", "balanced", "sweep"])
def test_frozen_operators_and_sign(closure):
    d = Nanosheet()
    r = d.coefficients(closure)
    limit = capabilities()["model_card"]["operators"][closure]
    assert len(r["log_coefficients"]) == 7
    assert r["weights_sha256"] == limit["weights_sha256"]
    res = smoke(d, closure=closure)
    assert res["ok"] and all(res["checks"].values())
    assert res["citation"]["engine"]["version"] == engine_version


def test_untrusted_inputs_are_rejected(capsys):
    for value in [float("nan"), None, True, "20", 21j, 18.0 + 1j]:
        with pytest.raises((TypeError, ValueError)):
            Nanosheet(length_nm=value)
    for u in [[], [True], [[0.0, 0.2]], [1.5], [float("inf")]]:
        with pytest.raises(ValueError):
            Nanosheet().solve(gate_V=u)
    assert main(["solve", "--parameters", "[]"]) == 1
    streams = capsys.readouterr()
    assert not streams.out and json.loads(streams.err)["ok"] is False


def test_public_solve_and_audit(tmp_path, capsys):
    folder = tmp_path / "run"
    assert (
        main(
            [
                "solve",
                "--closure",
                "sweep",
                "--gate",
                "0",
                ".35",
                ".7",
                "--predictor",
                "extrapolate",
                "--drain",
                ".35",
                "--ac",
                "-o",
                str(folder),
            ]
        )
        == 0
    )
    doc = json.loads(capsys.readouterr().out)
    assert doc["citation"] == citation() and doc["ok"] and len(doc["ac"]) == len(doc["points"]) == 3
    assert verify(folder)["status"] == "accepted"
    assert main(["solve", "--out", str(folder)]) == 1
    assert not json.loads(capsys.readouterr().err)["ok"]


@pytest.mark.cuda
def test_cuda_forward():
    device = Nanosheet()
    args = dict(closure="balanced", gate_V=[0.0, 0.3, 0.7])
    a = device.solve(backend="cpu", **args)
    b = device.solve(backend="cuda", **args)
    assert b.ok and a.ok
    np.testing.assert_allclose(a.current(), b.current(), rtol=1e-6, atol=1e-18)
    np.testing.assert_allclose(a.charge(), b.charge(), rtol=1e-6, atol=1e-24)


def test_mcp_real_subprocess():
    mcp = pytest.importorskip("mcp")

    async def run():
        cli = Path(sysconfig.get_path("scripts")) / (
            "splgtcad.exe" if os.name == "nt" else "splgtcad"
        )
        server = mcp.StdioServerParameters(
            command=str(cli), args=["mcp"], env={"NUMBA_NUM_THREADS": "2"}
        )
        async with mcp.stdio_client(server) as (reader, writer):
            async with mcp.ClientSession(reader, writer) as session:
                await session.initialize()
                names = {v.name for v in (await session.list_tools()).tools}
                assert names == {
                    "citation",
                    "capabilities",
                    "check",
                    "coefficients",
                    "solve_stack",
                    "stack_gradients",
                    "stack_inverse_design",
                    "solve_nanosheet",
                    "compare",
                    "gradients",
                    "inverse_design",
                }

                async def get(tool, **data):
                    out = await session.call_tool(tool, data)
                    return (
                        getattr(out, "structured_content", None)
                        or getattr(out, "structuredContent", None)
                        or json.loads(out.content[0].text)
                    )

                assert await get("citation") == citation()
                assert (await get("check"))["ok"]
                args = dict(gate_V=[0, 0.35, 0.7], drain_V=0.35, closure="sweep", ac_1MHz=True)
                result = await get("solve_nanosheet", **args)
                assert result["ok"] and len(result["points"]) == len(result["ac"]) == 3

    asyncio.run(run())
