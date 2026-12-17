"""Public StackDG interface and admission controls."""

import json

import numpy as np
import pytest
import torchtcad
from splgtcad import StackDG, capabilities, stack_card
from splgtcad.__main__ import main


def test_model_contract_and_cli(capsys):
    model = StackDG()
    info = stack_card()
    assert capabilities()["stackdg"] == info == torchtcad.capabilities()["gaa3d"]
    assert info["grid_nodes"]["coarse"] == 8759
    for name, spec in info["operators"].items():
        data = model.coefficients(name)
        assert data["weights_sha256"] == spec["weights_sha256"] and len(data["theta"]) == 7
    z = model.coefficients()
    assert z["weights_sha256"] == "9a0bea3a0649653811e81f5857287025ccc5310123a31febd1c0a4039e021569"
    assert z["theta"][0] == pytest.approx(-0.13893567241, rel=1.0e-8)
    assert StackDG(width_nm=15.5).coefficients()["theta"] != z["theta"]
    assert main(["stack", "--coefficients"]) == 0
    assert json.loads(capsys.readouterr().out)["theta"] == z["theta"]
    assert main(["stack", "--width-nm", "25"]) == 1
    assert not json.loads(capsys.readouterr().err)["ok"]


def test_stack_boundaries():
    for bad in [
        dict(length_nm=9.0),
        dict(width_nm=19.0),
        dict(height_nm=True),
        dict(width_nm=np.nan),
    ]:
        with pytest.raises(ValueError):
            StackDG(**bad)
    for bad in [
        dict(grid="full"),
        dict(method="unknown"),
        dict(gate_V=[-1]),
        dict(drain_V=0.4),
        dict(method="guided"),
        dict(frequencies=[1e6]),
        dict(closure="current"),
    ]:
        with pytest.raises(ValueError):
            StackDG().solve(**bad)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_coarse_current_and_native_archive(backend, tmp_path):
    obj = StackDG()
    r = obj.solve(gate_V=[0.0, 0.05], drain_V=0.05, backend=backend)
    assert r.ok and r.stats["weights_sha256"] == obj.coefficients()["weights_sha256"]
    np.testing.assert_allclose(r.current(), [1.47092642e-11, 5.60045355e-11], rtol=1e-7, atol=1e-21)
    assert r.mesh.n == 8759 and r.stats["gaa3d"]["degrees_of_freedom"] == 23606
    assert r.options.closure == "stackdg-anchored" and r.options.learned
    for rec in r.points:
        assert sum(rec["sheet_A"]) == pytest.approx(rec["I_A"]["drain"], rel=1e-7, abs=1.0e-23)
    root = r.save(tmp_path / "stack")
    assert (root / "paths.csv").exists()
    np.testing.assert_array_equal(torchtcad.load(root).current(), r.current())


@pytest.mark.cuda
def test_fine_residual_correction():
    obj = StackDG()
    controls = dict(gate_V=[0.0, 0.05], drain_V=0.05, backend="cuda", grid="intermediate")
    ref = obj.solve(method="direct", **controls)
    for method in ("guided", "ramp", "two-grid"):
        z = obj.solve(method=method, **controls)
        np.testing.assert_allclose(z.current(), ref.current(), rtol=1e-7, atol=1.0e-21)
        assert z.ok and z.stats["guidance"]["operator_active"] == (method != "two-grid")
        assert "stackdg" not in z.stats
