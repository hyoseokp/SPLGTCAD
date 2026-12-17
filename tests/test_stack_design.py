"""Sensitivity regression against independently solved perturbations."""

import json

import numpy as np
import pytest
from splgtcad import StackDG
from splgtcad.__main__ import main


def test_stack_design_limits(capsys):
    p = StackDG()
    with pytest.raises(ValueError, match="only"):
        p.gradients(variables=["workfunction_V"])
    with pytest.raises(ValueError, match="voltage"):
        p.gradients(variables=["drain_shift_V"])
    with pytest.raises(ValueError, match="positive"):
        p.inverse_design(maxiter=0)
    assert main(["stack-design", "--height-nm", "6.2"]) == 1
    assert not json.loads(capsys.readouterr().err)["ok"]


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_stackdg_adjoint_against_direct_perturbations(backend):
    # Re-solving at +/- 2 pm for L and W, +/- 0.5 pm for H, at Vd=0.7 V.
    p = StackDG()
    r = p.gradients([0.0], backend=backend)
    assert r["stats"]["weights_sha256"] == p.coefficients()["weights_sha256"]
    assert r["stats"]["adjoint_solves"] == 1
    vals = r["points"][0]["sensitivities"]
    np.testing.assert_allclose(
        list(vals[0]["gradient"].values()),
        [-3.63442310e-11, 6.52927359e-12, 5.32881932e-11],
        rtol=4e-6,
    )
    np.testing.assert_allclose(
        list(vals[1]["gradient"].values()),
        [-2.96324874e-20, -1.49709850e-18, -7.03821415e-19],
        rtol=4e-6,
    )
    assert max(v["adjoint_residual"] for v in vals) < 1e-7


@pytest.mark.cuda
def test_stack_design_cli(tmp_path, capsys):
    path = tmp_path / "design.json"
    assert main(["stack-design", "--backend", "cuda", "--out", str(path)]) == 0
    r = json.loads(path.read_text(encoding="utf8"))
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] and r["feasible"] and r["success"]
    assert r["closure"] == "stackdg-anchored"
    final = r["history"][r["selected"]]
    assert final["area_nm2"] == pytest.approx(219.0)
    assert final["off_A"] <= r["off_limit_A"] * (1 + 1e-7)
    assert final["geometry_nm"]["height_nm"] == pytest.approx(4.5)
    assert final["intervals"]["height_nm"][0] == 4.5
    assert final["on_A"] > r["history"][0]["on_A"]


@pytest.mark.cuda
def test_stack_torch_adjoint():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA build required")
    layer = StackDG().layer(gate_V=(0.0,), backend="cuda")
    x = torch.tensor([12.0, 15.0, 5.0], dtype=torch.float64, device="cuda", requires_grad=True)
    out = layer(x)
    torch.log(out[0, 0]).backward()
    np.testing.assert_allclose(
        x.grad.cpu().numpy() * out[0, 0].item(),
        [-3.63442310e-11, 6.52927359e-12, 5.32881932e-11],
        rtol=4e-6,
    )
