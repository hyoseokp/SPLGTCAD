"""Operator, bias-window and conservation tests for the installed packages."""

import numpy as np
import pytest
from torchtcad import Simulation, example, simulate
from torchtcad.small_signal import admittance
from torchtcad.splg import MODELS

from splgtcad import Nanosheet


def test_positive_structure_and_learned_box():
    from torchtcad.solver import simulate
    from torchtcad.splg import LIMITS

    x = Nanosheet()
    r = x.solve(gate_V=[0, 0.2, 0.7])
    assert "closure" in r.stats and r.stats["closure"]["min_coupling"] > 0
    assert r.ok and r.current()[0] < r.current()[-1]
    assert np.all(np.abs(r.stats["closure"]["theta"]) <= LIMITS)
    with pytest.raises(ValueError):
        Nanosheet(length_nm=35.0)
    with pytest.raises(ValueError):
        x.solve(gate_V=[0.9])
    d = x.device()
    d.doping[0]["value_cm3"] *= 2.0
    with pytest.raises(ValueError):
        simulate(d, learned=True)
    with pytest.raises(ValueError):
        simulate(x.device(), learned=True, frequencies=[1000.0])


def test_adjoint_including_closure():
    x = Nanosheet()
    adj = x.gradients()
    h = 2e-5
    vals = [
        Nanosheet(workfunction_V=x.workfunction_V + s * h).solve(gate_V=[0.0, 0.7]).current()
        for s in (-1, 1)
    ]
    g = (vals[1] - vals[0]) / (2 * h)
    np.testing.assert_allclose(
        g,
        [adj["off_gradient"]["workfunction_V"], adj["on_gradient"]["workfunction_V"]],
        rtol=5.0e-5,
        atol=1.0e-18,
    )


def test_explicit_formula_operators():
    from torchtcad.splg import MODELS

    from splgtcad import Nanosheet

    a = Nanosheet().solve(gate_V=(0.0, 0.35, 0.7), closure="balanced")
    assert a.ok and a.stats["closure"]["weights_sha256"] == MODELS["balanced"][2]
    assert a.stats["closure"]["min_coupling"] > 0
    with pytest.raises(ValueError):
        simulate(example("gaa"), closure="balanced")
    with pytest.raises(ValueError):
        Nanosheet().solve(closure="unregistered")


def test_variable_drain_measured_observables():
    g = Nanosheet()
    r = g.solve(gate_V=[0.1, 0.35, 0.7], drain_V=0.35, frequencies=[1.0e6], closure="sweep")
    assert r.ok and len(r.ac) == 3
    assert r.stats["closure"]["model"] == MODELS["sweep"][0]
    for row in r.ac:
        i = row["terminals"].index("gate")
        assert row["C_F"][i][i] > 0 and row["accepted"]
    with pytest.raises(ValueError):
        g.solve(closure="balanced", drain_V=0.35)
    with pytest.raises(ValueError):
        g.solve(closure="sweep", drain_V=0.8)
    with pytest.raises(ValueError):
        g.solve(closure="sweep", frequencies=[2.0e6])
    with Simulation(g.device(), learned=True) as s:
        s.solve_bias({"gate": 0.3, "drain": 0.7})
        with pytest.raises(ValueError):
            admittance(s, [1.0e6])
    with pytest.raises(ValueError):
        m = g.device().mesh()
        m.doping[2] *= 1.3
        Simulation(g.device(), learned=True, mesh=m)
