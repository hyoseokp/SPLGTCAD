"""Small, offline acceptance checks for the installed model and solver."""

from __future__ import annotations

import numpy as np

from . import Nanosheet, citation


def smoke(sheet=None, *, backend="cpu", closure="balanced"):
    """Run a three-bias device check including positivity and charge/current balance."""
    sheet = sheet or Nanosheet()
    descriptor = sheet.coefficients(closure)
    ac = [1.0e6] if closure == "sweep" else None
    r = sheet.solve(
        gate_V=[0.0, 0.35, 0.7], backend=backend, closure=closure, frequencies=ac, fields=False
    )
    i = r.current()
    active = r.stats["closure"]
    tests = dict(
        sweep_complete=len(i) == 3 and (len(r.ac) == 3 if ac else not r.ac),
        all_points_accepted=bool(r.ok),
        finite_charge=bool(np.isfinite(r.charge()).all()),
        positive_rising_current=bool(
            np.isfinite(i).all() and np.min(i) > 0.0 and np.min(np.diff(i)) > 0.0
        ),
        positive_couplings=bool(active["min_coupling"] > 0.0),
        matching_weights=active["weights_sha256"] == descriptor["weights_sha256"],
        matching_coefficients=bool(
            np.allclose(descriptor["log_coefficients"], active["theta"], rtol=1.0e-12, atol=1.0e-14)
        ),
    )
    return dict(
        schema="splgtcad.smoke/1",
        ok=all(tests.values()),
        checks=tests,
        backend=backend,
        model=descriptor["model"],
        nodes=r.mesh.n,
        points=len(i),
        weights_sha256=descriptor["weights_sha256"],
        gate_V=r.voltage().tolist(),
        Id_A=i.tolist(),
        Qg_C=r.charge().tolist(),
        max_kcl_A=max(row["kcl_A"] for row in r.points),
        max_gauss_C=max(row["gauss_C"] for row in r.points),
        citation=citation(),
        scope="Numerical installation check. Use the refined comparison to estimate mesh error.",
    )
