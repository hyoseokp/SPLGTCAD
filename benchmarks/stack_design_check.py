"""Cold nonlinear checks of the first derivatives of the StackDG operator."""

import argparse
import json
from dataclasses import replace

import numpy as np
from splgtcad import StackDG, __version__


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument(
        "--closure", choices=("stackdg", "stackdg-anchored"), default="stackdg-anchored"
    )
    args = ap.parse_args()
    device = StackDG()
    opts = dict(backend=args.backend, closure=args.closure)
    steps = {"length_nm": 0.002, "width_nm": 0.002, "height_nm": 0.0005}
    gates = [0.0, 0.7]
    r = device.gradients(gates, **opts)
    assert all(row["accepted"] for row in r["points"])
    primary = r["stats"]["weights_sha256"]
    report = []
    for key, h in steps.items():
        values = []
        for sign in [-1.0, 1.0]:
            v = replace(device, **{key: getattr(device, key) + sign * h})
            result = v.solve(gates, **opts)
            if not result.ok or len(result.points) != len(gates):
                raise ArithmeticError("Unaccepted DC solution")
            assert result.stats["weights_sha256"] == primary
            values.append(np.stack((result.current(), result.charge("gate")), axis=1))
        fd = (values[1] - values[0]) / (2 * h)
        adj = np.array([[v["gradient"][key] for v in pt["sensitivities"]] for pt in r["points"]])
        ratio = abs(adj - fd) / np.maximum(np.maximum(abs(adj), abs(fd)), 1.0e-50)
        report.append(
            dict(
                parameter=key,
                half_step_nm=h,
                central=fd.tolist(),
                adjoint=adj.tolist(),
                relative=ratio.tolist(),
            )
        )
    maximum = max(np.max(row["relative"]) for row in report)
    print(
        json.dumps(
            dict(
                version=__version__,
                weights=primary,
                backend=args.backend,
                gate_V=gates,
                drain_V=0.7,
                columns=["Id_A", "Qg_C"],
                rows=report,
                max_relative=float(maximum),
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if maximum < 1.0e-4 else 2


if __name__ == "__main__":
    raise SystemExit(main())
