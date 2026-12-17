"""Reproduce the two GAA3D operators on a single CPU or CUDA device.

Training uses only low-drain simulated I and Q. The control design indices
are fixed before fitting. The full reference consumes substantial RAM.
Run python benchmarks/train_stackdg.py --help for alternatives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla
from scipy.optimize import least_squares
from torchtcad import GAA3D, Simulation
from torchtcad.device import dumpable
from torchtcad.gaa3d.operators import CENTER, LIMITS, SPAN, apply, device_features
from torchtcad.splg import N_COEFF

TRAIN = tuple(range(11))
TEST = (11, 12)
DESIGN = np.array(
    [
        [0.0, 0.0, 0.0],
        [-0.8, 0.0, 0.0],
        [0.8, 0.0, 0.0],
        [0.0, -0.8, 0.0],
        [0.0, 0.8, 0.0],
        [0.0, 0.0, -0.8],
        [0.0, 0.0, 0.8],
        [0.65, -0.75, 0.5],
        [-0.55, 0.6, -0.7],
        [-0.42, -0.7, -0.35],
        [0.32, 0.35, 0.75],
        [0.4, -0.4, -0.5],
        [-0.46, 0.56, 0.42],
    ]
)
IX = np.array([0, 3, 6, 8, 10, 11, 12, 14, 16, 19, 22, 26, 30])
GATE = 0.05 * IX


def specimen(k, grid="coarse"):
    length, w, h = CENTER + SPAN * DESIGN[k]
    return GAA3D(length_nm=length, width_nm=w, height_nm=h, body="isolated", grid=grid)


def sample(grid, index, backend, theta=None, gradient=False):
    device = specimen(index, grid)
    currents = []
    charges = []
    jacobian = []
    with Simulation(device.device(), backend=backend, strict=True, keep_fields=False) as sim:
        if theta is not None:
            basis = apply(sim, theta)
        for vg in GATE:
            sim.solve_bias(dict(drain=0.05, gate=vg))
            result = sim.record()
            if not result["accepted"] or result["I_A"]["drain"] <= 0.0:
                raise ArithmeticError("Control solve failed")
            currents.append(result["I_A"]["drain"])
            charges.append(result["Q_C"]["gate"])
            if gradient:
                j, q, _ = derivatives(sim, basis)
                jacobian.append([j, q])
    return dict(index=index, I=currents, Q=charges, theta=theta, deriv=jacobian)


def derivatives(sim, basis):
    """Multi-RHS implicit derivatives dlog(Id), dQg for all 7 operator controls."""
    t = sim.op
    s = sim.state
    h = sim.compact
    d = sim.additional
    phi, drift, axial, surface = basis
    i, j = t.ed.T
    n = t.m.n
    # Residual derivative in original ordering prior to elimination
    r = np.zeros((n, 3, N_COEFF))
    for k, F in enumerate((phi, drift, drift)):
        flux = t.F[:, k, None] * F
        np.add.at(r[:, k], i, flux)
        np.add.at(r[:, k], j, -flux)
    qg = t.pin[:, 0] == t.terminals.index("gate")
    drain = t.pin[:, 1] == t.terminals.index("drain")
    dId = (r[drain, 2] - r[drain, 1]).sum(axis=0)
    dQ = r[qg, 0].sum(axis=0)
    dg = np.zeros((2, d.size, N_COEFF))
    for ch, (i, j, w, lam) in enumerate(d.groups):
        ell = (1 - 2 * ch) * s.x[:, 0] + s.x[:, ch + 1] + t.P[:, ch + 2]
        ex = 0.5 * (ell[j] - ell[i])
        dg[ch, :, 5] = (
            -np.bincount(i, w * axial * np.expm1(ex), minlength=n)
            - np.bincount(j, w * axial * np.expm1(-ex), minlength=n)
        )[d.free]
        dg[ch, :, 6] = (surface * d.wall * lam)[d.free]
    rhs = np.zeros((h.n, N_COEFF))
    rhs[h.to_classic] = np.vstack((r.reshape(-1, N_COEFF)[t.free], dg.reshape(-1, N_COEFF)))
    # The isolated body sees no perturbed carrier injection.
    B = -h.scale[:, None] * rhs
    if sim.linear == "cudss":
        direct = sim._cuda.solvers["dd"]
        X = np.stack([direct.backsolve(b) for b in B.T], axis=1)
    else:
        # Try a frozen CPU factorization, with residual-based fallback.
        if sim.linear == "pardiso":
            X = sim._pardiso.solve(h.A, B)
        else:
            X = sla.splu(h.A.tocsc()).solve(B)
    err = float(abs(h.A @ X - B).max() / (np.max(abs(B)) + 1e-300))
    if err > 1.0e-6 or not np.isfinite(err):
        raise ArithmeticError(f"Derivative solve error {err}")
    sens = X[h.to_classic]
    dx = np.zeros((n * 3, N_COEFF))
    dx[t.free] = sens[: len(t.free)]
    dg = sens[len(t.free) :].reshape(2, d.size, N_COEFF)
    port = (t.matrix() @ dx).reshape(n, 3, -1)
    # For contact rows only, band shifts enter edge current as signed changes of u.
    for ch in range(2):
        port[drain, ch + 1] += (
            (1 - 2 * ch) * t.matrix()[3 * np.flatnonzero(drain) + ch + 1][:, 3 * d.free] @ dg[ch]
        )
    dId += (port[drain, 2] - port[drain, 1]).sum(0)
    dQ += port[qg, 0].sum(0)
    ID = t.terminal(s.x)[0][t.terminals.index("drain")]
    return dId * t.i0 / ID, dQ * t.q0, err


def evaluate(ref, pred):
    q = np.stack([v["Q"] for v in ref])
    dq = np.stack([v["Q"] for v in pred]) - q
    i = np.stack([v["I"] for v in ref])
    r = np.stack([v["I"] for v in pred]) / i
    return dict(
        mare_pct=float(np.mean(abs(r - 1)) * 100),
        l2_pct=float(np.linalg.norm((r - 1) * i) / np.linalg.norm(i) * 100),
        rms_log=float(np.sqrt(np.mean(np.log10(r) ** 2))),
        charge_pct=float(np.linalg.norm(dq) / np.linalg.norm(q) * 100),
        max_relative_pct=float(np.max(abs(r - 1)) * 100),
        count=int(i.size),
    )


def fit(ref, pred, W, step):
    idx = [r["index"] for r in ref]
    if idx != [r["index"] for r in pred] or tuple(idx) != TRAIN:
        raise ValueError("Invalid training split")
    X = np.stack([device_features(specimen(k)) for k in idx])
    yf = np.array([r["I"] for r in ref])
    qf = np.array([r["Q"] for r in ref])
    y = np.array([r["I"] for r in pred])
    q = np.array([r["Q"] for r in pred])
    j = np.array([r["deriv"] for r in pred])
    s = np.ptp(qf, axis=1)[:, None]
    yerr = np.log(y / yf)
    qerr = (q - qf) / s
    J = np.concatenate([j[:, :, 0], 1.5 * j[:, :, 1] / s[:, :, None]], axis=1)
    residual = np.column_stack([yerr, 1.5 * qerr])
    t0 = np.stack([r["theta"] for r in pred])
    lam = 0.015
    damp = 0.025 / (step + 1)

    def loss(raw):
        w = raw.reshape(W.shape)
        new = np.tanh(X @ w) * LIMITS
        diff = new - t0
        f = residual + np.einsum("nqo,no->nq", J, diff)
        return np.concatenate((f.ravel(), lam * raw, damp * (diff / LIMITS).ravel()))

    def jac(raw):
        w = raw.reshape(W.shape)
        grad = 1.0 - np.tanh(X @ w) ** 2
        a = np.einsum("nqo,no,ni->nqio", J, grad * LIMITS, X).reshape(-1, W.size)
        b = np.einsum("no,ni,ok->noik", grad, X, np.eye(len(LIMITS))).reshape(-1, W.size)
        return np.vstack([a, lam * np.eye(W.size), damp * b])

    v = least_squares(
        loss, W.ravel(), jac=jac, bounds=(-2.5, 2.5), ftol=1e-8, gtol=1.0e-7, max_nfev=100
    )
    shift = v.x.reshape(W.shape) - W
    return W + shift * min(1.0, 0.85 / max(abs(X @ shift).max(), 1e-10))


def generate(backend):
    controls = [sample("control", i, backend) for i in TRAIN]
    # Match the accepted 31-point continuation before selecting 13 anchor rows.
    full = specimen(0, "full").solve(0.05 * np.arange(31), drain_V=0.05, backend=backend)
    ref = np.column_stack((full.current(), full.charge("gate")))[IX]
    return dict(
        train=controls,
        anchor=ref,
        test=[sample("control", i, backend) for i in TEST],
        drain_V=0.05,
        gates=GATE,
    )


def predict(W, i):
    return LIMITS * np.tanh(device_features(specimen(i)) @ W)


def anchor(W, ref, backend):
    sigma = np.sqrt(np.mean(ref**2, axis=0))
    w0 = W[0].copy()
    history = []
    best = np.inf
    for n in range(5):
        theta = predict(W, 0)
        y = sample("coarse", 0, backend, theta, n < 4)
        values = np.column_stack([y["I"], y["Q"]])
        ilog = np.log(values[:, 0] / ref[:, 0])
        x = (values - ref) / sigma
        w = W[0].copy()
        ridge = 0.025
        loss = np.r_[ilog, x[:, 0], x[:, 1], ridge * (w - w0)]
        norm = float(np.linalg.norm(loss))

        history.append(float(norm))
        if norm < best:
            best = norm
            best_W = W.copy()
        if n == 4:
            break
        J = np.array(y["deriv"])
        H = np.vstack([J[:, 0], J[:, 0] * values[:, 0, None] / sigma[0], J[:, 1] / sigma[1]])

        def local(w1):
            raw = LIMITS * np.tanh(w1) - theta
            return np.r_[loss[:-7] + H @ raw, ridge * (w1 - w0), 0.01 * (w1 - w)]

        wnew = least_squares(local, w, bounds=(-2.5, 2.5), ftol=1e-10).x
        wt = W.copy()
        wt[0] += (wnew - w) * min(1.0, 0.6 / max(1e-9, abs(wnew - w).max()))

        W = wt
    return best_W, history


def fit_models(data, backend):
    train, validation = data["train"], data["test"]
    if (
        [v["index"] for v in validation] != list(TEST)
        or data["drain_V"] != 0.05
        or not np.allclose(data["gates"], GATE)
    ):
        raise ValueError("Wrong reference sweep or validation split")
    W = np.zeros((6, 7))
    best = np.inf
    history = []
    for epoch in range(4):
        pred = [sample("coarse", k, backend, predict(W, k), gradient=epoch < 3) for k in TRAIN]
        e = evaluate(train, pred)
        print("epoch", epoch, e, flush=True)
        score = e["mare_pct"] + 1.5 * e["charge_pct"]
        history.append(e)
        if score < best:
            best = score
            best_W = W.copy()
        if epoch < 3:
            W = fit(train, pred, W, epoch)
    ref = np.asarray(data["anchor"])
    tuned, loss = anchor(best_W.copy(), ref, backend)
    # The held-out shapes do not affect the selected weights.
    tests = {}
    for name, net in [
        ("plain", np.zeros_like(W)),
        ("stackdg", best_W),
        ("stackdg-anchored", tuned),
    ]:
        obs = [sample("coarse", k, backend, predict(net, k)) for k in TEST]
        tests[name] = evaluate(validation, obs)
        print(name, tests[name], flush=True)
    return dict(
        stackdg=best_W,
        anchored=tuned,
        training=history,
        intercept_loss=loss,
        validation=tests,
        train_indices=TRAIN,
        held_out_indices=TEST,
    )


def check_gradients(backend):
    direction = LIMITS * np.random.default_rng(23631234).normal(size=7)
    theta = LIMITS * np.array([0.2, -0.3, 0.4, 0.1, -0.1, 0.25, 0.22])
    basis = sample("coarse", 0, backend, theta, True)
    h = 1e-3
    a = sample("coarse", 0, backend, theta + h * direction)
    b = sample("coarse", 0, backend, theta - h * direction)
    jac = np.array(basis["deriv"])
    for j, k in enumerate(["I", "Q"]):

        def val(x):
            return np.log(x[k]) if j == 0 else np.array(x[k])

        fd = (val(a) - val(b)) / (2 * h)
        err = float(np.linalg.norm(jac[:, j] @ direction - fd) / np.linalg.norm(fd))
        print(k, "relative derivative error", err, flush=True)
        if not err < 5.0e-5:
            raise ArithmeticError("Sensitivity mismatch")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--check-gradients", action="store_true")
    ap.add_argument(
        "--regenerate",
        action="store_true",
        help="Recompute all numerical training and validation targets including one full 3D sweep",
    )
    ap.add_argument("--out", type=Path, default=Path("stackdg-fit"))
    args = ap.parse_args()
    if args.check_gradients:
        return check_gradients(args.backend)
    args.out.mkdir(parents=True, exist_ok=False)
    raw = Path(__file__).with_name("stackdg_controls.json")
    if args.regenerate:
        data = generate(args.backend)
        raw = args.out / "controls.json"
        raw.write_text(json.dumps(data, default=dumpable, allow_nan=False))
    data = json.loads(raw.read_bytes())
    result = fit_models(data, args.backend)
    result["reference_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    (args.out / "fit.json").write_text(
        json.dumps(result, indent=2, default=dumpable, allow_nan=False)
    )
    print("Saved fitted matrices and validation to", args.out, flush=True)


if __name__ == "__main__":
    main()
