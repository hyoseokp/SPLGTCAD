"""Three-sheet StackDG interface to the matching native TorchTCAD engine."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from torchtcad import GAA3D
from torchtcad.gaa3d import details
from torchtcad.gaa3d.device import CLOSURES, LEVELS
from torchtcad.gaa3d.operators import coefficients, validate_family

METHODS = ("learned", "direct", "guided", "ramp", "two-grid")


@dataclass(frozen=True)
class StackDG:
    """An isolated three-sheet nFET. Inputs use nm. All other physical values are frozen.

    Use torchtcad.GAA3D to model a conducting substrate, PTS and tunneling.
    Both checkpoints were fitted to simulations at Vd=0.05 V.
    """

    length_nm: float = 12.0
    width_nm: float = 15.0
    height_nm: float = 5.0

    def __post_init__(self):
        p = self.structure()
        validate_family(p)
        for key in asdict(self):
            object.__setattr__(self, key, getattr(p, key))

    def structure(self, grid="coarse"):
        return GAA3D(body="isolated", grid=grid, **asdict(self))

    def device(self, grid="coarse", *, gate_V=(0.0,), drain_V=0.70):
        """Get a regular serializable Device. Select the operator when solving."""
        return self.structure(grid).device(gate_V=gate_V, drain_V=drain_V)

    def coefficients(self, closure="stackdg-anchored"):
        return coefficients(self.structure(), closure)

    def gradients(self, gate_V=(0.0, 0.7), drain_V=0.70, *, closure="stackdg-anchored", **kwargs):
        """Differentiate the geometry-dependent corrected coarse-grid equations."""
        return self.structure().gradients(gate_V, drain_V, learned=True, closure=closure, **kwargs)

    def layer(self, **kwargs):
        """Return an optional PyTorch layer with FP64 geometry inputs."""
        from torchtcad.torch import GAA3DLayer

        return GAA3DLayer(self.structure(), learned=True, **kwargs)

    def field_layer(self, **kwargs):
        """Differentiable internal fields and terminal reactions for the isolated stack."""
        from torchtcad.torch import GAA3DFieldLayer

        return GAA3DFieldLayer(self.structure(), learned=True, **kwargs)

    def inverse_design(self, *, closure="stackdg-anchored", **kwargs):
        """Run constrained adjoint optimization under the frozen StackDG weights."""
        return self.structure().inverse_design(learned=True, closure=closure, **kwargs)

    def solve(
        self,
        gate_V=(0.0,),
        drain_V=0.70,
        *,
        backend="cpu",
        method="learned",
        closure="stackdg-anchored",
        grid="coarse",
        keep_fields=False,
        **options,
    ):
        """Return a native Result with per-sheet and four-terminal reactions.

        learned corrects the coarse grid. guided and ramp use the coarse
        grid as a predictor only. two-grid disables the learned weights.
        direct solves the unmodified DG equations on the selected grid.
        """
        from . import citation

        if method not in METHODS or closure not in CLOSURES:
            raise ValueError("Select a supported StackDG method and closure")
        if method == "learned" and grid != "coarse":
            raise ValueError("Select grid='coarse' for learned, or use guided with a finer grid")
        if method in ("guided", "ramp", "two-grid") and grid not in LEVELS[2:]:
            raise ValueError("Choose a finer grid for guided, ramp or two-grid")
        if set(options) & {"learned", "stack_guidance", "seed", "seed_point", "frequencies"}:
            raise ValueError("StackDG requires a DC sweep and an explicit method")
        learn = method in ("learned", "guided", "ramp")
        strategy = {"guided": "sweep", "ramp": "ramp", "two-grid": "sweep"}.get(method, "none")
        start = perf_counter()
        r = self.structure(grid).solve(
            gate_V,
            drain_V,
            backend=backend,
            keep_fields=keep_fields,
            closure=closure if learn else "current",
            learned=learn,
            stack_guidance=strategy,
            **options,
        )
        r.stats["device_s"] = perf_counter() - start
        r.stats["splgtcad"] = dict(method=method, citation=citation())
        return r

    def compare(
        self,
        gate_V=(0.0, 0.35, 0.7),
        drain_V=0.70,
        *,
        reference_grid="control",
        backend="cpu",
        closure="stackdg-anchored",
    ):
        """Pair direct coarse, corrected coarse and an independently solved finer mesh."""
        from . import citation

        if reference_grid not in LEVELS[2:]:
            raise ValueError("Select a reference grid finer than coarse")
        gates = list(gate_V)
        sets = {}
        for name, mode, grid in (
            ("direct", "direct", "coarse"),
            ("learned", "learned", "coarse"),
            ("reference", "direct", reference_grid),
        ):
            r = self.solve(gates, drain_V, grid=grid, method=mode, backend=backend, closure=closure)
            sets[name] = dict(
                I_A=r.current().tolist(),
                Qg_C=r.charge("gate").tolist(),
                seconds=r.stats["device_s"],
                nodes=r.mesh.n,
                max_kcl_A=max(q["kcl_A"] for q in r.points),
            )
        ref = sets["reference"]
        for mode in ("direct", "learned"):
            for key in ("I_A", "Qg_C"):
                y = np.array(ref[key])
                err = np.asarray(sets[mode][key]) - y
                sets[mode][key + "_relative_l2"] = (
                    float(np.linalg.norm(err) / np.linalg.norm(y)) if y.any() else None
                )
                if key == "I_A" and np.all(y):
                    sets[mode]["I_MARE"] = float(np.mean(abs(err / y)))
        return dict(
            ok=True,
            gate_V=gates,
            drain_V=drain_V,
            geometry=asdict(self),
            curves=sets,
            operator=self.coefficients(closure),
            citation=citation(),
        )


def stack_cli(argv):
    from torchtcad.device import dumpable

    from . import citation

    cli = argparse.ArgumentParser(prog="splgtcad stack", description=StackDG.__doc__)
    cli.add_argument("--method", choices=METHODS, default="learned")
    cli.add_argument("--grid", choices=LEVELS, default="coarse")
    cli.add_argument("--closure", choices=CLOSURES, default="stackdg-anchored")
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--length-nm", type=float, default=12.0)
    cli.add_argument("--width-nm", type=float, default=15.0)
    cli.add_argument("--height-nm", type=float, default=5.0)
    cli.add_argument("--drain", type=float, default=0.70)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--gate", type=float, nargs="+")
    group.add_argument("--steps", type=int, help="Evenly sample Vg from 0 to 1.5 V")
    cli.add_argument("--coefficients", action="store_true")
    cli.add_argument("--info", action="store_true")
    cli.add_argument("--fields", action="store_true")
    cli.add_argument("--out", "-o")
    args = cli.parse_args(argv)
    if args.steps is not None and not 1 <= args.steps <= 100000:
        raise ValueError("Use 1 to 100000 steps")
    if args.out and Path(args.out).exists():
        raise FileExistsError(args.out)
    obj = StackDG(args.length_nm, args.width_nm, args.height_nm)
    if args.info or args.coefficients:
        if args.out or args.fields or args.gate or args.steps:
            raise ValueError("Use --out and sweep controls only for a solve")
        doc = details() if args.info else obj.coefficients(args.closure)
    else:
        gate = np.linspace(0.0, 1.5, args.steps) if args.steps else args.gate or [0.0]
        r = obj.solve(
            gate,
            args.drain,
            backend=args.backend,
            grid=args.grid,
            method=args.method,
            closure=args.closure,
            keep_fields=args.fields,
        )
        if args.out:
            r.save(args.out)
        doc = dict(**r.summary(), path=args.out)
    doc["citation"] = citation()
    print(json.dumps(doc, default=dumpable, indent=2, allow_nan=False))
    return 0 if doc.get("ok", True) else 2
