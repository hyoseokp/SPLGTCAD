"""SPLG-TCAD. Positive learned operators on the TorchTCAD device solver."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version

import numpy as np

try:
    __version__ = version("splgtcad")
except PackageNotFoundError:
    __version__ = "0+source"

from torchtcad import __version__ as engine_version
from torchtcad import citation as engine_citation
from torchtcad import simulate
from torchtcad.inverse import NAMES, evaluate, structure
from torchtcad.splg import COARSE, MODEL_NAME, MODELS, RANGES, SHA256, normalized

from .references import links, reference_text
from .stack import StackDG
from torchtcad.gaa3d import details as stack_card


def citation() -> dict:
    """Return SPLGTCAD software citation and the matching solver reference."""
    return dict(
        title="SPLGTCAD",
        author="Hyoseok Park",
        type="software",
        version=__version__,
        license="MIT",
        doi=None,
        engine=engine_citation(),
        **links(),
        note="Report both releases and the operator hash. No DOI is assigned.",
    )


def capabilities() -> dict:
    """Describe the numerical domain, checked weights and effective package versions."""
    return dict(
        schema="splgtcad.capabilities/1",
        version=__version__,
        engine=engine_version,
        backends=["cpu", "cuda"],
        units={"length": "nm", "voltage": "V", "current": "A", "charge": "C", "frequency": "Hz"},
        agent_guide=links()["repository"] + "/blob/main/AGENTS.md",
        features=[
            "DC",
            "small-signal AC at 1 MHz with sweep",
            "terminal gradients",
            "inverse design",
            "refined numerical comparison",
        ],
        model_card=model_card(),
        stackdg=stack_card(),
        citation=citation(),
    )


@dataclass(frozen=True)
class Nanosheet:
    """One n-channel silicon GAA sheet at constant Si area and total length."""

    length_nm: float = 20.0
    height_nm: float = 6.0
    underlap_nm: float = 0.0
    workfunction_V: float = -0.08

    def __post_init__(self):
        for key, v in asdict(self).items():
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{key} must be a real number")
            object.__setattr__(self, key, float(v))
        x = np.asarray(list(asdict(self).values()), float)
        if not np.isfinite(x).all() or np.max(abs(normalized(x))) > 1.0000001:
            raise ValueError("Outside the trained GAA input box. Use torchtcad without the correction.")

    @property
    def width_nm(self):
        return 90.0 / self.height_nm

    def device(self, scale=COARSE):
        return structure(scale, **asdict(self))

    def coefficients(self, closure="current"):
        """Evaluate the geometry network and return traceable, bounded log coefficients."""
        import hashlib
        from importlib.resources import files
        from io import BytesIO

        from torchtcad.splg import LIMITS, predict

        if closure not in MODELS:
            raise ValueError("Unknown operator")
        name, filename, expected = MODELS[closure]
        payload = files("torchtcad").joinpath("weights").joinpath(filename).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Unexpected checkpoint digest")
        with np.load(BytesIO(payload), allow_pickle=False) as net:
            if str(net["model"]) != name:
                raise ValueError("Invalid operator revision")
            theta = predict(net, np.array(list(asdict(self).values())))
        return dict(
            model=name,
            weights_sha256=expected,
            parameters=asdict(self),
            log_coefficients=theta.tolist(),
            absolute_limits=LIMITS.tolist(),
        )

    def solve(
        self,
        *,
        gate_V=None,
        backend="cpu",
        fields=True,
        closure="current",
        drain_V=0.7,
        frequencies=None,
        predictor="tangent",
    ):
        """Use the sweep operator for variable drain voltages or 1 MHz small signal."""
        gate = np.linspace(0, 0.7, 15) if gate_V is None else np.atleast_1d(gate_V)
        if (
            gate.ndim != 1
            or not len(gate)
            or gate.dtype.kind not in "iuf"
            or not np.isfinite(gate).all()
        ):
            raise ValueError("Provide a finite 1D vector of gate biases")
        if closure not in MODELS:
            raise ValueError("Unknown operator")
        path = [dict(gate=float(vg), drain=float(drain_V)) for vg in gate]
        result = simulate(
            self.device(),
            spec=path,
            learned=True,
            closure=closure,
            frequencies=frequencies,
            backend=backend,
            strict=True,
            keep_fields=fields,
            predictor=predictor,
        )
        result.stats["splgtcad"] = citation()
        return result

    def gradients(self, backend="cpu", closure="current"):
        """Return total discrete derivatives of I_on and I_off including the learned weights."""
        return evaluate(
            list(asdict(self).values()), COARSE, backend, gradient=True, learned=True, closure=closure
        )

    def compare(
        self,
        backend="cpu",
        scale=1.55,
        gate_V=(0.0, 0.14, 0.28, 0.35, 0.42, 0.56, 0.7),
        closure="current",
    ):
        """Separate error estimates for current and gate charge. No speed assertion."""
        if not np.isfinite(scale) or not COARSE < scale <= 4.0:
            raise ValueError("The reference mesh must be finer than the learned mesh")
        gate_V = np.atleast_1d(np.asarray(gate_V, float)).tolist()
        path = [dict(gate=float(v), drain=0.7) for v in gate_V]
        a = self.solve(gate_V=gate_V, backend=backend, fields=False, closure=closure)
        b = simulate(self.device(), path, backend=backend, keep_fields=False, strict=True)
        ref = simulate(self.device(scale), path, backend=backend, keep_fields=False, strict=True)

        def info(r):
            if not r.ok or not ref.ok or np.any(ref.current() <= 0):
                raise ArithmeticError("Invalid comparison")
            e = np.abs(r.current() / ref.current() - 1.0)
            return dict(
                mean_abs_relative_I=float(e.mean()),
                max_relative_I=float(e.max()),
                charge_rel_L2=float(
                    np.linalg.norm(r.charge() - ref.charge()) / np.linalg.norm(ref.charge())
                ),
                current_A=r.current().tolist(),
                kcl_A=max(t["kcl_A"] for t in r.points),
                nodes=r.mesh.n,
            )

        return dict(
            ok=True,
            engine=engine_version,
            citation=citation(),
            model=MODELS[closure][0],
            sha256=MODELS[closure][2],
            parameters=asdict(self),
            gate_V=list(gate_V),
            baseline=info(b),
            learned=info(a),
            reference=dict(nodes=ref.mesh.n, current_A=ref.current().tolist()),
            scope="Numerical comparison to a refined classical DD mesh. No process accuracy claim.",
        )


def model_card():
    return dict(
        model=MODEL_NAME,
        version=__version__,
        engine=engine_version,
        weight_sha256=SHA256,
        domain={k: list(r) for k, r in zip(NAMES, RANGES)},
        sheet_area_nm2=90.0,
        extent_nm=40.0,
        temperature_K=300.0,
        eot_nm=1.0,
        source_V=0.0,
        drain_V=0.7,
        gate_V=[0.0, 0.7],
        coarse_nodes=270,
        reference_nodes=3311,
        train_devices=128,
        selection_devices=32,
        test_devices=64,
        operators={
            k: dict(
                name=v[0],
                weights_sha256=v[2],
                drain_V=[0.0, 0.7] if k == "sweep" else 0.7,
                frequencies_Hz=[1.0e6] if k == "sweep" else [],
            )
            for k, v in MODELS.items()
        },
        output="Seven log coefficients for positive electrostatic, transport and gate weights.",
        excludes=[
            "arbitrary mesh",
            "pMOS",
            "quantum or degenerate statistics",
            "AC except 1 MHz for the sweep operator",
            "new material combinations",
        ],
    )


__all__ = [
    "Nanosheet",
    "StackDG",
    "stack_card",
    "capabilities",
    "citation",
    "model_card",
    "__version__",
    "reference_text",
    "engine_version",
]
