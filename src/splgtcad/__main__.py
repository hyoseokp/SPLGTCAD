from __future__ import annotations

import argparse
import json
import sys

from . import (
    Nanosheet,
    __version__,
    capabilities,
    citation,
    model_card,
    reference_text,
    stack_card,
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("stack", "stack-design"):
        from .stack import stack_cli

        try:
            if argv[0] == "stack-design":
                from torchtcad.device import dumpable
                from torchtcad.gaa3d.command import design_arguments, run_design

                cli = argparse.ArgumentParser(
                    prog="splgtcad stack-design",
                    description="Constrained StackDG design on the isolated three-sheet device",
                )
                design_arguments(cli, learned=True)
                r = run_design(cli.parse_args(argv[1:]), learned=True, citation=citation())
                print(json.dumps(r, default=dumpable, allow_nan=False, indent=2))
                return 0 if r["ok"] else 2
            return stack_cli(argv[1:])
        except (
            RuntimeError,
            ValueError,
            OSError,
            TypeError,
            KeyError,
            ArithmeticError,
            ImportError,
            IndexError,
        ) as exc:
            print(json.dumps(dict(ok=False, error=str(exc))), file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(
        prog="splgtcad", description="Learned Si nanosheet operators for TorchTCAD"
    )
    parser.add_argument("--version", action="version", version="SPLGTCAD " + __version__)
    parser.add_argument(
        "action",
        choices=[
            "stack",
            "info",
            "capabilities",
            "solve",
            "check",
            "gradient",
            "inverse",
            "cite",
            "mcp",
            "coefficients",
            "smoke",
        ],
    )
    parser.add_argument("--format", choices=["json", "bibtex", "cff"], default="json")
    parser.add_argument("--predictor", choices=["tangent", "extrapolate"], default="tangent")
    parser.add_argument(
        "--gate", type=float, nargs="+", help="Gate samples in volts for solve or check"
    )
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--objective", choices=["drive", "delay"], default="drive")
    parser.add_argument("--minimum-drive", type=float, default=1.0)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--closure", choices=["current", "balanced", "sweep"], default="current")
    parser.add_argument("--drain", type=float, default=0.7)
    parser.add_argument("--ac", action="store_true", help="1 MHz small signal with --closure sweep")
    parser.add_argument(
        "--parameters",
        type=json.loads,
        default=None,
        help="JSON object of the four supported design inputs",
    )
    parser.add_argument("--out", "-o", help="New run directory, for solve or inverse")
    parser.add_argument("--leakage-fraction", type=float, default=0.73)
    parser.add_argument("--verify-resolution", type=float, default=1.4)
    args = parser.parse_args(argv)
    try:
        if args.action == "mcp":
            from .mcp_server import build

            build().run()
            return 0
        if args.action == "cite":
            if args.format == "json":
                print(json.dumps(citation(), indent=2))
            else:
                print(reference_text(args.format))
            return 0
        if args.format != "json":
            raise ValueError("Use --format only with cite")
        if args.gate and args.action not in ("solve", "check"):
            raise ValueError("Use --gate only with solve or check")
        if args.predictor != "tangent" and args.action != "solve":
            raise ValueError("Use --predictor with solve")
        if args.parameters is not None and not isinstance(args.parameters, dict):
            raise ValueError("--parameters needs a JSON object")
        if (args.ac or args.drain != 0.7) and args.action != "solve":
            raise ValueError("Use --ac or --drain with solve")
        if args.action in ("info", "capabilities", "inverse") and args.parameters is not None:
            raise ValueError("No input override for this action")
        if args.action not in ("solve", "inverse") and args.out:
            raise ValueError("Use shell redirection for JSON")
        obj = Nanosheet(**(args.parameters or {}))
        if args.action == "smoke":
            from .diagnostics import smoke

            result = smoke(obj, backend=args.backend, closure=args.closure)
        elif args.action == "coefficients":
            result = obj.coefficients(args.closure)
        elif args.action == "capabilities":
            result = capabilities()
        elif args.action == "info":
            result = dict(**model_card(), stackdg=stack_card())
        elif args.action == "solve":
            r = obj.solve(
                backend=args.backend,
                closure=args.closure,
                drain_V=args.drain,
                gate_V=args.gate,
                predictor=args.predictor,
                frequencies=[1.0e6] if args.ac else None,
            )
            if args.out:
                r.save(args.out)
            result = r.summary()
        elif args.action == "gradient":
            result = obj.gradients(args.backend, closure=args.closure)
        elif args.action == "check":
            result = obj.compare(
                args.backend, closure=args.closure, **({"gate_V": args.gate} if args.gate else {})
            )
        else:
            from torchtcad.commands import design_job

            if not args.out:
                parser.error("inverse requires --out")
            result = design_job(
                args.out,
                backend=args.backend,
                leakage_fraction=args.leakage_fraction,
                verify_resolution=args.verify_resolution,
                learned=True,
                closure=args.closure,
                geometry_only=args.geometry_only,
                objective=args.objective,
                minimum_drive=args.minimum_drive,
            )
        if args.action != "info":
            result.setdefault("citation", citation())
        print(json.dumps(result, allow_nan=False, indent=2))
        return 2 if result.get("verified") is False or result.get("ok") is False else 0
    except (
        RuntimeError,
        ValueError,
        OSError,
        TypeError,
        KeyError,
        ArithmeticError,
        ImportError,
    ) as e:
        print(json.dumps(dict(ok=False, error=str(e))), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
