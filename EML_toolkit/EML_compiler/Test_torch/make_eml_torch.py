#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


DIR = Path(__file__).resolve().parent
PARENT = DIR.parent
FUNC_NAME = "eml_f"


def infer_ref(expr: str) -> tuple[str, str, str]:
    fn = expr.split("[", 1)[0].lower()
    mapping = {
        "half": ("ref_half", "ref_half", "torch.ones_like(x, dtype=torch.bool)"),
        "minus": ("ref_minus", "ref_minus", "torch.ones_like(x, dtype=torch.bool)"),
        "inv": ("ref_inv", "ref_inv", "~torch.isclose(x, tr(0.0), atol=1e-12, rtol=0.0)"),
        "sqr": ("ref_sqr", "ref_sqr", "torch.ones_like(x, dtype=torch.bool)"),
        "logisticsigmoid": ("ref_logistic_sigmoid", "ref_logistic_sigmoid", "torch.ones_like(x, dtype=torch.bool)"),
        "x": ("ref_identity", "ref_identity", "torch.ones_like(x, dtype=torch.bool)"),
        "sin": ("ref_torch_sin", "torch.sin", "torch.ones_like(x, dtype=torch.bool)"),
        "cos": ("ref_torch_cos", "torch.cos", "torch.ones_like(x, dtype=torch.bool)"),
        "tan": ("ref_torch_tan", "torch.tan", "(torch.abs(torch.cos(x)) > 1e-12)"),
        "sinh": ("ref_torch_sinh", "torch.sinh", "torch.ones_like(x, dtype=torch.bool)"),
        "cosh": ("ref_torch_cosh", "torch.cosh", "torch.ones_like(x, dtype=torch.bool)"),
        "tanh": ("ref_torch_tanh", "torch.tanh", "torch.ones_like(x, dtype=torch.bool)"),
        "exp": ("ref_torch_exp", "torch.exp", "torch.ones_like(x, dtype=torch.bool)"),
        "log": ("ref_torch_log", "torch.log", "(x > 0.0)"),
        "sqrt": ("ref_torch_sqrt", "torch.sqrt", "(x >= 0.0)"),
        "asin": ("ref_torch_asin", "torch.asin", "((x >= -1.0) & (x <= 1.0))"),
        "acos": ("ref_torch_acos", "torch.acos", "((x >= -1.0) & (x <= 1.0))"),
        "atan": ("ref_torch_atan", "torch.atan", "torch.ones_like(x, dtype=torch.bool)"),
        "asinh": ("ref_torch_asinh", "torch.asinh", "torch.ones_like(x, dtype=torch.bool)"),
        "acosh": ("ref_torch_acosh", "torch.acosh", "(x >= 1.0)"),
        "atanh": ("ref_torch_atanh", "torch.atanh", "(torch.abs(x) < 1.0 - 1e-12)"),
        "arcsin": ("ref_torch_asin", "torch.asin", "((x >= -1.0) & (x <= 1.0))"),
        "arccos": ("ref_torch_acos", "torch.acos", "((x >= -1.0) & (x <= 1.0))"),
        "arctan": ("ref_torch_atan", "torch.atan", "torch.ones_like(x, dtype=torch.bool)"),
        "arcsinh": ("ref_torch_asinh", "torch.asinh", "torch.ones_like(x, dtype=torch.bool)"),
        "arccosh": ("ref_torch_acosh", "torch.acosh", "(x >= 1.0)"),
        "arctanh": ("ref_torch_atanh", "torch.atanh", "(torch.abs(x) < 1.0 - 1e-12)"),
    }
    return mapping.get(fn, ("ref_torch_sin", "torch.sin", "torch.ones_like(x, dtype=torch.bool)"))


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description="Generate a PyTorch test for one Wolfram-style expression.",
        usage="%(prog)s F[x] [xMin xMax dx]",
        epilog=(
            "Examples:\n"
            "  python make_eml_torch.py Sqrt[x] -8 8 0.5\n"
            "  python make_eml_torch.py ArcCos[x] -1 1 0.01\n\n"
            "Defaults: xMin=-8.0, xMax=8.0, dx=0.5\n"
            "Write the expression in Wolfram form, for example Sqrt[x], not Sqrt."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def parse_range(ap: argparse.ArgumentParser, bounds: list[str]) -> tuple[str, str, str]:
    x_min = "-8.0"
    x_max = "8.0"
    step = "0.5"
    if len(bounds) > 3:
        ap.error("expected at most 3 numbers: xMin xMax dx")
    if bounds:
        x_min = bounds[0]
    if len(bounds) > 1:
        x_max = bounds[1]
    if len(bounds) > 2:
        step = bounds[2]
    return x_min, x_max, step


def load_compiler_namespace() -> dict[str, object]:
    namespace: dict[str, object] = {}
    source = (PARENT / "eml_compiler_v4.py").read_text(encoding="utf-8")
    exec(compile(source, str(PARENT / "eml_compiler_v4.py"), "exec"), namespace)
    return namespace


def main() -> int:
    ap = build_parser()
    ap.add_argument("expr", metavar="F[x]", help="expression to compile, for example Sqrt[x]")
    ap.add_argument("bounds", nargs="*", help=argparse.SUPPRESS)
    args = ap.parse_args()

    x_min, x_max, step = parse_range(ap, args.bounds)
    ref, ref_label, domain = infer_ref(args.expr)

    namespace = load_compiler_namespace()
    try:
        eml_expr = namespace["eml_compile_from_string"](args.expr)
    except Exception as exc:
        ap.error(str(exc))

    py_expr = eml_expr.replace("[", "(").replace("]", ")").replace("EML(", "eml(")

    text = (DIR / "test_eml_torch.py.in").read_text(encoding="utf-8")
    repl = {
        "@NAME@": FUNC_NAME,
        "@REF@": ref,
        "@REF_LABEL@": ref_label,
        "@DOMAIN@": domain,
        "@XMIN@": x_min,
        "@XMAX@": x_max,
        "@STEP@": step,
        "@EXPR@": args.expr,
        "@PY_EXPR@": py_expr,
    }
    for key, value in repl.items():
        text = text.replace(key, value)
    out = DIR / "test_eml_torch.py"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
