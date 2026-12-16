#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


DIR = Path(__file__).resolve().parent
PARENT = DIR.parent
FUNC_NAME = "eml_f"


def infer_ref(expr: str) -> tuple[str, str]:
    fn = expr.split("[", 1)[0].lower()
    mapping = {
        "half": ("ref_half", "True"),
        "minus": ("ref_minus", "True"),
        "inv": ("ref_inv", "(x != 0)"),
        "sqr": ("ref_sqr", "True"),
        "logisticsigmoid": ("ref_logistic_sigmoid", "True"),
        "x": ("ref_identity", "True"),
        "sin": ("mp.sin", "True"),
        "cos": ("mp.cos", "True"),
        "tan": ("mp.tan", '(abs(mp.cos(x)) > mp.mpf("1e-30"))'),
        "sinh": ("mp.sinh", "True"),
        "cosh": ("mp.cosh", "True"),
        "tanh": ("mp.tanh", "True"),
        "exp": ("mp.exp", "True"),
        "log": ("mp.log", "(x > 0)"),
        "sqrt": ("mp.sqrt", "(x >= 0)"),
        "asin": ("mp.asin", "(-1 <= x <= 1)"),
        "acos": ("mp.acos", "(-1 <= x <= 1)"),
        "atan": ("mp.atan", "True"),
        "asinh": ("mp.asinh", "True"),
        "acosh": ("mp.acosh", "(x >= 1)"),
        "atanh": ("mp.atanh", "(abs(x) < 1)"),
        "arcsin": ("mp.asin", "(-1 <= x <= 1)"),
        "arccos": ("mp.acos", "(-1 <= x <= 1)"),
        "arctan": ("mp.atan", "True"),
        "arcsinh": ("mp.asinh", "True"),
        "arccosh": ("mp.acosh", "(x >= 1)"),
        "arctanh": ("mp.atanh", "(abs(x) < 1)"),
    }
    return mapping.get(fn, ("mp.sin", "True"))


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description="Generate an mpmath test for one Wolfram-style expression.",
        usage="%(prog)s F[x] [xMin xMax dx [digits]]",
        epilog=(
            "Examples:\n"
            "  python make_eml_mpmath.py Sqrt[x] -8 8 0.5 128\n"
            "  python make_eml_mpmath.py ArcCos[x] -1 1 0.01 128\n\n"
            "Defaults: xMin=-8.0, xMax=8.0, dx=0.5, digits=128\n"
            "Write the expression in Wolfram form, for example Sqrt[x], not Sqrt."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def parse_range(ap: argparse.ArgumentParser, bounds: list[str]) -> tuple[str, str, str, str]:
    x_min = "-8.0"
    x_max = "8.0"
    step = "0.5"
    digits = "128"
    if len(bounds) > 4:
        ap.error("expected at most 4 values: xMin xMax dx digits")
    if bounds:
        x_min = bounds[0]
    if len(bounds) > 1:
        x_max = bounds[1]
    if len(bounds) > 2:
        step = bounds[2]
    if len(bounds) > 3:
        digits = bounds[3]
    return x_min, x_max, step, digits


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

    x_min, x_max, step, digits = parse_range(ap, args.bounds)
    ref, domain = infer_ref(args.expr)

    namespace = load_compiler_namespace()
    try:
        eml_expr = namespace["eml_compile_from_string"](args.expr)
    except Exception as exc:
        ap.error(str(exc))

    py_expr = eml_expr.replace("[", "(").replace("]", ")").replace("EML(", "eml(")

    text = (DIR / "test_eml_mpmath.py.in").read_text(encoding="utf-8")
    repl = {
        "@NAME@": FUNC_NAME,
        "@REF@": ref,
        "@DOMAIN@": domain,
        "@XMIN@": x_min,
        "@XMAX@": x_max,
        "@STEP@": step,
        "@EXPR@": args.expr,
        "@C_EXPR@": py_expr,
        "@DPS@": digits,
    }
    for key, value in repl.items():
        text = text.replace(key, value)
    out = DIR / "test_eml_mpmath.py"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
