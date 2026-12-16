#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent

CASES = [
    ("Half[x]", -8.0, 8.0, 0.5),
    ("Minus[x]", -8.0, 8.0, 0.5),
    ("Log[x]", -8.0, 8.0, 0.5),
    ("Exp[x]", -8.0, 8.0, 0.5),
    ("Inv[x]", -8.0, 8.0, 0.5),
    ("Sqrt[x]", -8.0, 8.0, 0.5),
    ("Sqr[x]", -8.0, 8.0, 0.5),
    ("Cosh[x]", -8.0, 8.0, 0.5),
    ("Cos[x]", -8.0, 8.0, 0.5),
    ("Sinh[x]", -8.0, 8.0, 0.5),
    ("Sin[x]", -8.0, 8.0, 0.5),
    ("Tanh[x]", -8.0, 8.0, 0.5),
    ("Tan[x]", -8.0, 8.0, 0.5),
    ("ArcSinh[x]", -8.0, 8.0, 0.5),
    ("ArcTanh[x]", -8.0, 8.0, 0.5),
    ("ArcSin[x]", -8.0, 8.0, 0.5),
    ("ArcCos[x]", -8.0, 8.0, 0.5),
    ("ArcTan[x]", -8.0, 8.0, 0.5),
    ("ArcCosh[x]", -8.0, 8.0, 0.5),
    ("LogisticSigmoid[x]", -8.0, 8.0, 0.5),
    ("x", -8.0, 8.0, 0.5),
]


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=DIR, check=True, text=True, capture_output=True).stdout


def parse_output(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        out[key.strip()] = value.strip()
    return out


def parse_err(value: str) -> tuple[float, float]:
    err_s, x_s = value.split(" at x=")
    return float(err_s), float(x_s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dps", type=int, default=128)
    args = ap.parse_args()

    results = []
    for expr, xmin, xmax, step in CASES:
        run([sys.executable, "./make_eml_mpmath.py", expr, str(xmin), str(xmax), str(step), str(args.dps)])
        out = parse_output(run([sys.executable, "./test_eml_mpmath.py"]))
        re_err, re_x = parse_err(out["worst re err"])
        im_err, im_x = parse_err(out["worst im err"])
        results.append({
            "expr": expr,
            "samples": int(out["samples"]),
            "out": int(out["out_of_domain"]),
            "valid": int(out["valid"]),
            "nonfinite": int(out["nonfinite"]),
            "re": abs(re_err),
            "re_x": re_x,
            "im": abs(im_err),
            "im_x": im_x,
        })

    grid_xmin, grid_xmax, grid_step = CASES[0][1], CASES[0][2], CASES[0][3]
    lines = [
        f"Unary EML Suite: mpmath (mp.dps={args.dps})",
        "",
        f"Testing on [{grid_xmin:g}, {grid_xmax:g}, {grid_step:g}] grid",
        "",
    ]
    for r in results:
        in_domain = r["samples"] - r["out"]
        lines.append(
            f"{r['expr']:<20} valid={r['valid']:>4}/{in_domain:<4} out-of-real-domain={r['out']:<4} nonfinite={r['nonfinite']:<3} "
            f"max|re|={r['re']:>10.3e} @ {r['re_x']:.6g}  max|im|={r['im']:>10.3e} @ {r['im_x']:.6g}"
        )
    worst_re = max(results, key=lambda r: (math.inf if math.isnan(r["re"]) else r["re"]))
    worst_im = max(results, key=lambda r: (math.inf if math.isnan(r["im"]) else r["im"]))
    lines.extend([
        "",
        f"Worst real error : {worst_re['expr']} -> {worst_re['re']:.3e} at x={worst_re['re_x']:.6g}",
        f"Worst imag error : {worst_im['expr']} -> {worst_im['im']:.3e} at x={worst_im['im_x']:.6g}",
    ])
    report = "\n".join(lines) + "\n"
    path = DIR / "unary_suite_report_mpmath.txt"
    path.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
