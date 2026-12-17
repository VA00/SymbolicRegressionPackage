# SymbolicRegressionPackage

Wolfram Mathematica package for brute-force symbolic regression: exhaustive search over expression trees built from user-specified constants, unary functions, and binary operations.


## Core functionality


- `RecognizeConstant[x]` — identify an analytic formula for a numeric value, searching in order of growing Kolmogorov complexity.
- `RecognizeFunction`, `RecognizeSequence` — same idea for univariate data and integer sequences.
- `RandomExpression[]`, `EnumerateExpressions[]` — generate random or exhaustive expression trees from given building blocks.
- `VerifyBaseSet[constants, functions, operations]` — bootstrapping completeness check: given a set of primitives, verify whether elementary functions can be reconstructed from given primitives.

## Quick start

Check out examples from `SymbolicRegressionPackage_Examples.nb`.


## Repository structure

- [`SymbolicRegression.m`](SymbolicRegression.m) — main Mathematica package
- [`EML_toolkit/`](EML_toolkit/) — Lean 4 proofs, EML compiler (Python) with its numerical test harnesses (C, NumPy, PyTorch, mpmath), figure scripts, PyTorch tree trainer, and shortest-expression search tools
- `rust_*/` — Rust reimplementation of the bootstrapping procedure and search tools (~35 s vs ~40 min in Mathematica); [`rust_verify/EML_verification/`](rust_verify/EML_verification/) holds the symbolic verification scripts and notebooks
- [`rust_verify_parallel/`](rust_verify_parallel/) — parallel, single-probe numerical sieve for rapidly finding candidate reconstruction formulas; candidates require separate verification

## Documentation

- [Software and reproducibility](EML_toolkit/docs/Software_and_reproducibility.pdf)
- [RPN complexity search](EML_toolkit/EML_RPN_complexity/docs/RPN_complexity_search.pdf)
- [EML tree training](EML_toolkit/EML_tree_training/docs/EML_tree_training.pdf)
- [Discovery procedure details](rust_verify/EML_verification/docs/Reduction_procedure_details.pdf)


## Requirements

- Wolfram Mathematica (≥13.0)
- Python ≥3.9 with NumPy, PyTorch, mpmath (for EML toolkit)
- Rust ≥1.70 (for rust tools)
- C/C++ compiler (for `EML_toolkit/EML_compiler/Test_C_math_h` and `EML_toolkit/EML_RPN_complexity`)
- CUDA toolkit (for `EML_toolkit/EML_RPN_complexity/CUDA_recognizer`)


## License

MIT
