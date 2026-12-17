# EML RPN Complexity Search and Explicit Expressions (Tables 10-12)

This directory contains the search tools, explicit EML expressions, and verification scripts behind Tables 10, 11, and 12 of the article.

An EML term is written in Reverse Polish Notation (RPN) over leaves `1`, `x`, `y` and the binary operator `E` (for `EML(a, b) = exp(a) - Log(b)`). A term with `n` leaves has `n - 1` operators and RPN code length `K = 2n - 1`, which equals Mathematica's `LeafCount`. For complex-domain rows in Table 12 (written with variables `z, w` in the article), the RPN strings use leaves `x, y`.

## Contents

- `tables_10_12_terms.tsv` - All explicit EML RPN expressions behind every finite entry of Tables 10, 11, and 12 across all four semantics (plus 11 additional constants searched alongside Table 10). The two large Theorem 1 trees in Table 11 (`sqrt(x)` on `x >= 0` with `K = 556,645` and `x^y` with `x = 0 < y` with `K = 1,396,101`) are referenced directly to `../EML_lean_proofs/` and checked automatically.
- `verify_tables_10_12.py` - Verifies every explicit expression in `tables_10_12_terms.tsv` in its declared semantics (`mpmath`, 128 and 256 digits), cross-checks hand-built real terms (`build_real.py`), compiler outputs (`../EML_compiler/eml_compiler_v4.py`), and Lean-derived terms (`../EML_lean_proofs/`), checks consistency with all lower bounds `K_min`, and optionally prints the LaTeX rows of Tables 10-12 (`--latex`).
- `sem4.py` - High-precision `mpmath` evaluator for the four semantics `R`, `Rinf`, `C`, and `Cinf` (Table A.1).
- `verify_rpn.py` - Independent dual-precision CLI checker (150 and 600 digits) with node tracing (`--trace`) and operand-absorption detection for impostor terms.
- `build_real.py` - Hand construction and grid test for the 10 strict-real natural-domain function expressions (`K = 77` to `1599`) in Table 11.
- `eml_mitm.cpp`, `mitm.inc`, `f32kern.h`, `f32gpu.cu` - Exhaustive table builder and meet-in-the-middle search engine (CPU + optional CUDA single-precision sieve) used to obtain the lower bounds `K_min` and optimal search terms (`s`) in Tables 10-12.
- `eml_truth_branch.py`, `find_targets_branch.py`, `emlb.py` - High-precision `mpmath` enumerator used to verify small tables and to obtain the 6-point lower bound `K_min = 17` for principal `Log z` in Table 12.
- `CUDA_recognizer/` - Earlier standalone FP32/complex32 GPU recognizers and Wolfram symbolic check notebook. See [CUDA_recognizer/README.md](CUDA_recognizer/README.md).
- `docs/` - Standalone technical note on the RPN complexity search methodology and limits: [RPN_complexity_search.pdf](docs/RPN_complexity_search.pdf).

## Quick verification of Tables 10-12

Requires Python 3 with `mpmath` (and `sympy` for the compiler cross-check):

```bash
python verify_tables_10_12.py
```

Add `--latex` to print the LaTeX table rows for Tables 10, 11, and 12, or `--fast` to evaluate at 64 and 128 digits instead of 128 and 256 digits.

Additional standalone checks:

```bash
python sem4.py
python build_real.py
python verify_rpn.py --trace "-1/2=1111111EEE1EE11E1EEE11E1E1EEE1E"
```

## Search methodology behind the lower limits

### Four semantics

The tables report bounds `K_min < K <= K_max` in four semantics:

1. `R` (strict real `eml`): real values only, `ln(b)` defined only for `b > 0`.
2. `Rinf` (extended reals): adds `-inf` and `+inf` with `ln(0) = -inf`, `exp(-inf) = 0`, `exp(+inf) = +inf`, `ln(+inf) = +inf`, and `inf - inf` undefined. A finite value can arise in one new way: `eml(-inf, b) = -ln(b)`. The shortest term of `-inf` is `11111E1EEEE` (`K = 11`).
3. `C` (ordinary complex `EML`): principal `Log` with `Im Log in (-pi, pi]` and `Log(0)` undefined.
4. `Cinf` (extended complex `EML-bar`, Appendix A): adds `inf-` and `inf+` according to Table A.1.

Because every valid term in `R` is valid in `Rinf` and `C`, and every term in `Rinf` or `C` is valid in `Cinf`, the minimal `K` can only decrease along these inclusions. Over `Cinf`, any finite-valued term that passes through an infinity must contain a node `EML(inf-, w) = -Log(w)` with `w != 0`. No term with `K <= 5` evaluates to `0` (either as a constant or at the search probe points), so `0` needs `K >= 7`, `inf+` needs `K >= 9`, `inf-` needs `K >= 11`, and `EML(inf-, w)` needs `K >= 13`. Therefore `K_min(Cinf) >= min(K_min(C), 11)` (so the minimal `K` is at least `min(K_min(C) + 2, 13)`), which gives the starred bounds (`*`) in Tables 11 and 12 where no separate `Cinf` function search was run. Furthermore, any `inf-` subterm can be replaced by the shortest one (`K = 11`), so searching over `Cinf` (or `Rinf`) is equivalent to searching over `C` (or `R`) with that single additional left operand at 6 leaves.

### Two-stage algorithm

`eml_mitm.cpp` works in two stages:

1. **Table generation (Step 0):** For `n = 1, 2, ...`, all distinct values of `n`-leaf terms are formed as `exp(a) - Log(b)` from earlier levels `i` and `n - i`. Values that already appeared at a smaller level are discarded, so the first level containing a target gives its least `K`. Tables were built up to `K = 39` over `C` (`4.1e8` values), `Rinf`, and `Cinf`, and up to `K = 41` over `R`. For functions, tables reached `K = 25` (unary) and `K = 19` (binary) at positive probes, and up to `K = 31` (unary) and `K = 25` (binary) with mixed-sign probes over `R` and `Rinf` (`K = 21` for `x^y`).
2. **Meet-in-the-middle search (`mitm.inc`):** Larger trees are decomposed into a path from the root down to a pair of table entries, with a table entry attached at each step. Target values are propagated down the path by inverting `EML` step by step until table lookup applies. Over `C` and `Cinf`, `exp` has infinitely many inverse branches. To cover all branches (`--exact`), terms up to `n - 2` leaves are also evaluated forward through a single-precision sieve (`f32kern.h` / `f32gpu.cu`), followed by double, quadruple, and multiple precision.

Values are tracked in quadruple precision (`__float128`, 113 bits) with rigorous error bounds. Whenever quadruple precision cannot decide (cancellation, near-zero parts, or candidate duplicates), Tier 3 re-evaluates the term from its leaves in MPFR at 2304 bits (~690 decimal digits).

### Probe points for functions

A search accepts a function term if it agrees with the target at fixed probe points:

- Over `C` (all rows of Tables 11 and 12 except `Log z`): two positive probes `x = 0.57721566490153286, 2.6854520010653064` and `y = 1.2824271291006226, 0.91596559417721901`. Because these lie inside every natural domain, the resulting `K_min` holds for every row of that function.
- Over `R` and `Rinf` on natural real domains: mixed-sign probes `x = -3.3598856662431775, 2.8077702420285194` and `y = 3.2758229187218113, -1.2824271291006226`. For `x^y`, positive `x` probes are paired with mixed-sign `y = 1.2824271291006226, -0.91596559417721901`. For `ln x`, `sqrt(x)`, and `log_x y`, the positive probes remain.
- For principal `Log z` in Table 12: six complex probes (see below), excluding all terms with `K <= 17` over both `C` and `Cinf`.

Because agreement at probe points does not guarantee agreement on a whole domain, `K_max` in Tables 11 and 12 is always the length of an explicit term checked across the full test grid of its row (up to 59 real and complex points, including negative reals and `|Im z| > pi`).

### Four limits of numerical search

A lower bound `K_min` in Tables 10-12 is the outcome of an exhaustive numerical search, not a formal proof, and is subject to four qualifications:

1. **Range:** Terms with any intermediate modulus outside `[1e-290, 1e290]` are discarded (iterated exponentials such as `exp(exp(exp(e))) ~ 10^(1.6e6)` leave standard ranges immediately).
2. **Resolution (clean terms):** All terms within range are covered for constants up to `K = 65` (`R`), `K = 63` (`Rinf`), `K = 57` (`C` open constants, `51` for all), and `K = 55` (`Cinf` open constants, `51` for all), and for functions up to `K = 57` (unary) and `K = 49` (binary) over `R` and `Rinf` (`K = 43` for `x^y`, `K = 47` for `sqrt(x)`, `K = 35` for `log_x y`), and up to `K = 25` (unary) and `K = 19` (binary) over `C`. Beyond those depths over `C` and `Cinf`, the search is restricted to **clean** terms (marked with a dagger): no operation has an operand smaller than the other by more than `2^-94`, no difference cancels below `2^-94` of its operands, and no exponential acts on an argument that small. Clean constant searches reach `K = 65` over `C` and `K = 61` over `Cinf`. Function searches above the table over `C` (marked with a double dagger) additionally follow only one inverse branch of `exp`.
3. **Duplicates:** Sub-resolution (`S`) table entries are identified by 113-bit digits and a first-order displacement without a 2304-bit check. Testing with full 2304-bit comparison adds 57 values over `R` through `K = 35` (none of which is a constant in Table 10, and re-running ten constants with `41 <= K <= 63` yielded the same `K`), but the underlying table is not guaranteed to hold every distinct `S` value.
4. **False identities (impostors):** Finite precision admits near-identities that fail in exact semantics. For example, over `R` the `K = 31` term `111E1111EE1E1E1EE11E1E1EE1EEE1E` differs from `1/2` by `7.2e-116` (it is the `K = 29` `Rinf` term with `-261.0...` in place of `-inf`), passing double-precision tests even though the true least length over `R` is `K = 35`. `eml_mitm` guards against these via sub-resolution tracking and 2304-bit checks, and `verify_rpn.py` checks operand absorption at 150 and 600 digits.

## Building and running `eml_mitm`

Written for GCC on x86-64 Linux with MPFR (built with `__float128` support), GMP, `libquadmath`, and OpenMP. Build `-DNP=1` for constants and `-DNP=2` for functions (two probe points):

```bash
# CPU builds
g++ -O3 -march=native -std=gnu++17 -fopenmp -fno-math-errno -DNP=1 eml_mitm.cpp -o eml_mitm1 -lmpfr -lgmp -lquadmath
g++ -O3 -march=native -std=gnu++17 -fopenmp -fno-math-errno -DNP=2 eml_mitm.cpp -o eml_mitm2 -lmpfr -lgmp -lquadmath

# Optional CUDA single-precision sieve build (for --exact --clean --f32 2)
nvcc -O3 -std=c++17 -maxrregcount=128 -I. -c f32gpu.cu -o f32gpu.o
g++ -O3 -march=native -std=gnu++17 -fopenmp -fno-math-errno -DNP=1 -DF32_GPU eml_mitm.cpp f32gpu.o -o eml_mitm1_gpu -lmpfr -lgmp -lquadmath -lcudart -lpthread
```

Recommended shell settings for deep runs:

```bash
export OMP_STACKSIZE=512M
ulimit -s 4000000
```

Quick self-check using the built-in etalon mode (verifies that the search recovers all table entries above a cutoff level at their exact level, runs in seconds):

```bash
./eml_mitm1 --maxn 12 --threads 8 --etalon 1000000 --nt 6 --exact --clean
```

Representative commands to reproduce the Table 10-12 search limits (deep runs require 40-110 GB RAM and multi-core CPU / NVIDIA GPU):

```bash
# Table 10 constants: R (to K = 63 / 65) and Rinf (to K = 63)
./eml_mitm1 --real --maxn 20 --mitm 32 --threads 16
./eml_mitm1 --real --inf --maxn 20 --mitm 32 --threads 16

# Table 10 constants: C all terms (to K = 51 / 57) and clean terms (to K = 65)
./eml_mitm1 --maxn 19 --mitm 26 --exact --threads 16
./eml_mitm1_gpu --maxn 19 --mitm 33 --exact --clean --f32 2 --threads 16

# Table 10 constants: Cinf all terms (to K = 51 / 55) and clean terms (to K = 61)
./eml_mitm1 --inf --maxn 19 --mitm 26 --exact --inf-search --threads 16
./eml_mitm1_gpu --inf --maxn 19 --mitm 31 --exact --clean --inf-search --f32 2 --threads 16

# Table 11 functions over R and Rinf on natural real domains (add --inf for Rinf)
./eml_mitm2 --real --vars 1 --maxn 16 --hbits 28 --mitm 29 --probe -3.3598856662431775,2.8077702420285194 --threads 12
./eml_mitm2 --real --vars 2 --maxn 13 --hbits 28 --mitm 25 --probe -3.3598856662431775,2.8077702420285194,3.2758229187218113,-1.2824271291006226 --threads 12
./eml_mitm2 --real --vars 2 --maxn 11 --hbits 28 --mitm 22 --probe 0.57721566490153286,2.6854520010653064,1.2824271291006226,-0.91596559417721901 --mitmskip "x*y,y/x,x/y,(x+y)/2,x^2+y^2,hypot" --threads 2

# Table 11 functions at positive probes (R, Rinf, and C)
./eml_mitm2 --real --vars 1 --maxn 13 --mitm 24 --threads 16
./eml_mitm2 --real --vars 2 --maxn 10 --mitm 18 --threads 16
./eml_mitm2 --vars 1 --maxn 12 --mitm 22 --clean --threads 16
./eml_mitm2 --vars 2 --maxn 10 --mitm 17 --clean --threads 16
```

See the header comment of `eml_mitm.cpp` for the full list of command-line options.

## Reproducing the 6-point `Log z` lower bound (Table 12)

To confirm that no EML term of length `K <= 17` computes the principal complex logarithm `Log z` on `C \ {0}` over `C` or `Cinf`, run the exhaustive 1600-digit enumerator up to `n = 10` leaves (`K <= 19`) at six complex probe points (requires ~45 GB RAM at `n = 10`):

```bash
PR="2.6854520010653064 -0.57721566490153286 -1.3+0.4j -0.8-1.1j 5.3-1.9j -0.8+6.3j"

# Over C (no infinities)
python eml_truth_branch.py --vars 1 --probes "$PR" --maxn 10 --branch P --dump unaryD_P_n10.tsv
python find_targets_branch.py P unaryD_P_n10.tsv "$PR"

# Over Cinf (with infinities)
python eml_truth_branch.py --vars 1 --inf --probes "$PR" --maxn 10 --branch P --dump unaryE_P_n10.tsv
python find_targets_branch.py P+inf unaryE_P_n10.tsv "$PR"
```

Both runs find no term matching principal `Log z` at all six points with `K <= 17`. The first term passing all six points appears at `K = 19` (`111ExEE111ExEExE1EE`), which still fails in an annulus around `|z| = exp(e^e)`. Hence `K_min = 17` in both columns of Table 12.
