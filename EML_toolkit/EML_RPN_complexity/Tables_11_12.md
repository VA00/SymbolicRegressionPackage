# Tables 11 and 12 · Checking the bounds

Each single entry gives the minimum tree size. A pair gives an excluded length and the size of a witness. There are 64 minima, 57 finite intervals and one open existence question. The dashes follow from the domain obstructions in the paper. These calculations concern functions. The constant search in Table 10 is unchanged.

## Reproduction

Run from `EML_toolkit/EML_RPN_complexity` using Python 3.9 or later. The interval calculation needs `gmpy2` (tested with 2.3.2 and MPFR 4.2.2). The structural check uses only the standard library. The numerical tests use `mpmath`.

```sh
python3 check_bounds.py
python3 verify_tables_10_12.py --latex
python3 certify.py
```

For the formal checks use the repository's Lean 4.35.0 project with Mathlib. After installing its dependencies as described in [the Lean README](../EML_lean_proofs/README.md), run

```sh
here=$(pwd)
(cd ../EML_lean_proofs && lake build EML.Complex.Arith EML.Real.Continuity EML.ExpLog) &&
(cd ../EML_lean_proofs && lake env lean "$here/TableChecks.lean") > lean.txt &&
python3 check_bounds.py --lean lean.txt
```

To compare the bounds directly with the LaTeX source of the paper, add `--tex /path/to/EML_JACM_v2_final.tex` to the last command.

The two large `LEAN:` records use the original terms from the paper. Lean counts their expanded nodes directly. For the extended real power at zero, `power.py` reproduces the complete 85,903-symbol string in `tables_10_12_terms.tsv`. The two complex input variables are encoded as x and y. E is the binary operator, so each E pops its right operand first.

In `bounds.tsv`, `previous_lower` and `previous_K` preserve the earlier numerical results, including the superscripts * (inferred cutoff) and dd (clean terms and one inverse branch). A previous single entry is recorded as single. The new `excluded_through` and `K_max` columns give the bounds used in the paper.

## Finite exclusions

Every ordered full binary tree with n leaves has a unique split into j and n−j leaves. The recursion in `certify.py` includes every split and checks the Catalan counts. At the all-ones input each shape has just one value. A failed test discards every labelling of that shape. Otherwise the program tries the remaining labellings, including repeated variables. A nonconstant function requires every variable on which it depends. A variable taking negative values cannot be a right leaf in either real semantics. A variable taking zero cannot be a right leaf in strict complex arithmetic.

The complex semantics with both infinities contains all three other semantics. Exclusion there suffices for all four. Extra exclusions for strict complex arithmetic use its own evaluator. Among the specializations used are y=1 for subtraction and the mean, x=y for the square, product and power, and x=1 for division. For the base logarithm x=1 is outside the domain. The first test instead uses x=1/2, y=1. Each remaining 1 leaf may then be either 1 or y.

The interval program encloses values conditional on definedness. It uses MPFR rounded down and up, with rectangular complex boxes. The logarithm uses the distance range and corner angles, enclosing the entire argument range at a possible crossing of the cut. For a known negative real its argument is exactly π. Trigonometric bounds use the derivative bound 1. MPFR overflow bounds are distinct from the two formal infinities. An inconclusive box remains a candidate. The exact simplifications use exp(Log u)=u on its domain, Log(exp t)=t for real t, subtraction cancellation and positivity. For instance exp(a)−1 exceeds −1 for every finite real a, even if exp(a) underflows. The runs at 192 and 384 bits give the same final lists. Set `EML_MPFR_BITS=384` for the second run. The Python enumeration is separate from Lean.

### Exact checks of the short lists

Write F(a,b)=exp(a)−Log b, E(a)=F(a,1), and L_a(v)=F(a,E(F(a,v))). Thus L=L_1 and exp(L_a(v))=v whenever v is finite and nonzero. With both infinities L_a(0) is negative infinity.

* **1/z and exp(−z) in strict complex arithmetic.** The four remaining trees in each row are E(F(L_a(F(b,t)),E(E(b)))), with a,b independently 1 or z. Here t=z or E(z), respectively. For b=1 choose z=exp(e) or z=e. For b=z choose an exponential fixed point in the principal strip. In each case F(b,t)=0, so L_a encounters Log 0. See `fixed_point` and `candidate_fails` in Lean. On the real line the choice b=x for the reciprocal works since exp(x)−Log x never vanishes.
* **−z with both infinities.** The two remaining terms have the form F(L_a(F(z,E(E(z)))),E(z)), a=1 or z. At z=4i the inner F is zero since exp(z) is in the principal strip. Both terms give −4i+2πi.
* **Principal Log.** The first two remaining terms are F(1,E(E(L_a(F(1,z))))), with a=1 or z. At −1 both return −iπ. The last is F(d,F(F(d,z),z)), d=exp(e). Equality at z=2 would give exp(exp(d))/2−ln 2=exp(exp(d))/2 by exponentiation, which is impossible.

## Witnesses

The leaf and exp have sizes 1 and 3. For real inputs the non-leaf identity is L(E(x)), and for unrestricted complex inputs with infinities it is E(L(z)). The short real arithmetic terms use exp(x)−x ≥ 1 and the addition and subtraction identities of Appendix B. In particular −x=(exp(x)−x)−exp(x), x−1=(e−1)−(e−x), and 1−x=exp(L(1))−x. With negative infinity available, F(−∞,E(x))=−x for real x. The short extended complex product and quotient are `prodX` and `divX` in Lean, including zero numerators and factors.

* **Strict complex reciprocal.** With c=F(1,e−exp(e)), Im c=−π. Therefore u=c−Log z cannot vanish. Exponentiating u−Log(exp c) gives 1/z. The extra turn cancels in the exponential.
* **Real inputs, complex evaluation.** For the base logarithm subtract (exp(y)−ln y)/ln x from exp(y)/ln x. The second logarithm of exp(y)−ln y is safe since exp(y)−ln y ≥ 2. With both infinities use divX(L(y),L(x)). On the complex domain use divX(−Log w,−Log z), computed directly by F(−∞,·). The ordinary complex quotient for real inputs subtracts (exp(x)−x)/y from exp(x)/y.
* **Mean on the complex plane.** Put S(u,v)=u−Log(exp v) and c=−iπ. Then S(c S(−z,w),c S(w,w))=−c(z+w) because c S(w,w) is real. Division by 2πi gives the mean. The same rotation yields the short sum and difference. Lean verifies the constants, the rotation, and the 179-node expansion.
* **Extended real power.** Take r=max(x,y)>0. If r=y the factor r^(y−r) is 1. If r=x the exponents add to y. For the short expansion set c=x+ln r, d=F(L(L(F(x,x))),1/r)=ln(exp(x)−ln x)−ln(1/r), b=(y−r) ln r. For x>0 we have exp(d)=r(exp(x)−ln x), so exp(exp(c)−(exp(d)−b)) is x^y. At x=0, d=+∞ and b=0, giving zero. Lean verifies the original composition and `eval_powerCore` with the stated values of r, b and 1/r. The shorter substitutions for those three arguments are the real arithmetic terms from the table. The explicit RPN expansion is checked by Python.

### Domain checks for the reused terms

For real x put g(x)=exp(x)−x. The real templates use g≥1, g−ln g≥1 and exp(x)−2x≥2−2 ln 2>0. The product groups the four terms in (exp(x)−g(x))(exp(y)−g(y)) into two sums. The argument exp(x+y)+g(x)g(y)−1 of the auxiliary logarithm is strictly positive. The reciprocal and quotient divide by the positive square of their nonzero denominator. For negative or zero numerators these templates require no logarithm of the numerator itself.

The extended complex product and quotient accept a zero first argument. In the 29-node real halving term set A=F(1,x). For x≠0 the value exp(A)=exp(e)/x is real, so the two occurrences of exp(A) add without winding. The result is exp(e)/(2 exp(A))=x/2. For x=0, A and the denominator become positive infinity, giving zero.

For the 97-node square root in the extended complex semantics, the outer exponential has argument z/2−Log(exp((z−Log z)/2)) for z≠0. Its value is exp(Log z/2), including on the negative axis. At z=0 the first half is zero and the second logarithm is positive infinity. The same boundary evaluation works over the extended reals.

The lengths measure tree size. For numerical evaluation, cancellations can require extra precision, especially in the formulas for real division and powers.
