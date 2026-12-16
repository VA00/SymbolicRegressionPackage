# emlb.py - EML operator eml_I(z, w) = exp(z) - log_I(w) for a chosen branch of the logarithm.
#
# log_I(w) = ln|w| + i*arg_I(w), where arg_I(w) lies in the half-open interval I of length 2 pi:
#     I = [alpha, alpha + 2 pi)   ("bottom": lower endpoint included), or
#     I = (alpha, alpha + 2 pi]   ("top":    upper endpoint included).
# Named branches:
#     P   (-pi, pi]      principal Log: the operator EML of the article
#     L   [-pi, pi)      auxiliary logarithm L of Lemma 3 (mirror image of P)
#     T   [0, 2 pi)      logarithm T of Lemma 18 (cut on the positive real axis)
#     Tm  (-2 pi, 0]     mirror image of T
#     U   [-pi/2, 3pi/2) cut on the negative imaginary axis
#     D   (-3pi/2, pi/2] mirror image of U (cut on the positive imaginary axis)
#     P1  (pi, 3 pi]     next sheet of principal Log: log 1 = 2 pi i
# Values are mpmath numbers or the strings "+inf", "-inf" (Appendix A):
#     exp(-inf) = 0, exp(+inf) = +inf, log 0 = -inf, log(+-inf) = +inf, inf - inf undefined.
# With ext=False (Eq. 4 of the article) log 0 is undefined and no infinity occurs.
from mpmath import mp, mpf, mpc, exp, log, pi, floor

mp.dps = 120
TOL = mpf(10) ** (-70)
PINF, MINF = "+inf", "-inf"

BRANCHES = {
    "P": (-1.0, "top"), "L": (-1.0, "bottom"), "T": (0.0, "bottom"), "Tm": (-2.0, "top"),
    "U": (-0.5, "bottom"), "D": (-1.5, "top"), "P1": (1.0, "top"),
}


class Undefined(Exception):
    pass


def snap_rel(x):
    x = mpc(x)
    re, im, m = x.real, x.imag, abs(x)
    if abs(re) < TOL * m:
        re = mpf(0)
    if abs(im) < TOL * m:
        im = mpf(0)
    return mpc(re, im)


def snap_abs(x):
    x = mpc(x)
    re, im = x.real, x.imag
    if abs(re) < TOL:
        re = mpf(0)
    if abs(im) < TOL:
        im = mpf(0)
    return mpc(re, im)


def diff(a, b):
    d = a - b
    re, im = d.real, d.imag
    if abs(re) < TOL * max(abs(a.real), abs(b.real)):
        re = mpf(0)
    if abs(im) < TOL * max(abs(a.imag), abs(b.imag)):
        im = mpf(0)
    return mpc(re, im)


def log_branch(w, branch):
    """log_I(w) for a non-zero complex w."""
    alpha_pi, closed = BRANCHES[branch] if isinstance(branch, str) else branch
    alpha = mpf(alpha_pi) * pi
    l = snap_abs(log(w))                      # principal: Im in (-pi, pi], real w < 0 gives +pi
    th = l.imag
    th = th - 2 * pi * floor((th - alpha) / (2 * pi))
    if abs(th - alpha) < TOL or abs(th - alpha - 2 * pi) < TOL:   # w is exactly on the cut
        th = alpha if closed == "bottom" else alpha + 2 * pi
    return snap_abs(mpc(l.real, th))


class Op:
    """The operator for one branch, counting evaluations."""

    def __init__(self, branch="P", ext=False):
        self.branch, self.ext, self.nodes = branch, ext, 0

    def log(self, w):
        if w is PINF or w is MINF:
            return PINF
        if w == 0:
            if not self.ext:
                raise Undefined("log 0")
            return MINF
        return log_branch(w, self.branch)

    def __call__(self, z, w):
        self.nodes += 1
        if z is PINF:
            a = PINF
        elif z is MINF:
            a = mpc(0)
        else:
            if abs(z.real) > 10 ** 15:
                raise OverflowError("exp of a number beyond 1e15")
            a = snap_rel(exp(z))
        b = self.log(w)
        if a is PINF:
            if b is PINF:
                raise Undefined("inf - inf")
            return PINF
        if b is PINF:
            return MINF
        if b is MINF:
            return PINF
        return diff(a, b)


def conj(v):
    return v if isinstance(v, str) else mpc(v.real, -v.imag)


def rpn_eval(code, op, env=None):
    """Evaluate a term in reverse Polish notation: 1, variables in env, E = operator."""
    st = []
    for c in code:
        if c == "E":
            b = st.pop()
            a = st.pop()
            st.append(op(a, b))
        elif c == "1":
            st.append(mpc(1))
        else:
            st.append(env[c])
    assert len(st) == 1
    return st[0]


def same(a, b, tol=mpf(10) ** (-60)):
    if isinstance(a, str) or isinstance(b, str):
        return a is b
    return abs(a - b) <= tol * max(1, abs(b))
