# find_targets_branch.py - find the first occurrence (smallest number of leaves) of each target
# among the values dumped by eml_truth_branch.py.
#
#   python find_targets_branch.py BRANCH dump.tsv                 constants
#   python find_targets_branch.py BRANCH dump.tsv "x1 x2 ..."     functions of x at these probes
#                                                                 ("std" = two standard positive probes)
#   BRANCH is P, L, T, Tm, U, D, or P1. Append "+inf" for a dump made with --inf.
#
# Each candidate agreeing to 1e-40 at every probe is re-evaluated at 2000 digits via emlb.py
# (snapping below 1e-1000) and accepted only if it agrees to 1e-900.
import os
import sys
import emlb
from emlb import Op, Undefined, rpn_eval
from mpmath import mp, mpf, mpc, e, pi, sqrt, log, exp

mp.dps = 2000
emlb.TOL = mpf(10) ** (-1000)
BR = sys.argv[1]
EXT = BR.endswith("+inf")
BR = BR.replace("+inf", "")
del sys.argv[1]
PX_STD = (0.57721566490153286, 2.6854520010653064)
I = mpc(0, 1)


def logb(z, br):
    """log_I(z) for the named branches."""
    l = log(z)
    if br == "P":
        return l
    if br == "L":
        return mpc(l.real, -pi) if (z.imag == 0 and z.real < 0) else l
    if br == "T":
        return l + 2 * pi * I if z.imag < 0 else l
    if br == "Tm":
        if z.imag > 0:
            return l - 2 * pi * I
        return mpc(l.real, -pi) if (z.imag == 0 and z.real < 0) else l
    raise ValueError(br)


if len(sys.argv) == 2:
    C = {'0': 0, '-1': -1, '2': 2, '-2': -2, '3': 3, '-3': -3, '4': 4, '1/2': mpf(1) / 2, '-1/2': -mpf(1) / 2,
         '1/3': mpf(1) / 3, '2/3': mpf(2) / 3, '3/2': mpf(3) / 2, 'e-1': e - 1, '1/e': 1 / e, '-e': -e, 'e^2': e ** 2,
         '1-e': 1 - e, 'ln2': log(2), '-ln2': -log(2), 'sqrt2': sqrt(2), 'pi': +pi, '-pi': -pi, 'pi/2': pi / 2,
         '-i*pi': -I * pi, 'i*pi': I * pi, '2*pi*i': 2 * pi * I, '-2*pi*i': -2 * pi * I, 'i*pi/2': I * pi / 2,
         '-i*pi/2': -I * pi / 2, 'i': I, '-i': -I, '2i': 2 * I, '-2i': -2 * I, '1+i': 1 + I, '1-i': 1 - I,
         'e-i*pi': e - I * pi, 'e+i*pi': e + I * pi, 'e-2*pi*i': e - 2 * pi * I, 'e+2*pi*i': e + 2 * pi * I,
         'i*pi/3': I * pi / 3, 'e^i': exp(I), 'e^-i': exp(-I)}
    T = {k: (mpc(v),) for k, v in C.items()}
else:
    px = PX_STD if sys.argv[2] == "std" else tuple(complex(t) for t in sys.argv[2].split())
    pz = [mpc(mpf(complex(p).real), mpf(complex(p).imag)) for p in px]
    F = {'x': lambda z: z, 'exp(x)': exp, '-x': lambda z: -z, '1/x': lambda z: 1 / z, 'x-1': lambda z: z - 1,
         '1-x': lambda z: 1 - z, 'x+1': lambda z: z + 1, 'x/2': lambda z: z / 2, '2x': lambda z: 2 * z,
         'x^2': lambda z: z * z, 'exp(-x)': lambda z: exp(-z), 'e-x': lambda z: e - z, 'x-e': lambda z: z - e,
         'i*x': lambda z: I * z, '-i*x': lambda z: -I * z,
         'Log x  (-pi,pi]': lambda z: logb(z, "P"), 'L(x)   [-pi,pi)': lambda z: logb(z, "L"),
         'T(x)   [0,2pi)': lambda z: logb(z, "T"), 'Tm(x)  (-2pi,0]': lambda z: logb(z, "Tm"),
         '-Log x': lambda z: -logb(z, "P"), '-L(x)': lambda z: -logb(z, "L"),
         '-T(x)': lambda z: -logb(z, "T"), '-Tm(x)': lambda z: -logb(z, "Tm"),
         'sqrt x (principal)': lambda z: exp(logb(z, "P") / 2), 'sqrt x (mirror)': lambda z: exp(logb(z, "L") / 2),
         'e-Log x': lambda z: e - logb(z, "P"), 'e-L(x)': lambda z: e - logb(z, "L"), 'e-T(x)': lambda z: e - logb(z, "T")}
    T = {k: tuple(mpc(f(z)) for z in pz) for k, f in F.items()}

Tf = {k: [complex(v) for v in tv] for k, tv in T.items()}
envs = [None] if len(sys.argv) == 2 else [{"x": z} for z in pz]
op = Op(BR, ext=EXT)
found, impostors, maxn, nlines = {}, {}, 0, 0
tol40, tol900 = mpf(10) ** -40, mpf(10) ** -900


def exact(code, tv):
    for env, t in zip(envs, tv):
        try:
            v = rpn_eval(code, op, env)
        except (Undefined, OverflowError):
            return False
        if isinstance(v, str) or abs(v - t) > tol900 * max(1, abs(t)):
            return False
    return True


for line in open(sys.argv[1]):
    c = line.rstrip('\n').split('\t')
    n = int(c[0])
    nlines += 1
    if n > maxn:
        maxn = n
    try:
        v0 = complex(float(c[2]), float(c[3]))
    except (ValueError, OverflowError):
        continue
    for name, tf in Tf.items():
        if name in found:
            continue
        if abs(v0 - tf[0]) > 1e-9 * max(1.0, abs(tf[0])):
            continue
        tv = T[name]
        vals = [mpc(mpf(c[2 + 2 * k]), mpf(c[3 + 2 * k])) for k in range(len(tv))]
        if all(abs(v - t) <= tol40 * max(1, abs(t)) for v, t in zip(vals, tv)):
            if exact(c[1], tv):
                found[name] = (n, c[1])
            else:
                impostors.setdefault(name, []).append((n, c[1]))
print('%s (branch %s%s): %d values, up to %d leaves (K <= %d)' % (
    os.path.basename(sys.argv[1]), BR, ", with the two infinities" if EXT else "", nlines, maxn, 2 * maxn - 1))
for name in T:
    imp = impostors.get(name, [])
    note = ("   [%d impostor(s), the first with K=%d: %s]" % (len(imp), 2 * imp[0][0] - 1, imp[0][1])) if imp else ""
    if name in found:
        n, code = found[name]
        print('  %-20s K=%2d  %s%s' % (name, 2 * n - 1, code, note))
    else:
        print('  %-20s none: K > %d%s' % (name, 2 * maxn - 1, note))
