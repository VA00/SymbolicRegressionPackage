# verify_rpn.py - independent high-precision check of EML RPN codes (mpmath).
# A code is a string over 1, x, y, E (E = eml, reverse Polish). Semantics: eml(a,b) = exp(a) - Log(b),
# principal Log, b != 0. Exactness on the cut is emulated: a part below 10^-(dps-20) of the value is set to 0.
#
# A code is evaluated at two precisions. A true identity agrees with the target to (almost) the working
# precision at both. An impostor (a value that differs from the target by a fixed tiny amount, e.g. because
# exp(-261) was added to a number of order 10) stops improving. Every node is also tested for absorption:
# one of exp(a), Log(b) smaller than the other by more than the working precision, which is how an impostor
# hides at any fixed precision.
#
# usage: python verify_rpn.py [--trace] NAME=CODE ...
#   --trace prints the value of every eml node (functions: at the first probe point)
# example: python verify_rpn.py --trace "-1/2=1111111EEE1EE11E1EEE11E1E1EEE1E"
# verdicts: EXACT (agrees at both precisions, no absorption, still not a proof), IMPOSTOR (closer than 1e-10
# but not equal), WRONG, UNDEFINED (Log 0), TOWER (outside the range of the arithmetic)
import sys
from collections import Counter
from mpmath import mp, mpf, mpc, exp, log, sqrt, pi, e, mpmathify, log10

PRECS = (150, 600)

XS = ['0.57721566490153286', '2.6854520010653064']   # standard search probes (as doubles)
YS = ['1.2824271291006226', '0.91596559417721901']
EXTRA = ['0.3183098861837907', '1.7724538509055159', '3.3598856662431776', '7.3890560989306495',
         '-0.4342944819032518', '-1.2020569031595942', '-2.5066282746310002', '-6.2831853071795862']


def settle(v, mag, snap):
    re, im = v.real, v.imag
    a = max(abs(re), abs(im))
    if a <= snap * mag:
        return mpc(0)
    if im != 0 and abs(im) <= snap * a:
        return mpc(re, 0)
    if re != 0 and abs(re) <= snap * a:
        return mpc(0, im)
    return v


def run(code, x=None, y=None, trace=None):
    """Evaluate RPN code. Returns (value or None, info dict). If trace is a list, appends one line per node."""
    snap = mpf(10) ** (-(mp.dps - 20))
    st = []
    info = {'neglog': 0, 'nonreal': 0, 'maxabs': mpf(0), 'minabs': None, 'maxim': mpf(0), 'absorbed': None}
    for c in code:
        if c == '1':
            st.append(mpc(1))
        elif c == 'x':
            st.append(mpc(x))
        elif c == 'y':
            st.append(mpc(y))
        else:
            b = st.pop()
            a = st.pop()
            if b == 0:
                if trace is not None:
                    trace.append('  eml(%s, 0): Log 0, undefined' % mp.nstr(a, 12))
                return None, info
            if b.imag == 0 and b.real < 0:
                info['neglog'] += 1
            ea, lb = exp(a), log(b)
            note = ''
            if ea != 0 and lb != 0:
                r = log10(abs(ea)) - log10(abs(lb))
                if abs(r) > 15:
                    note = '   <- %s is 10^%.0f times smaller than the other operand' % (
                        'exp(a)' if r < 0 else 'Log(b)', float(abs(r)))
                if abs(r) > mp.dps - 25 and (info['absorbed'] is None or abs(r) > abs(info['absorbed'])):
                    info['absorbed'] = r
            v = settle(ea - lb, max(abs(ea), abs(lb)), snap)
            if trace is not None:
                def show(z):
                    return mp.nstr(z.real, 14) if z.imag == 0 else mp.nstr(z, 14)
                trace.append('  eml(%s, %s) = %s%s' % (show(a), show(b), show(v), note))
            if v.imag != 0:
                info['nonreal'] += 1
            if v != 0:
                info['maxabs'] = max(info['maxabs'], abs(v))
                info['minabs'] = abs(v) if info['minabs'] is None else min(info['minabs'], abs(v))
            info['maxim'] = max(info['maxim'], abs(v.imag))
            st.append(v)
    assert len(st) == 1
    return st[0], info


TARGETS = {
    '1': lambda x, y: mpc(1), 'e': lambda x, y: mpc(e),
    '0': lambda x, y: mpc(0), '-1': lambda x, y: mpc(-1), '2': lambda x, y: mpc(2), '-2': lambda x, y: mpc(-2),
    '3': lambda x, y: mpc(3), '4': lambda x, y: mpc(4), '1/2': lambda x, y: mpc(mpf(1) / 2), '-1/2': lambda x, y: mpc(-mpf(1) / 2),
    '1/3': lambda x, y: mpc(mpf(1) / 3), '2/3': lambda x, y: mpc(mpf(2) / 3), '-2/3': lambda x, y: mpc(-mpf(2) / 3),
    'sqrt2': lambda x, y: mpc(sqrt(2)), 'phi': lambda x, y: mpc((1 + sqrt(5)) / 2),
    'i': lambda x, y: mpc(0, 1), '-i': lambda x, y: mpc(0, -1), 'pi': lambda x, y: mpc(pi), '-pi': lambda x, y: mpc(-pi),
    'i*pi': lambda x, y: mpc(0, pi), '-i*pi': lambda x, y: mpc(0, -pi), 'i*pi/2': lambda x, y: mpc(0, pi / 2),
    '-i*pi/2': lambda x, y: mpc(0, -pi / 2), 'pi/2': lambda x, y: mpc(pi / 2), '2*pi*i': lambda x, y: mpc(0, 2 * pi),
    'e-1': lambda x, y: mpc(e - 1), '1/e': lambda x, y: mpc(1 / e), 'ln2': lambda x, y: mpc(log(2)),
    '5': lambda x, y: mpc(5), '-3': lambda x, y: mpc(-3), '1/4': lambda x, y: mpc(mpf(1) / 4),
    '3/2': lambda x, y: mpc(mpf(3) / 2), '3/4': lambda x, y: mpc(mpf(3) / 4), '-1/3': lambda x, y: mpc(-mpf(1) / 3),
    'sqrt3': lambda x, y: mpc(sqrt(3)), '1/pi': lambda x, y: mpc(1 / pi), 'pi^2': lambda x, y: mpc(pi * pi),
    'e^pi': lambda x, y: mpc(exp(pi)), 'ln(pi)': lambda x, y: mpc(log(pi)), 'sqrt(pi)': lambda x, y: mpc(sqrt(pi)),
    '2i': lambda x, y: mpc(0, 2), '1+i': lambda x, y: mpc(1, 1),
    '-x': lambda x, y: -x, '1/x': lambda x, y: 1 / x, 'x^2': lambda x, y: x * x, 'sqrt(x)': lambda x, y: sqrt(x),
    'x/2': lambda x, y: x / 2, '2x': lambda x, y: 2 * x, 'x+1': lambda x, y: x + 1, 'x-1': lambda x, y: x - 1,
    '1-x': lambda x, y: 1 - x, 'exp(x)': lambda x, y: exp(x), 'ln(x)': lambda x, y: log(x), 'exp(-x)': lambda x, y: exp(-x),
    'e*x': lambda x, y: e * x, 'x/e': lambda x, y: x / e, 'x+e': lambda x, y: x + e, 'x-e': lambda x, y: x - e,
    'i*x': lambda x, y: mpc(0, 1) * x, 'x+i': lambda x, y: x + mpc(0, 1),
    'x+y': lambda x, y: x + y, 'x-y': lambda x, y: x - y, 'y-x': lambda x, y: y - x, 'x*y': lambda x, y: x * y,
    'x/y': lambda x, y: x / y, 'y/x': lambda x, y: y / x, 'x^y': lambda x, y: x ** y, 'y^x': lambda x, y: y ** x,
    'log_x(y)': lambda x, y: log(y) / log(x), 'log_y(x)': lambda x, y: log(x) / log(y), '(x+y)/2': lambda x, y: (x + y) / 2,
    'x^2+y^2': lambda x, y: x * x + y * y, 'hypot': lambda x, y: sqrt(x * x + y * y),
}


def judge(code, f, x=None, y=None):
    """Return ('exact' | 'impostor' | 'wrong' | 'undefined' | 'tower', note, info)."""
    errs = []
    info = None
    for p in PRECS:
        mp.dps = p
        xx = None if x is None else mpmathify(x)
        yy = None if y is None else mpmathify(y)
        try:
            v, info = run(code, xx, yy)
        except (OverflowError, ValueError, ZeroDivisionError) as ex:
            return 'tower', 'a value is outside the range of the arithmetic (%s)' % type(ex).__name__, info
        if v is None:
            return 'undefined', 'Log 0', info
        try:
            t = f(None if xx is None else mpc(xx), None if yy is None else mpc(yy))
        except Exception:
            return 'undefined', 'target undefined', info
        errs.append(abs(v - t) / max(1, abs(t)))
        if info['absorbed'] is not None:
            break
    ok = all(er < mpf(10) ** (-(p - 30)) for er, p in zip(errs, PRECS))
    mp.dps = 15
    if info['absorbed'] is not None:
        if errs[-1] < mpf(10) ** (-10):
            return 'impostor', 'a node absorbs an operand 10^%.0f times smaller, distance from target %s' % (
                float(abs(info['absorbed'])), mp.nstr(errs[-1], 3)), info
        return 'wrong', 'distance %s' % mp.nstr(errs[-1], 3), info
    if ok:
        return 'exact', 'agrees to %d and %d digits, no absorption' % (PRECS[0] - 30, PRECS[1] - 30), info
    if errs[-1] < mpf(10) ** (-10):
        return 'impostor', 'distance from target %s at every precision' % mp.nstr(errs[-1], 3), info
    return 'wrong', 'distance %s' % mp.nstr(errs[-1], 3), info


def print_trace(code, x=None, y=None):
    mp.dps = PRECS[0]
    lines = []
    try:
        run(code, None if x is None else mpmathify(x), None if y is None else mpmathify(y), lines)
    except (OverflowError, ValueError, ZeroDivisionError) as ex:
        lines.append('  stopped: a value is outside the range of the arithmetic (%s)' % type(ex).__name__)
    mp.dps = 15
    print('\n'.join(lines))


def main():
    args = sys.argv[1:]
    trace = '--trace' in args
    args = [a for a in args if a != '--trace']
    if not args:
        print('usage: python verify_rpn.py [--trace] NAME=CODE ...')
        raise SystemExit(2)
    for arg in args:
        name, code = arg.rsplit('=', 1)
        if name not in TARGETS:
            print('unknown target %s' % name)
            continue
        f = TARGETS[name]
        leaves = sum(1 for c in code if c != 'E')
        if 'x' not in code and 'y' not in code:
            verdict, note, info = judge(code, f)
            extra = ''
            if info and info['minabs'] is not None:
                mp.dps = 15
                extra = ', logs of negative reals %d, non-real nodes %d, |v| in [%s, %s]' % (
                    info['neglog'], info['nonreal'], mp.nstr(info['minabs'], 3), mp.nstr(info['maxabs'], 3))
            print(f'{name:9s} K={len(code):3d} leaves={leaves:2d}  {verdict.upper()}: {note}{extra}')
            if trace:
                print_trace(code)
        else:
            two = 'y' in code
            pts = list(zip(XS, YS)) + [(a, b) for a in EXTRA for b in (EXTRA if two else EXTRA[:1])]
            def sgn(p):
                return ('+' if p[0][0] != '-' else '-') + ((('+' if p[1][0] != '-' else '-')) if two else '')
            tally = {}
            for pt in pts:
                verdict, note, info = judge(code, f, pt[0], pt[1])
                tally.setdefault(verdict, Counter())[sgn(pt)] += 1
            s = ', '.join('%s %s' % (k, dict(v)) for k, v in tally.items())
            print(f'{name:9s} K={len(code):3d} leaves={leaves:2d}  by sign of ({"x,y" if two else "x"}), {len(pts)} points: {s}')
            if trace:
                print('  at x = %s%s:' % (XS[0], (', y = %s' % YS[0]) if two else ''))
                print_trace(code, XS[0], YS[0])


if __name__ == '__main__':
    main()
