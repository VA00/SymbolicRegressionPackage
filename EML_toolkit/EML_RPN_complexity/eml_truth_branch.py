#!/usr/bin/env python3
"""Brute-force ground-truth enumerator for EML terms (mpmath, very high precision).

Branch-configurable enumerator for EML terms (used for the 6-point Log z search of Table 12):
  --branch P|L|T|Tm|U|D|P1   the branch of the logarithm inside the operator (default P, the article's):
        P (-pi, pi]   L [-pi, pi)   T [0, 2pi)   Tm (-2pi, 0]   U [-pi/2, 3pi/2)   D (-3pi/2, pi/2]
        P1 (pi, 3pi]  (the next sheet: log 1 = 2 pi i).
        The position of b relative to the cut is decided by the signs of the snapped parts of b
        (exact zeros), not by comparing angles.
  --probes "x1 x2 ..."       with --vars 1: the values of x (Python complex numbers, e.g. "-0.577 0.3+0.7j").
With --inf: the extended reals. With --real --inf a
value may be -inf or +inf, with exp(-inf) = 0, exp(+inf) = +inf, ln 0 = -inf, ln(+inf) = +inf,
and inf - inf undefined. A finite value then has exactly one new way to arise: eml(-inf, b) =
-ln b for a finite b > 0. The first +inf is eml(1, 0) (5 leaves; 0 is the 4-leaf value
e - ln(e^e)), the first -inf is eml(1, +inf) (6 leaves). So --inf adds ONE left operand to
level 6: the term of -inf, whose exp is exactly 0. Nothing else changes.

    T ::= 1 | eml(T, T)          eml(a, b) = exp(a) - Log(b),  Log = principal branch

A term with n leaves is written in reverse Polish notation: `1` (and `x`, `y`
with --vars) for a leaf, `E` for eml.  Level n is the list of values of n-leaf
terms that are not values of terms with fewer leaves, each with the first term
that produced it, in the order

    for i = 1..n-1:  for a in level i:  for b in level n-i:  v = exp(a) - Log(b)

Exactness is emulated by snapping rounding noise to exact zeros (`snapped`,
`combine`), values are identified by a rounded key (`make_key`), and operands
whose exp or Log leaves [1e-290, 1e290] are not used (`exp_part`, `log_part`).
With --vars a value is the tuple of the values at two probe points.

A pair (a, b) is classified in this order (first match wins):
    tower   exp(a) is out of range at some probe
    log0    Log(b) is undefined at some probe (b = 0; with --real also b < 0)
    tower   Log(b) is out of range at some probe
    range   v is out of range at some probe
Otherwise v is a value; `zeros` counts those that are exactly 0 at probe 0, and
v is new if its key has not occurred in this or any earlier level.

The key is taken from the value rounded to KEY_BITS bits, so that a value such
as -1, computed as -1 + 1e-1600, gets the same key from either side of the power
of two.  --literal-key takes the binary exponent of the unrounded value instead;
that rule is not well defined at powers of two and creates duplicates.

stdout: n, K = 2n-1, pairs, log0, tower, range, zeros, new, cumulative, reals,
        seconds (exp/Log of the previous level + pair loop + dump of this one).
dump:   n, RPN code, then Re and Im at each probe, tab-separated.
stderr: with --verbose, per level: tower_and_log0 (pairs counted as tower whose
        b also has an undefined Log), timings, the number of values of the
        previous level without usable exp / Log, the number of components
        snapped by the exact test and of renormalised keys.
"""

import argparse
import math
import sys
import time
from multiprocessing import Pool

from mpmath import mp
from mpmath.libmp import fzero, mpf_sub

RANGE_LO, RANGE_HI = '1e-290', '1e290'      # allowed maxnorm of exp(a), Log(b) and v
EXP_GUARD = 700                             # |Re a| > 700: exp(a) is out of range anyway
PROBE_X = (0.57721566490153286, 2.6854520010653064)
PROBE_Y = (1.2824271291006226, 0.91596559417721901)
LOG0, TOWER = 0, 1                          # why a value cannot be a right operand
NO_TOP = -10**9                             # stands for the top bit position of an exact zero

stats = {'noise': 0, 'renorm': 0}           # diagnostics: components snapped by the exact test,
                                            # keys renormalised at a power of two


def top(raw):
    """Top bit position of a non-zero raw mpf (sign, man, exp, bc): |x| is in [2^(top-1), 2^top)."""
    return raw[2] + raw[3]


BRANCH = 'P'
PROBES = None


def setup(dps, real_only=False, literal_key=False, branch='P'):
    """Set the precision and the derived constants; run in the main process and in every worker."""
    global PREC, SNAP, LO, HI, REAL_ONLY, LITERAL_KEY, KEY_BITS, KEY_ONE, SNAP_SAFE, SAFE_LO, SAFE_HI, BRANCH
    BRANCH = branch
    mp.dps = dps
    PREC = mp.prec
    SNAP = mp.power(10, -mp.mpf(dps) / 2)
    LO, HI = mp.mpf(RANGE_LO), mp.mpf(RANGE_HI)
    REAL_ONLY = real_only
    LITERAL_KEY = literal_key
    KEY_BITS = math.floor(0.45 * dps * math.log2(10))
    KEY_ONE = 1 << KEY_BITS
    # Shortcuts for the pair loop in terms of top bit positions (see `combine`).
    SNAP_SAFE = top(SNAP._mpf_) + 2
    SAFE_LO = top(LO._mpf_) + 1
    SAFE_HI = top(HI._mpf_) - 1


def snapped(z, scale):
    """Components of z with |component| <= SNAP*scale replaced by exact zeros."""
    thr = SNAP * scale
    re = z.real if abs(z.real) > thr else mp.zero
    im = z.imag if abs(z.imag) > thr else mp.zero
    return re, im


def in_range(re, im):
    """maxnorm(z) in [1e-290, 1e290]."""
    return LO <= max(abs(re), abs(im)) <= HI


def exp_part(a):
    """Snapped exp(a) as raw (re, im), or None if a cannot be used as a left operand."""
    # Out of range without calling exp (which would produce a huge exponent).
    if a.real > EXP_GUARD or a.real < -EXP_GUARD:
        return None
    # Components below SNAP*|e| are noise: exp of a number with imaginary part k*pi (as
    # produced by Log of a negative real) becomes exactly real, and exactly imaginary
    # for an imaginary part (k + 1/2)*pi.
    e = mp.exp(a)
    re, im = snapped(e, abs(e))
    if not in_range(re, im):
        return None
    return re._mpf_, im._mpf_


def log_part(b):
    """Snapped Log(b) as raw (re, im), or LOG0 / TOWER if b cannot be used as a right operand."""
    if b.real == 0 and b.imag == 0:
        return LOG0
    if REAL_ONLY and not (b.imag == 0 and b.real > 0):
        return LOG0
    # Principal branch: mpmath has no signed zero, so an exactly real negative b gets
    # Im Log(b) = +pi and an exactly real positive b gets an exactly real Log(b).
    # Components below SNAP*max(|l|, 1) are noise: Log(1) = 0 and ln|b| = 0 for |b| = 1.
    l = mp.log(b)
    re, im = snapped(l, max(abs(l), 1))
    if BRANCH != 'P':
        im = branch_im(b, im)
    if (re != 0 or im != 0) and not in_range(re, im):
        return TOWER
    return re._mpf_, im._mpf_


def branch_im(b, im):
    """Imaginary part of log_I(b) from that of the principal Log(b), im in (-pi, pi] (exactly 0 for b > 0).

    b has exact zeros where a part vanishes, so the signs of its parts tell on which side of a cut it is.
    """
    br, bi = b.real, b.imag
    twopi = 2 * mp.pi
    if BRANCH == 'L':                       # [-pi, pi): the negative real axis gets -pi
        return -mp.pi if (bi == 0 and br < 0) else im
    if BRANCH == 'T':                       # [0, 2pi): the lower half-plane is raised
        return im + twopi if bi < 0 else im
    if BRANCH == 'Tm':                      # (-2pi, 0]: the upper half-plane and the negative axis are lowered
        if bi > 0:
            return im - twopi
        return -mp.pi if (bi == 0 and br < 0) else im
    if BRANCH == 'U':                       # [-pi/2, 3pi/2): the open third quadrant is raised
        return im + twopi if (br < 0 and bi < 0) else im
    if BRANCH == 'D':                       # (-3pi/2, pi/2]: the open second quadrant and the negative axis are lowered
        if br < 0 and bi > 0:
            return im - twopi
        return -mp.pi if (bi == 0 and br < 0) else im
    if BRANCH == 'P1':                      # (pi, 3pi]
        return im + twopi
    raise ValueError(BRANCH)


def explog_chunk(values):
    """Worker task: exp and Log parts of a list of values (tuples over probes of raw (re, im))."""
    out = []
    for value in values:
        zs = [mp.make_mpc(v) for v in value]
        out.append((tuple(exp_part(z) for z in zs), tuple(log_part(z) for z in zs)))
    return out


def explog(pool, values, procs):
    """exp and Log parts of all values, in order, computed by the worker pool."""
    if pool is None or len(values) < 4 * procs:
        return explog_chunk(values)
    size = min(250, -(-len(values) // (4 * procs)))
    chunks = (values[k:k + size] for k in range(0, len(values), size))
    out = []
    for part in pool.imap(explog_chunk, chunks):
        out.extend(part)
    return out


def is_noise(c, e, l):
    """Exact snapping test |c| <= SNAP*max(|e|, |l|) for a component c of v = e - l."""
    mag = max(mp.hypot(mp.make_mpf(e[0]), mp.make_mpf(e[1])),
              mp.hypot(mp.make_mpf(l[0]), mp.make_mpf(l[1])))
    return abs(mp.make_mpf(c)) <= SNAP * mag


def binexp(vr, vi):
    """Binary exponent ex of maxnorm(v), v != 0: maxnorm(v) is in [2^(ex-1), 2^ex)."""
    tr = top(vr) if vr[1] else NO_TOP
    ti = top(vi) if vi[1] else NO_TOP
    return tr if tr > ti else ti


def scaled(man, shift):
    """round(man * 2^shift) for an integer man >= 0 (ties upwards)."""
    if shift >= 0:
        return int(man << shift)
    return int(((man >> (-shift - 1)) + 1) >> 1)


def make_key(vr, vi, ex):
    """Key of v != 0: (ex, round(Re v * 2^(KEY_BITS-ex)), round(Im v * 2^(KEY_BITS-ex)))."""
    shift = KEY_BITS - ex
    kr = scaled(vr[1], vr[2] + shift)
    ki = scaled(vi[1], vi[2] + shift)
    if (kr == KEY_ONE or ki == KEY_ONE) and not LITERAL_KEY:
        # maxnorm(v) rounds up to the power of two 2^ex (e.g. -1 computed as -1 + 1e-1600).
        # A value at or just above 2^ex has exponent ex + 1, so use that one: otherwise
        # 2^ex(1 - eps) and 2^ex(1 + eps) would get different keys.
        stats['renorm'] += 1
        ex += 1
        kr = scaled(vr[1], vr[2] + shift - 1)
        ki = scaled(vi[1], vi[2] + shift - 1)
    return (ex, -kr if vr[0] else kr, -ki if vi[0] else ki)


def combine(e, l):
    """v = e - l at one probe: (vr, vi, key), key = 0 for the value 0; None if v is out of range.

    e and l are (re, im, t) with raw mpf components and t the top bit position of the
    larger component (NO_TOP for l = 0).
    """
    er, ei, te = e
    lr, li, tl = l
    vr = mpf_sub(er, lr, PREC, 'n')
    vi = mpf_sub(ei, li, PREC, 'n')
    # Snapping: a component c with |c| <= SNAP*max(|e|, |l|) is rounding noise and becomes
    # an exact zero.  max(|e|, |l|) < 2^(t+1) with t = max(te, tl) and SNAP < 2^top(SNAP),
    # so a component with top(c) >= t + SNAP_SAFE is certainly above the threshold; the
    # exact test is needed only after an (almost) total cancellation.
    safe = (te if te > tl else tl) + SNAP_SAFE
    if vr[1] and top(vr) < safe and is_noise(vr, e, l):
        stats['noise'] += 1
        vr = fzero
    if vi[1] and top(vi) < safe and is_noise(vi, e, l):
        stats['noise'] += 1
        vi = fzero
    if not vr[1] and not vi[1]:
        return vr, vi, 0
    # Range: maxnorm(v) is in [2^(ex-1), 2^ex), which settles all but the borderline exponents.
    ex = binexp(vr, vi)
    if not SAFE_LO <= ex <= SAFE_HI and not in_range(mp.make_mpf(vr), mp.make_mpf(vi)):
        return None
    return vr, vi, make_key(vr, vi, ex)


def build_level(n, left, right, seen):
    """Pair loop of level n: the new (code, value) list and the pair counters."""
    new = []
    pairs = log0 = tower = out_of_range = zeros = both = 0
    for i in range(1, n):
        usable, n_log0, n_tower = right[n - i]
        n_right = len(usable) + n_log0 + n_tower
        for code_a, ea in left[i]:
            pairs += n_right
            if ea is None:
                tower += n_right
                both += n_log0
                continue
            log0 += n_log0
            tower += n_tower
            for code_b, lb in usable:
                value, key = [], []
                for e, l in zip(ea, lb):
                    v = combine(e, l)
                    if v is None:
                        break
                    value.append(v[:2])
                    key.append(v[2])
                if v is None:
                    out_of_range += 1
                    continue
                if key[0] == 0:
                    zeros += 1
                key = tuple(key)
                if key not in seen:
                    seen.add(key)
                    new.append((code_a + code_b + 'E', tuple(value)))
    return new, dict(pairs=pairs, log0=log0, tower=tower, range=out_of_range, zeros=zeros,
                     tower_and_log0=both)


def leaves(nvars, seen):
    """Level 1: the leaves 1, x, y with their values at the probe points."""
    px = PROBES if (PROBES and nvars == 1) else PROBE_X
    level = [('1', (1.0,) * (len(px) if nvars else 1))]
    if nvars >= 1:
        level.append(('x', px))
    if nvars >= 2:
        level.append(('y', PROBE_Y))
    new = []
    for code, probes in level:
        value = tuple((mp.mpf(complex(p).real)._mpf_, mp.mpf(complex(p).imag)._mpf_) for p in probes)
        key = tuple(make_key(vr, vi, binexp(vr, vi)) for vr, vi in value)
        if key not in seen:
            seen.add(key)
            new.append((code, value))
    return new, dict(pairs=0, log0=0, tower=0, range=0, zeros=0, tower_and_log0=0)


def operands(new, parts):
    """Left and right operand tables of a level from the exp and Log parts of its values."""
    left, usable = [], []
    n_log0 = n_tower = 0
    for (code, _), (exps, logs) in zip(new, parts):
        if None in exps:
            left.append((code, None))
        else:
            left.append((code, tuple((re, im, binexp(re, im)) for re, im in exps)))
        if LOG0 in logs:
            n_log0 += 1
        elif TOWER in logs:
            n_tower += 1
        else:
            usable.append((code, tuple((re, im, binexp(re, im)) for re, im in logs)))
    return left, (usable, n_log0, n_tower)


INF = False


def enumerate_levels(maxn, nvars=0, pool=None, procs=1):
    """Generate (n, new, info) for n = 1..maxn.

    new is the list of (code, value) of level n in stored order, value being a tuple over
    probes of raw mpf pairs (re, im); info holds the pair counters and diagnostics.
    """
    left, right, seen = {}, {}, set()
    zero_code = None
    for n in range(1, maxn + 1):
        t0 = time.time()
        if n == 1:
            new, info = leaves(nvars, seen)
        else:
            parts = explog(pool, [value for _, value in new], procs)
            left[n - 1], right[n - 1] = operands(new, parts)
            if INF:
                for code, value in new:
                    if zero_code is None and all(not vr[1] and not vi[1] for vr, vi in value):
                        zero_code = code
                if n - 1 == 6:
                    if zero_code is None or (len(zero_code) + 1) // 2 != 4:
                        raise SystemExit('--inf: the value 0 was expected at 4 leaves')
                    minf = '1' + '1' + zero_code + 'E' + 'E'          # eml(1, eml(1, 0))
                    nprobe = len(new[0][1])
                    left[6].append((minf, tuple((fzero, fzero, NO_TOP) for _ in range(nprobe))))
            t1 = time.time()
            new, info = build_level(n, left, right, seen)
            info.update(explog_seconds=t1 - t0, pairloop_seconds=time.time() - t1,
                        prev_no_exp=sum(ea is None for _, ea in left[n - 1]),
                        prev_log0=right[n - 1][1], prev_logtower=right[n - 1][2])
        info.update(stats)
        stats['noise'] = stats['renorm'] = 0
        yield n, new, info


def number(raw, digits):
    """Decimal string of a raw mpf; exactly `0` for an exact zero."""
    return mp.nstr(mp.make_mpf(raw), digits) if raw[1] else '0'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--maxn', type=int, default=10, help='largest number of leaves')
    ap.add_argument('--dps', type=int, default=1600, help='working precision in decimal digits')
    ap.add_argument('--real', action='store_true', help='real-only variant: Log of positive reals only')
    ap.add_argument('--vars', type=int, default=0, choices=(0, 1, 2), help='number of variables')
    ap.add_argument('--dump', help='write all stored values to this file')
    ap.add_argument('--digits', type=int, default=50, help='significant digits in the dump')
    ap.add_argument('--procs', type=int, default=12, help='worker processes for exp/Log')
    ap.add_argument('--literal-key', action='store_true',
                    help='no renormalisation of keys at powers of two (see make_key)')
    ap.add_argument('--verbose', action='store_true', help='diagnostics on stderr')
    ap.add_argument('--inf', action='store_true', help='one more left operand, -inf, at 6 leaves: with --real the extended '
                    'reals; without, C u {inf-, inf+} of Appendix A (21 Nov 2026: EML(inf-, w) = -Log w is the only way '
                    'back to a finite value, and every inf- subterm can be replaced by the shortest one)')
    ap.add_argument('--branch', default='P', choices=('P', 'L', 'T', 'Tm', 'U', 'D', 'P1'),
                    help='branch of the logarithm inside the operator (see the top of the file)')
    ap.add_argument('--probes', help='with --vars 1: values of x, Python complex numbers separated by blanks')
    args = ap.parse_args()
    global PROBES
    if args.probes:
        PROBES = tuple(complex(t) for t in args.probes.split())
    global INF
    INF = args.inf

    setup(args.dps, args.real, args.literal_key, args.branch)
    pool = None
    if args.procs > 1:
        pool = Pool(args.procs, initializer=setup, initargs=(args.dps, args.real, args.literal_key, args.branch))
    dump = open(args.dump, 'w') if args.dump else None

    print('#  n   K        pairs       log0      tower      range      zeros'
          '        new cumulative      reals   seconds', flush=True)
    total = 0
    t0 = time.time()
    for n, new, info in enumerate_levels(args.maxn, args.vars, pool, args.procs):
        total += len(new)
        reals = sum(all(not vi[1] for _, vi in value) for _, value in new)
        if dump:
            for code, value in new:
                cols = [number(c, args.digits) for v in value for c in v]
                dump.write('%d\t%s\t%s\n' % (n, code, '\t'.join(cols)))
            dump.flush()
        print('%4d %3d %12d %10d %10d %10d %10d %10d %10d %10d %9.2f' % (
            n, 2 * n - 1, info['pairs'], info['log0'], info['tower'], info['range'],
            info['zeros'], len(new), total, reals, time.time() - t0), flush=True)
        if args.verbose:
            print('n=%d ' % n + ' '.join(
                '%s=%.2f' % (k, v) if isinstance(v, float) else '%s=%d' % (k, v)
                for k, v in info.items() if k not in ('pairs', 'log0', 'tower', 'range', 'zeros')),
                file=sys.stderr, flush=True)
        t0 = time.time()
    if dump:
        dump.close()
    if pool:
        pool.close()
        pool.join()


if __name__ == '__main__':
    main()
