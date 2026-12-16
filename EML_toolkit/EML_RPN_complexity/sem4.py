# sem4.py - evaluate an EML term (reverse Polish: leaves 1, x, y; E = eml) in the four semantics of the article
# using mpmath at high precision:
#   'R'     real values only: ln of a positive number only                                  (Eq. 4b)
#   'Rinf'  extended reals: -inf, +inf with ln 0 = -inf, ln(+inf) = +inf, exp(-inf) = 0,
#           exp(+inf) = +inf, inf - inf undefined                                           (Eq. 4c)
#   'C'     complex values, principal Log, Log 0 undefined                                  (Eq. 4)
#   'Cinf'  C u {inf-, inf+} of Appendix A: exp(inf-) = 0, exp(inf+) = inf+, Log 0 = inf-,
#           Log(inf-) = Log(inf+) = inf+, EML(z, w) by Table A.1 (inf+ - inf+ undefined)    (Eq. 4a)
#
# Infinities are represented by mpf('-inf') / mpf('+inf') on the real axis (inf- / inf+ in Cinf).
# A component smaller than 10^-(dps/2) of the operands it is the difference of is snapped to exact 0
# so that exact zeros and points on branch cuts are handled consistently.
# Returns None when the term is undefined or exceeds the exponential-tower guard (|Re a| > AMAX).
from mpmath import mp, mpf, mpc, exp, log, inf, isinf

AMAX = mpf(10) ** 5
SEMS = ('R', 'Rinf', 'C', 'Cinf')
# A valid term in the first semantics is also valid in the second with the same value.
INCLUDED = {('R', 'Rinf'), ('R', 'C'), ('R', 'Cinf'), ('Rinf', 'Cinf'), ('C', 'Cinf')}


def _isinf(v):
    return isinf(v.real)


def value(code, sem='C', x=None, y=None, dps=128):
    mp.dps = dps
    snap = mpf(10) ** (-dps // 2)
    st = []
    for ch in code:
        if ch == '1':
            st.append(mpc(1))
            continue
        if ch == 'x':
            st.append(mpc(x))
            continue
        if ch == 'y':
            st.append(mpc(y))
            continue
        if ch != 'E':
            raise ValueError('bad symbol %r' % ch)
        b = st.pop()
        a = st.pop()
        if not _isinf(a) and abs(a.real) > AMAX:
            return None
        if sem in ('C', 'Cinf'):
            ai, bi = _isinf(a), _isinf(b)
            if sem == 'C':
                if ai or bi or b == 0:
                    return None
            else:
                # Table A.1
                if bi:                                   # w = inf-, inf+
                    if ai and a.real > 0:
                        return None                      # inf+ - inf+
                    st.append(mpc(-inf))
                    continue
                if ai and a.real > 0:                    # z = inf+, w finite (also 0)
                    st.append(mpc(inf))
                    continue
                if b == 0:                               # z finite or inf-, w = 0
                    st.append(mpc(inf))
                    continue
                if ai:                                   # z = inf-, w in C*
                    lb = log(b)
                    st.append(mpc(-lb.real if lb.real != 0 else 0, -lb.imag if lb.imag != 0 else 0))
                    continue
            ea, lb = exp(a), log(b)
        else:
            if a.imag != 0 or b.imag != 0:
                return None
            ar, br = a.real, b.real
            if sem == 'R':
                if isinf(ar) or isinf(br) or br <= 0:
                    return None
                ea, lb = exp(ar), log(br)
            else:
                if br < 0:
                    return None                          # includes b = -inf
                ea = mpf(0) if ar == -inf else (inf if ar == inf else exp(ar))
                lb = -inf if br == 0 else (inf if br == inf else log(br))
                if isinf(ea) and isinf(lb) and lb > 0:
                    return None                          # inf - inf
                if isinf(ea) or isinf(lb):
                    st.append(mpc(ea - lb))
                    continue
            ea, lb = mpc(ea), mpc(lb)
        v = ea - lb
        m = max(abs(ea), abs(lb))
        re = v.real if abs(v.real) > snap * m else mpf(0)
        im = v.imag if abs(v.imag) > snap * m else mpf(0)
        st.append(mpc(re, im))
    assert len(st) == 1
    return st[0]


def agrees(code, target, sem, x=None, y=None, dps_list=(128, 256)):
    """Return True if the term is defined and equals target at every precision in dps_list."""
    for dps in dps_list:
        v = value(code, sem, x, y, dps)
        if v is None or _isinf(v):
            return False
        t = mpc(target(x, y) if callable(target) else target)
        if abs(v - t) > mpf(10) ** (-(dps - 30)) * max(1, abs(t)):
            return False
    return True


if __name__ == '__main__':
    # Self-test of Table A.1 and all four semantics of the article
    Z = '111E1EE'                     # 0 = eml(1, eml(eml(1, 1), 1)), K = 7
    P = '1' + Z + 'E'                 # eml(1, 0) = +inf (Rinf), inf+ (Cinf), K = 9
    M = '1' + P + 'E'                 # eml(1, +inf) = -inf / inf-, K = 11
    NEG = '1' + '11E1E1E' + 'E'       # eml(1, exp(exp(e))) = e - e^e < 0
    def Lg(t): return '11' + t + 'E1EE'
    cases = [  # (code, sem, expected) where None = undefined
        (Z, 'R', 0), (P, 'R', None), (P, 'C', None), (P, 'Rinf', inf), (P, 'Cinf', inf), (M, 'Rinf', -inf), (M, 'Cinf', -inf),
        (M + '11E' + 'E', 'Rinf', -1), (M + '11E' + 'E', 'Cinf', -1),            # eml(-inf, e) = -1
        (P + '11E' + 'E', 'Cinf', inf),                                           # EML(inf+, e) = inf+
        (P + Z + 'E', 'Cinf', inf),                                               # EML(inf+, 0) = inf+
        (P + P + 'E', 'Cinf', None), (P + M + 'E', 'Cinf', None),                 # EML(inf+, inf+-) undefined
        (P + P + 'E', 'Rinf', None),                                              # inf - inf
        ('1' + M + 'E', 'Cinf', -inf), (M + P + 'E', 'Cinf', -inf),               # EML(z, inf-) = inf-, EML(inf-, inf+) = inf-
        (M + Z + 'E', 'Cinf', inf),                                               # EML(inf-, 0) = inf+
        (Lg(M), 'Cinf', inf), (Lg(M), 'Rinf', None),                              # Log(inf-) = inf+, ln(-inf) undefined
        (M + NEG + 'E', 'Cinf', None), (M + NEG + 'E', 'Rinf', None),             # value filled below
        (NEG, 'R', None), (Lg(NEG), 'C', None), (Lg(NEG), 'R', None),
    ]
    mp.dps = 120
    neg = mp.e - exp(mp.e)
    cases[-5] = (M + NEG + 'E', 'Cinf', -log(mpc(neg)))                          # EML(inf-, w) = -Log w, w < 0
    cases[-3] = (NEG, 'R', neg)
    cases[-2] = (Lg(NEG), 'C', mp.conj(log(mpc(neg))))     # K = 7 term of ln gives ln|t| - i pi for t < 0
    bad = 0
    for code, sem, want in cases:
        got = value(code, sem)
        if want is None:
            ok = got is None
        else:
            w = mpc(want)
            ok = got is not None and (got == w if isinf(w.real) else abs(got - w) < mpf(10) ** -100)
        if not ok:
            bad += 1
            print('FAIL', code, sem, got, want)
    print('sem4 self-test: %d cases, %d failures' % (len(cases), bad))
    if bad:
        raise SystemExit(1)
