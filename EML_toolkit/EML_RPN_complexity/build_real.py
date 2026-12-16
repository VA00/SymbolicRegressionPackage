# build_real.py - short EML terms over the strict reals (every right operand positive) valid on the whole
# natural real domain, constructed from B(t) = ln(e^t - t) (Appendix B of the article, e^t - t >= 1).
#
# Run:  python build_real.py [--write FILE]
# Evaluates each term with mpmath (60, 140, 400 digits) in strict real semantics on a grid. Points where an
# argument of exp exceeds 1e8 are reported as "tower" (verified algebraically only).
import argparse
from mpmath import mp, mpf, exp, log

AMAX = mpf(10) ** 8


def eml(a, b): return a + b + 'E'
def EXP(t): return t + '1E'                      # e^t
def LN(t): return '11' + t + 'E1EE'              # ln t, t > 0: eml(1, eml(eml(1, t), 1))
def F(t, v): return eml(t, EXP(v))               # e^t - v
ZERO = '111E1EE'                                 # 0 = ln 1
def G(t): return eml(t, EXP(t))                  # g(t) = e^t - t >= 1
def B(t): return LN(G(t))                        # ln(e^t - t) >= 0, e^B(t) = g(t), t = e^t - e^B(t)
TWO = '111111EEE1EE11EE1EE'                      # 2 over R, K = 19
LN_E_MINUS_LN2 = LN(eml('1', TWO))               # ln(e - ln 2)


def minus_const(t):                              # t - ln 2 = (e - ln 2) - (e - t), e - t = eml(1, e^t)
    return eml(LN_E_MINUS_LN2, EXP(eml('1', EXP(t))))


def sum_with_log(t, gz, ut=None):
    """t + ln z for a term gz = z > 0: e^t - (g(t) - ln z) = eml(t, exp(eml(B(t), z)))."""
    return eml(t, EXP(eml(ut if ut else B(t), gz)))


def build():
    T = {}
    x, y = 'x', 'y'
    ux, uy, gx, gy = B(x), B(y), G(x), G(y)
    # 2u for u = B(t): u + u = e^u - (e^u - 2u), e^u - 2u = (g - u) - ln g = eml(ln(eml(u, g)), g)
    def two_u(u, g): return eml(u, EXP(eml(LN(eml(u, g)), g)))

    # x^2 = g^2 - e^x W, W = e^x - 2x = g - x > 0 (minimum 2 - 2 ln 2)
    W = F(ux, x)
    T['x^2'] = eml(two_u(ux, gx), EXP(EXP(sum_with_log(x, W, ux))))

    # x/2 = e^(x - ln 2) - e^(u - ln 2)
    u_minus = eml(LN_E_MINUS_LN2, EXP(eml('1', gx)))          # u - ln 2 = (e - ln 2) - (e - u)
    T['x/2'] = eml(minus_const(x), EXP(EXP(u_minus)))

    # x y = [e^(x+y) + g_x g_y] - [e^x g_y + e^y g_x] (Lemma B.2, regrouped)
    xpy = eml(x, EXP(eml(ux, EXP(y))))                         # x + y, K = 19
    uxuy = eml(ux, EXP(eml(LN(eml(ux, gx)), gy)))              # u_x + u_y
    def one_minus(t): return eml(ZERO, EXP(t))                 # 1 - t
    PQ1 = eml(xpy, EXP(one_minus(EXP(uxuy))))                  # e^(x+y) + g_x g_y - 1 > 0
    x_uy = eml(x, EXP(eml(ux, gy)))                            # x + u_y
    y_ux = eml(y, EXP(eml(uy, gx)))                            # y + u_x
    B1 = eml(x_uy, EXP(one_minus(EXP(y_ux))))                  # e^x g_y + e^y g_x - 1
    T['x*y'] = eml(LN(PQ1), EXP(B1))

    # (x + y)/2: x/2 with x + y in place of x
    t = xpy
    gt = G(t)
    T['(x+y)/2'] = eml(minus_const(t), EXP(EXP(eml(LN_E_MINUS_LN2, EXP(eml('1', gt))))))

    # x^2 + y^2 = [g_x^2 + g_y^2] - [e^x W_x + e^y W_y]
    Wy = F(uy, y)
    A1 = eml(two_u(ux, gx), EXP(one_minus(EXP(two_u(uy, gy)))))
    B2 = eml(sum_with_log(x, W, ux), EXP(one_minus(EXP(sum_with_log(y, Wy, uy)))))
    T['x^2+y^2'] = eml(LN(A1), EXP(B2))

    # 1/x, x != 0: 1/x = e^(x - ln x^2) - e^(u - ln x^2)
    X2 = T['x^2']
    M = eml(ZERO, X2)                                          # 1 - ln x^2
    def minus_lq_plus1(t, ut): return eml(t, EXP(eml(ut, EXP(M))))
    def minus_one(t): return eml(LN(eml('1', EXP('1'))), EXP(eml('1', EXP(t))))
    a1 = minus_one(minus_lq_plus1(x, ux))
    a2 = minus_one(eml(ux, EXP(eml(LN(eml(ux, gx)), EXP(M)))))
    T['1/x'] = eml(a1, EXP(EXP(a2)))

    # x/y, y != 0: x y / y^2 = (P + Q) - (R1 + R2)
    def sub(form, **kw): return ''.join(kw.get(ch, ch) for ch in form)
    Y2 = sub(X2, x='y')
    mLq = minus_one(eml(ZERO, Y2))                              # -ln y^2
    q = EXP(mLq)                                                # 1/y^2 > 0
    def less_lq(t): return eml(t, EXP(eml(B(t), q)))            # t - ln y^2 = t + ln q
    def neg(t): return minus_one(one_minus(t))                  # -t = (1 - t) - 1
    def possum(lnp, Q): return eml(lnp, EXP(neg(Q)))            # e^lnp + Q
    PQ = possum(less_lq(xpy), EXP(less_lq(uxuy)))
    RR = possum(less_lq(x_uy), EXP(less_lq(y_ux)))
    T['x/y'] = eml(LN(PQ), EXP(RR))

    # Positive arguments, composed from the terms above
    LX, LY = LN('x'), LN('y')
    T['sqrt(x)'] = EXP(sub(T['x/2'], x=LX))                     # exp(ln x / 2), x > 0
    c1, c2 = EXP(sub(T['x*y'], x='y', y=LX)), EXP(sub(T['x*y'], x=LX, y='y'))
    T['x^y'] = min(c1, c2, key=len)                             # exp(y ln x), x > 0
    T['log_x(y)'] = sub(T['x/y'], x=LY, y=LX)                   # ln y / ln x, x > 0, x != 1, y > 0
    return T


TARGET = {
    'x^2': lambda x, y: x * x, 'x/2': lambda x, y: x / 2, 'x*y': lambda x, y: x * y, '(x+y)/2': lambda x, y: (x + y) / 2,
    'x^2+y^2': lambda x, y: x * x + y * y, '1/x': lambda x, y: 1 / x, 'x/y': lambda x, y: x / y,
    'sqrt(x)': lambda x, y: mp.sqrt(x), 'x^y': lambda x, y: exp(y * log(x)), 'log_x(y)': lambda x, y: log(y) / log(x),
}
DOM = {
    '1/x': lambda x, y: x != 0,
    'x/y': lambda x, y: y != 0,
    'sqrt(x)': lambda x, y: x > 0,
    'x^y': lambda x, y: x > 0,
    'log_x(y)': lambda x, y: x > 0 and x != 1 and y > 0,
}


def ev(code, x, y, dps):
    mp.dps = dps
    st = []
    for ch in code:
        if ch == '1':
            st.append(mpf(1))
            continue
        if ch == 'x':
            st.append(mpf(x))
            continue
        if ch == 'y':
            st.append(mpf(y))
            continue
        b = st.pop()
        a = st.pop()
        if b <= 0:
            return ('undef', None)
        if abs(a) > AMAX:
            return ('tower', None)
        st.append(exp(a) - log(b))
    assert len(st) == 1
    return ('ok', st[0])


def verdict(code, name, x, y):
    for dps in (60, 140, 400):
        s, v = ev(code, x, y, dps)
        if s != 'ok':
            return s
        t = TARGET[name](mpf(x), mpf(y) if y is not None else None)
        if abs(v - t) <= mpf(10) ** (-(dps // 3)) * max(1, abs(t)):
            return 'ok'
    return 'wrong'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Construct and test hand-built strict-real EML terms of Table 11.')
    ap.add_argument('--write', help='optional path to write "name K rpn" lines')
    args = ap.parse_args()

    T = build()
    assert ev(TWO, 0, 0, 60)[0] == 'ok' and abs(ev(TWO, 0, 0, 60)[1] - 2) < mpf(10) ** -50
    assert abs(ev(ZERO, 0, 0, 60)[1]) < mpf(10) ** -50
    xs = [mpf(k) / 8 + mpf('0.0137') for k in range(-320, 321)] + [
        mpf(v) for v in ('0', '1', '-1', '2', '-2', '0.5', '-0.5', '1e-6', '-1e-6', '7', '-7', '-400', '-4e5')]
    ys = [mpf(v) for v in ('-30', '-7', '-2.6854520010653064', '-1', '-0.7', '-1e-6', '0', '1e-6',
                           '0.91596559417721901', '1', '1.2824271291006226', '2', '3', '5.5')]
    any_bad = False
    for name, code in T.items():
        assert code.count('1') + code.count('x') + code.count('y') == code.count('E') + 1
        cnt = {}
        bad = []
        if 'y' not in name:
            pts = [(a, None) for a in xs + [mpf(v) for v in ('0.125', '0.001', '1e-9', '30', '1e4', '1e9')]]
        else:
            pts = [(a, b) for a in xs[::8] + xs[-13:] + [mpf(v) for v in ('0.125', '0.001', '30', '1e4')]
                   for b in ys + [mpf('0.125'), mpf('7'), mpf('1e-3')]]
        for a, b in pts:
            if name in DOM and not DOM[name](a, b):
                continue
            v = verdict(code, name, a, b)
            cnt[v] = cnt.get(v, 0) + 1
            if v in ('undef', 'wrong'):
                any_bad = True
                if len(bad) < 4:
                    bad.append((mp.nstr(a, 8), None if b is None else mp.nstr(b, 8), v))
        print('%-8s K=%4d  %s%s' % (
            name, len(code),
            ' '.join('%s %d' % kv for kv in sorted(cnt.items())),
            ('  FIRST FAILURES ' + str(bad)) if bad else ''))
    if args.write:
        with open(args.write, 'w', encoding='utf-8') as f:
            for name, code in T.items():
                f.write('%s %d %s\n' % (name, len(code), code))
    if any_bad:
        raise SystemExit(1)
