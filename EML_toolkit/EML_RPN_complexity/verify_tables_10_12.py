#!/usr/bin/env python3
"""Verify all explicit EML expressions of Tables 10, 11, and 12 in tables_10_12_terms.tsv.

Checks performed:
  1. Valid RPN syntax and exact length K for every explicit term.
  2. High-precision numerical evaluation via sem4.py (128 and 256 digits) in the declared
     semantics (R, Rinf, C, Cinf) across the full domain test grid (up to 59 points per row).
  3. Exact agreement of hand-built strict-real terms with build_real.py.
  4. Exact agreement of compiler terms ('c') with ../EML_compiler/eml_compiler_v4.py.
  5. Exact agreement of Lean-derived terms ('L', plus the two large Theorem 1 trees
     K = 556,645 and K = 1,396,101) with ../EML_lean_proofs/.
  6. Consistency with all search lower bounds K_min reported in Tables 10-12.

Usage:
  python verify_tables_10_12.py            # run all checks
  python verify_tables_10_12.py --latex    # also print LaTeX tabulars for Tables 10-12
"""
import argparse
import csv
import glob
import importlib.util
import os
import sys

from mpmath import mp, mpf, mpc, e, pi, sqrt, log, exp, inf, isinf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem4
import build_real

sem4.AMAX = mpf(10) ** 7

# ---- target values (principal branches)
TV = {
    '1': 1, '0': 0, '-1': -1, '2': 2, '-2': -2, '3': 3, '-3': -3, '4': 4, '5': 5,
    '1/2': '1/2', '-1/2': '-1/2', '1/3': '1/3', '-1/3': '-1/3', '2/3': '2/3', '-2/3': '-2/3',
    '3/2': '3/2', '3/4': '3/4', '1/4': '1/4',
}


def tval(name):
    mp.dps = max(mp.dps, 30)
    if name in TV:
        v = TV[name]
        return mpf(v) if isinstance(v, int) else mpf(v.split('/')[0]) / mpf(v.split('/')[1])
    return {
        'e': lambda: +e, 'e-1': lambda: e - 1, '1/e': lambda: 1 / e, 'ln2': lambda: log(2),
        'sqrt2': lambda: sqrt(2), 'sqrt3': lambda: sqrt(3), 'phi': lambda: (1 + sqrt(5)) / 2,
        'pi': lambda: +pi, '-pi': lambda: -pi, 'pi/2': lambda: pi / 2, 'pi^2': lambda: pi ** 2,
        '1/pi': lambda: 1 / pi, 'e^pi': lambda: exp(pi), 'ln(pi)': lambda: log(pi),
        'sqrt(pi)': lambda: sqrt(pi), '-i*pi': lambda: mpc(0, -pi), 'i*pi': lambda: mpc(0, pi),
        '2*pi*i': lambda: mpc(0, 2 * pi), '-i*pi/2': lambda: mpc(0, -pi / 2),
        'i*pi/2': lambda: mpc(0, pi / 2), 'i': lambda: mpc(0, 1), '-i': lambda: mpc(0, -1),
        '2i': lambda: mpc(0, 2), '1+i': lambda: mpc(1, 1),
    }[name]()


def pw(x, y):
    return mpc(0) if x == 0 else exp(y * log(x))


FV = {
    'x': lambda x, y: x, 'id(x)': lambda x, y: x, 'exp(x)': lambda x, y: exp(x), 'ln(x)': lambda x, y: log(x),
    'x-1': lambda x, y: x - 1, '1-x': lambda x, y: 1 - x, '-x': lambda x, y: -x, '1/x': lambda x, y: 1 / x,
    'x^2': lambda x, y: x * x, '2x': lambda x, y: 2 * x, 'x+1': lambda x, y: x + 1,
    'exp(-x)': lambda x, y: exp(-x), 'x/2': lambda x, y: x / 2, 'sqrt(x)': lambda x, y: sqrt(x),
    'x-y': lambda x, y: x - y, 'x*y': lambda x, y: x * y, 'x/y': lambda x, y: x / y,
    'x+y': lambda x, y: x + y, 'x^y': pw, 'log_x(y)': lambda x, y: log(y) / log(x),
    '(x+y)/2': lambda x, y: (x + y) / 2, 'x^2+y^2': lambda x, y: x * x + y * y,
}

# ---- domain test grids (matching Tables 11 and 12)
PX = ('0.57721566490153286', '2.6854520010653064')
PY = ('1.2824271291006226', '0.91596559417721901')
XP = ['0.125', PX[0], '1', '2', PX[1], '7']
XN = ['-0.125', '-1', '-2', '-' + PX[1], '-7']
XC = [(0.6, 0.8), (-1.3, 0.4), (-1.3, -0.4), (0, 2), (0, -0.5), (3, -2), (0.5, 4), (-1, -5)]
UPOOL_R = XP + ['0'] + XN
UPOOL_C = UPOOL_R + XC
BXP = [(PX[0], PY[0]), (PX[1], PY[1]), ('1', '0.375'), ('2', '3'), ('0.125', '7'), (PX[1], PY[0])]
BXR = ['-1.5', '-0.25', '0', PX[0], '2']
BYR = ['-0.7', '0', PY[1], '3']
BXC = ['-2', '0', (0.6, 0.8), (-1.3, -0.4), PY[0], (0.5, 4)]
BYC = ['-0.7', '0', (0.5, -1.1), (-1.3, 0.4), '2', (-1, -5)]
BPOOL_R = BXP + [(a, b) for a in BXR for b in BYR]
BPOOL_C = BPOOL_R + [(a, b) for a in BXC for b in BYC]


def num(t):
    return mpc(*[mpf(str(u)) for u in t]) if isinstance(t, tuple) else mpc(mpf(t))


def dedup(pts):
    out = []
    for q in pts:
        if q not in out:
            out.append(q)
    return out


def domain_points(kind, domain):
    if kind == 'const':
        return [(None, None)]
    is_cplx = ('z' in domain) or ('w' in domain)
    if kind == 'unary':
        pool = dedup([num(t) for t in (UPOOL_C if is_cplx else UPOOL_R)])
        preds = {
            'x in R': lambda z: z.imag == 0,
            'x > 0': lambda z: z.imag == 0 and z.real > 0,
            'x >= 0': lambda z: z.imag == 0 and z.real >= 0,
            'x != 0': lambda z: z.imag == 0 and z != 0,
            'z in C': lambda z: True,
            'z != 0': lambda z: z != 0,
        }
        return [(z, None) for z in pool if preds[domain](z)]
    pool = dedup([(num(a), num(b)) for a, b in (BPOOL_C if is_cplx else BPOOL_R)])
    preds = {
        'x,y in R': lambda x, y: x.imag == 0 and y.imag == 0,
        'y != 0': lambda x, y: x.imag == 0 and y.imag == 0 and y != 0,
        'x > 0': lambda x, y: x.imag == 0 and y.imag == 0 and x.real > 0,
        'x > 0 or x = 0 < y': lambda x, y: x.imag == 0 and y.imag == 0 and (x.real > 0 or (x == 0 and y.real > 0)),
        'x > 0, x != 1, y > 0': lambda x, y: x.imag == 0 and y.imag == 0 and x.real > 0 and x != 1 and y.real > 0,
        'z,w in C': lambda x, y: True,
        'w != 0': lambda x, y: y != 0,
        'z != 0 or Re w > 0': lambda x, y: x != 0 or y.real > 0,
        'z != 0,1; w != 0': lambda x, y: x != 0 and x != 1 and y != 0,
    }
    return [q for q in pool if preds[domain](*q)]


def check_rpn_syntax(code, kind):
    allowed = {'const': set('1E'), 'unary': set('1xE'), 'binary': set('1xyE')}[kind]
    if not set(code).issubset(allowed):
        return False
    depth = 0
    for ch in code:
        if ch == 'E':
            if depth < 2:
                return False
            depth -= 1
        else:
            depth += 1
    return depth == 1


def load_compiler():
    comp_path = os.path.normpath(os.path.join(HERE, '..', 'EML_compiler', 'eml_compiler_v4.py'))
    if not os.path.exists(comp_path):
        return None
    spec = importlib.util.spec_from_file_location('emlc', comp_path)
    emlc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(emlc)
    return emlc


def wl_to_rpn(s):
    out = []
    i = 0
    while i < len(s):
        if s.startswith('EML[', i):
            i += 4
            continue
        ch = s[i]
        if ch in '1xy':
            out.append(ch)
        elif ch == ']':
            out.append('E')
        elif ch in ', ':
            pass
        else:
            raise ValueError('unexpected char %r in compiler output' % ch)
        i += 1
    return ''.join(out)


WL_MAP = {
    '1-x': '1-x', '-x': '-x', '2x': '2*x', 'x+1': 'x+1', '(x+y)/2': '(x+y)/2',
}


def load_lean_witnesses():
    tools_dir = os.path.normpath(os.path.join(HERE, '..', 'EML_lean_proofs', 'witness_tests', 'tools'))
    lean_dir = os.path.normpath(os.path.join(HERE, '..', 'EML_lean_proofs', 'EML'))
    if not os.path.isdir(tools_dir) or not os.path.isdir(lean_dir):
        return None
    sys.path.insert(0, tools_dir)
    import terms as lean_terms
    st = lean_terms.Store()
    df = lean_terms.Defs(st)
    for fn in sorted(glob.glob(os.path.join(lean_dir, '*.lean'))):
        lean_terms.load(df, lean_terms.lean_defs(open(fn, encoding='utf-8').read()))
    for fn in sorted(glob.glob(os.path.join(lean_dir, 'Complex', '*.lean'))):
        lean_terms.load(df, lean_terms.lean_defs(open(fn, encoding='utf-8').read()))

    x, y = lean_terms.Store.X, lean_terms.Store.Y
    h = df.value('H', [df.value('N', [x])])
    out_k = {
        'LEAN:Thm1:Wsqrt(x)': st.K(df.value('Wsqrt', [x])),
        'LEAN:Thm1:Wsub(Wpow(Wadd(x,H(N(x))),y),H(N(x)))': st.K(
            df.value('Wsub', [df.value('Wpow', [df.value('Wadd', [x, h]), y]), h])
        ),
    }
    idxs = {
        'x-y': df.value('Wsub1a', [x, y]),
        'x+y': df.value('Wadd1a', [x, y]),
        'x^y': df.value('Wpow1a', [x, y]),
        'log_x(y)': df.value('Wlog1a', [x, y]),
        'x^2+y^2': df.value('Wadd1a', [df.value('Wsqr1a', [x]), df.value('Wsqr1a', [y])]),
    }
    rev = {v: k for k, v in st.key.items()}

    def to_rpn(idx):
        if idx < 4:
            return st.names[idx]
        a, b = rev[idx]
        return to_rpn(a) + to_rpn(b) + 'E'

    out_rpn = {name: to_rpn(idx) for name, idx in idxs.items()}
    return out_k, out_rpn


# ---- published search lower bounds K_min for Tables 10, 11, 12
# Each entry is (K_min, mark) where mark is '', 'dag', 'ddag', or 'star'
T10_REAL = [
    '1', 'e', 'e-1', '0', '-1', '2', '1/e', 'ln2', '-2', '3', '1/2', '-1/2', '-3', '1/3', '2/3', '-2/3',
    '4', '3/2', '-1/3', '5', '3/4', '1/4', 'sqrt2', 'sqrt3', 'phi', 'pi', '-pi', 'pi/2', 'pi^2', '1/pi',
    'e^pi', 'ln(pi)', 'sqrt(pi)',
]
T10_CPLX = ['-i*pi', '2*pi*i', 'i*pi', '-i*pi/2', '-i', 'i*pi/2', 'i', '1+i', '2i']
T10_HIDDEN = {'e-1', '1/e', '-3', '-2/3', '4', '3/2', '-1/3', '5', '3/4', '1/4', '1+i'}
NO_REAL_SCHANUEL = {'pi', '-pi', 'pi/2', 'pi^2', '1/pi', 'e^pi', 'ln(pi)', 'sqrt(pi)'}
OPEN_CONST = {'sqrt3', 'phi', 'pi', '-pi', 'pi/2', 'pi^2', '1/pi', 'e^pi', 'ln(pi)', 'sqrt(pi)', '1+i', '2i'}

T11_LOWER = {
    ('x', 'x in R'):                 {'R': (-1, ''), 'Rinf': (-1, ''), 'C': (-1, ''), 'Cinf': (-1, '')},
    ('id(x)', 'x in R'):             {'R': (7, ''), 'Rinf': (7, ''), 'C': (7, ''), 'Cinf': (7, '')},
    ('exp(x)', 'x in R'):            {'R': (1, ''), 'Rinf': (1, ''), 'C': (1, ''), 'Cinf': (1, '')},
    ('ln(x)', 'x > 0'):              {'R': (5, ''), 'Rinf': (5, ''), 'C': (5, ''), 'Cinf': (5, '')},
    ('x-1', 'x in R'):               {'R': (17, ''), 'Rinf': (17, ''), 'C': (9, ''), 'Cinf': (9, '')},
    ('1-x', 'x in R'):               {'R': (9, ''), 'Rinf': (9, ''), 'C': (9, ''), 'Cinf': (9, '')},
    ('-x', 'x in R'):                {'R': (15, ''), 'Rinf': (13, ''), 'C': (15, ''), 'Cinf': (11, 'star')},
    ('1/x', 'x != 0'):               {'R': (57, ''), 'Rinf': (57, ''), 'C': (15, ''), 'Cinf': (11, 'star')},
    ('x^2', 'x in R'):               {'R': (57, ''), 'Rinf': (57, ''), 'C': (15, ''), 'Cinf': (11, 'star')},
    ('2x', 'x in R'):                {'R': (17, ''), 'Rinf': (17, ''), 'C': (17, ''), 'Cinf': (11, 'star')},
    ('x+1', 'x in R'):               {'R': (17, ''), 'Rinf': (17, ''), 'C': (17, ''), 'Cinf': (11, 'star')},
    ('exp(-x)', 'x in R'):           {'R': (17, ''), 'Rinf': (15, ''), 'C': (17, ''), 'Cinf': (11, 'star')},
    ('x/2', 'x in R'):               {'R': (57, ''), 'Rinf': (57, ''), 'C': (29, 'ddag'), 'Cinf': (11, 'star')},
    ('sqrt(x)', 'x > 0'):            {'R': (47, ''), 'Rinf': (47, ''), 'C': (35, 'ddag'), 'Cinf': (11, 'star')},
    ('sqrt(x)', 'x >= 0'):           {'R': None, 'Rinf': (47, ''), 'C': (35, 'ddag'), 'Cinf': (11, 'star')},
    ('x-y', 'x,y in R'):             {'R': (17, ''), 'Rinf': (17, ''), 'C': (9, ''), 'Cinf': (9, '')},
    ('x*y', 'x,y in R'):             {'R': (49, ''), 'Rinf': (49, ''), 'C': (15, ''), 'Cinf': (11, 'star')},
    ('x/y', 'y != 0'):               {'R': (49, ''), 'Rinf': (49, ''), 'C': (15, ''), 'Cinf': (11, 'star')},
    ('x+y', 'x,y in R'):             {'R': (17, ''), 'Rinf': (17, ''), 'C': (17, ''), 'Cinf': (11, 'star')},
    ('x^y', 'x > 0'):                {'R': (43, ''), 'Rinf': (43, ''), 'C': (23, 'ddag'), 'Cinf': (11, 'star')},
    ('x^y', 'x > 0 or x = 0 < y'):   {'R': None, 'Rinf': (43, ''), 'C': (23, 'ddag'), 'Cinf': (11, 'star')},
    ('log_x(y)', 'x > 0, x != 1, y > 0'): {'R': (35, ''), 'Rinf': (35, ''), 'C': (27, 'ddag'), 'Cinf': (11, 'star')},
    ('(x+y)/2', 'x,y in R'):         {'R': (49, ''), 'Rinf': (49, ''), 'C': (33, 'ddag'), 'Cinf': (11, 'star')},
    ('x^2+y^2', 'x,y in R'):         {'R': (49, ''), 'Rinf': (49, ''), 'C': (33, 'ddag'), 'Cinf': (11, 'star')},
}

T12_LOWER = {
    ('x', 'z in C'):                 {'C': (-1, ''), 'Cinf': (-1, '')},
    ('id(x)', 'z in C'):             {'C': None, 'Cinf': (7, '')},
    ('exp(x)', 'z in C'):            {'C': (1, ''), 'Cinf': (1, '')},
    ('ln(x)', 'z != 0'):             {'C': (17, ''), 'Cinf': (17, '')},
    ('x-1', 'z in C'):               {'C': None, 'Cinf': (9, '')},
    ('1-x', 'z in C'):               {'C': None, 'Cinf': (9, 'star')},
    ('-x', 'z in C'):                {'C': None, 'Cinf': (11, 'star')},
    ('1/x', 'z != 0'):               {'C': (15, ''), 'Cinf': (11, 'star')},
    ('x^2', 'z in C'):               {'C': None, 'Cinf': (11, 'star')},
    ('2x', 'z in C'):                {'C': None, 'Cinf': (11, 'star')},
    ('x+1', 'z in C'):               {'C': None, 'Cinf': (11, 'star')},
    ('exp(-x)', 'z in C'):           {'C': (17, ''), 'Cinf': (11, 'star')},
    ('x/2', 'z in C'):               {'C': None, 'Cinf': (11, 'star')},
    ('sqrt(x)', 'z in C'):           {'C': None, 'Cinf': (11, 'star')},
    ('x-y', 'z,w in C'):             {'C': None, 'Cinf': (9, 'star')},
    ('x*y', 'z,w in C'):             {'C': None, 'Cinf': (11, 'star')},
    ('x/y', 'w != 0'):               {'C': None, 'Cinf': (11, 'star')},
    ('x+y', 'z,w in C'):             {'C': None, 'Cinf': (11, 'star')},
    ('x^y', 'z != 0 or Re w > 0'):   {'C': None, 'Cinf': (11, 'star')},
    ('log_x(y)', 'z != 0,1; w != 0'): {'C': (27, 'ddag'), 'Cinf': (11, 'star')},
    ('(x+y)/2', 'z,w in C'):         {'C': None, 'Cinf': (11, 'star')},
    ('x^2+y^2', 'z,w in C'):         {'C': None, 'Cinf': (11, 'star')},
}


def t10_lower(name, sem, K):
    if name in ('-inf', '+inf', 'inf_-', 'inf_+'):
        return (K - 2, '')
    if name in OPEN_CONST:
        if sem == 'R':
            return (65, '')
        if sem == 'Rinf':
            return (63, '')
        if sem == 'C':
            return (65, 'dag')
        return (61, 'dag')
    # Exact optimal constants: unrestricted searches reached K <= 57 (C) and K <= 55 (Cinf),
    # so K = 59 (C) and K = 57 (Cinf) are optimal among all terms; larger K rest on clean searches.
    if sem == 'C' and K - 2 > 57:
        return (K - 2, 'dag')
    if sem == 'Cinf' and K - 2 > 55:
        return (K - 2, 'dag')
    return (K - 2, '')


MARK_TEX = {'': '', 'dag': r'$^{\dagger}$', 'ddag': r'$^{\ddagger}$', 'star': r'$^{*}$'}


def fmt_int(k):
    s = str(k)
    if k >= 10000:
        parts = []
        while s:
            parts.append(s[-3:])
            s = s[:-3]
        return r'\,'.join(reversed(parts))
    return s


def fmt_cell(lo, up, schanuel=False, open_cell=False, single_bar=True):
    bar = '|' if single_bar else ''
    if lo is None and up is None:
        return r'\multicolumn{2}{c%s}{---}' % bar
    if up is not None and lo is not None and lo[0] + 2 == up[0] and (lo[1] in ('', 'star') or up[1] == 's'):
        m = '' if lo[1] == 'star' else MARK_TEX[lo[1]]
        return r'\multicolumn{2}{c%s}{%d%s}' % (bar, up[0], m)
    lo_s = '%d%s' % (lo[0], MARK_TEX[lo[1]])
    if schanuel:
        hi_s = r'$+\infty^{\S}$'
    elif open_cell:
        hi_s = r'\emph{open}'
    else:
        if up[0] >= 10000:
            hi_s = r'$%s^{\mathrm{%s}}$' % (fmt_int(up[0]), up[1])
        else:
            hi_s = r'%d$^{\mathrm{%s}}$' % (up[0], up[1])
    return '%s & %s' % (lo_s, hi_s)


def print_latex(entries):
    t10_tex = {
        '1': '$1$', 'e': '$e$', 'e-1': '$e-1$', '0': '$0$', '-1': '$-1$', '2': '$2$', '1/e': '$1/e$',
        'ln2': r'$\ln 2$', '-2': '$-2$', '3': '$3$', '1/2': '$1/2$', '-1/2': '$-1/2$', '-3': '$-3$',
        '1/3': '$1/3$', '2/3': '$2/3$', '-2/3': '$-2/3$', '4': '$4$', '3/2': '$3/2$', '-1/3': '$-1/3$',
        '5': '$5$', '3/4': '$3/4$', '1/4': '$1/4$', 'sqrt2': r'$\sqrt{2}$', 'sqrt3': r'$\sqrt{3}$',
        'phi': r'$\phi$', 'pi': r'$\pi$', '-pi': r'$-\pi$', 'pi/2': r'$\pi/2$', 'pi^2': r'$\pi^{2}$',
        '1/pi': r'$1/\pi$', 'e^pi': r'$e^{\pi}$', 'ln(pi)': r'$\ln\pi$', 'sqrt(pi)': r'$\sqrt{\pi}$',
        '-i*pi': r'$-i\pi$', '2*pi*i': r'$2\pi i$', 'i*pi': r'$i\pi$', '-i*pi/2': r'$-i\pi/2$',
        '-i': '$-i$', 'i*pi/2': r'$i\pi/2$', 'i': '$i$', '1+i': '$1+i$', '2i': '$2i$',
        '-inf': r'$-\infty$', '+inf': r'$+\infty$', 'inf_-': r'$\infty_{-}$', 'inf_+': r'$\infty_{+}$',
    }
    print('% === Table 10 (tbl:leaf_count) ===')
    for group in (T10_REAL, T10_CPLX, ['-inf', '+inf', 'inf_-', 'inf_+']):
        if group is not T10_REAL:
            print(r'      \midrule')
        for name in group:
            cs = []
            for idx, sem in enumerate(('R', 'Rinf', 'C', 'Cinf')):
                up = entries.get(('const', name, 'const', sem))
                if up is None and name in NO_REAL_SCHANUEL and sem in ('R', 'Rinf'):
                    lo = t10_lower(name, sem, None)
                    cs.append(fmt_cell(lo, None, schanuel=True, single_bar=(idx < 3)))
                elif up is None:
                    cs.append(fmt_cell(None, None, single_bar=(idx < 3)))
                else:
                    lo = t10_lower(name, sem, up[0])
                    cs.append(fmt_cell(lo, up, single_bar=(idx < 3)))
            prefix = '%' if name in T10_HIDDEN else ''
            print('      %s%s & %s \\\\' % (prefix, t10_tex[name], ' & '.join(cs)))

    t11_labels = [
        (('x', 'x in R'), '$x$'),
        (('id(x)', 'x in R'), r'$\operatorname{id}(x)$'),
        (('exp(x)', 'x in R'), '$e^{x}$'),
        (('ln(x)', 'x > 0'), r'$\ln x$, $x>0$'),
        (('x-1', 'x in R'), '$x-1$'),
        (('1-x', 'x in R'), '$1-x$'),
        (('-x', 'x in R'), '$-x$'),
        (('1/x', 'x != 0'), r'$1/x$, $x\neq0$'),
        (('x^2', 'x in R'), '$x^{2}$'),
        (('2x', 'x in R'), '$2x$'),
        (('x+1', 'x in R'), '$x+1$'),
        (('exp(-x)', 'x in R'), '$e^{-x}$'),
        (('x/2', 'x in R'), '$x/2$'),
        (('sqrt(x)', 'x > 0'), r'$\sqrt{x}$, $x>0$'),
        (('sqrt(x)', 'x >= 0'), r'$\sqrt{x}$, $x\ge0$'),
        (('x-y', 'x,y in R'), '$x-y$'),
        (('x*y', 'x,y in R'), r'$x\times y$'),
        (('x/y', 'y != 0'), r'$x/y$, $y\neq0$'),
        (('x+y', 'x,y in R'), '$x+y$'),
        (('x^y', 'x > 0'), '$x^{y}$, $x>0$'),
        (('x^y', 'x > 0 or x = 0 < y'), r'$x^{y}$, $x>0\text{ or }x=0<y$'),
        (('log_x(y)', 'x > 0, x != 1, y > 0'), r'$\log_{x}y$, $x>0,\ x\neq1,\ y>0$'),
        (('(x+y)/2', 'x,y in R'), '$(x+y)/2$'),
        (('x^2+y^2', 'x,y in R'), '$x^{2}+y^{2}$'),
    ]
    print('\n% === Table 11 (tbl:leaf_count_fun) ===')
    for (name, dom), label in t11_labels:
        kind = 'binary' if 'y' in name else 'unary'
        cs = []
        for idx, sem in enumerate(('R', 'Rinf', 'C', 'Cinf')):
            lo = T11_LOWER[(name, dom)][sem]
            up = entries.get((kind, name, dom, sem))
            is_open = (lo is not None and up is None)
            cs.append(fmt_cell(lo, up, open_cell=is_open, single_bar=(idx < 3)))
        print('      %s & %s \\\\' % (label, ' & '.join(cs)))

    t12_labels = [
        (('x', 'z in C'), '$z$'),
        (('id(x)', 'z in C'), r'$\operatorname{id}(z)$'),
        (('exp(x)', 'z in C'), '$e^{z}$'),
        (('ln(x)', 'z != 0'), r'$\Log z$, $z\neq0$'),
        (('x-1', 'z in C'), '$z-1$'),
        (('1-x', 'z in C'), '$1-z$'),
        (('-x', 'z in C'), '$-z$'),
        (('1/x', 'z != 0'), r'$1/z$, $z\neq0$'),
        (('x^2', 'z in C'), '$z^{2}$'),
        (('2x', 'z in C'), '$2z$'),
        (('x+1', 'z in C'), '$z+1$'),
        (('exp(-x)', 'z in C'), '$e^{-z}$'),
        (('x/2', 'z in C'), '$z/2$'),
        (('sqrt(x)', 'z in C'), r'$\sqrt{z}$'),
        (('x-y', 'z,w in C'), '$z-w$'),
        (('x*y', 'z,w in C'), r'$z\times w$'),
        (('x/y', 'w != 0'), r'$z/w$, $w\neq0$'),
        (('x+y', 'z,w in C'), '$z+w$'),
        (('x^y', 'z != 0 or Re w > 0'), r'$z^{w}$, $z\neq0\text{ or }\re w>0$'),
        (('log_x(y)', 'z != 0,1; w != 0'), r'$\log_{z}w$, $z\neq0,1;\ w\neq0$'),
        (('(x+y)/2', 'z,w in C'), '$(z+w)/2$'),
        (('x^2+y^2', 'z,w in C'), '$z^{2}+w^{2}$'),
    ]
    print('\n% === Table 12 (tbl:leaf_count_fun_complex) ===')
    for (name, dom), label in t12_labels:
        kind = 'binary' if 'y' in name else 'unary'
        cs = []
        for idx, sem in enumerate(('C', 'Cinf')):
            lo = T12_LOWER[(name, dom)][sem]
            up = entries.get((kind, name, dom, sem))
            is_open = (lo is not None and up is None)
            cs.append(fmt_cell(lo, up, open_cell=is_open, single_bar=(idx < 1)))
        print('      %s & %s \\\\' % (label, ' & '.join(cs)))


def main():
    ap = argparse.ArgumentParser(description='Verify all explicit EML expressions of Tables 10-12.')
    ap.add_argument('--fast', action='store_true', help='use (64, 128) digits instead of (128, 256)')
    ap.add_argument('--latex', action='store_true', help='print LaTeX tabular rows for Tables 10-12')
    args = ap.parse_args()
    dps_list = (64, 128) if args.fast else (128, 256)

    tsv_path = os.path.join(HERE, 'tables_10_12_terms.tsv')
    rows = list(csv.DictReader(open(tsv_path, encoding='utf-8'), delimiter='\t'))
    print('Loaded %d finite cells from tables_10_12_terms.tsv' % len(rows))

    real_terms = build_real.build()
    emlc = load_compiler()
    lean_info = load_lean_witnesses()

    entries = {}
    num_checked = 0
    lean_ref_checked = 0
    comp_checked = 0
    real_checked = 0
    lean_1a_checked = 0
    failures = []

    for r in rows:
        tbl, kind, name, dom, sem = r['table'], r['kind'], r['name'], r['domain'], r['sem']
        K, src, code = int(r['K']), r['source'], r['rpn']
        entries[(kind, name, dom, sem)] = (K, src, code)

        # Lower-bound consistency check
        if tbl in ('table10', 'table10_extra'):
            lo = t10_lower(name, sem, K)
        elif tbl == 'table11':
            lo = T11_LOWER[(name, dom)][sem]
        else:
            lo = T12_LOWER[(name, dom)][sem]
        if lo is None or K <= lo[0]:
            failures.append(('LOWER_BOUND', tbl, name, dom, sem, K, lo))

        # Large Lean-referenced trees (K = 556,645 and K = 1,396,101)
        if code.startswith('LEAN:'):
            if lean_info is None:
                failures.append(('LEAN_MISSING', tbl, name, dom, sem, code))
            else:
                got_k = lean_info[0].get(code)
                if got_k != K:
                    failures.append(('LEAN_K_MISMATCH', tbl, name, dom, sem, K, got_k))
                else:
                    lean_ref_checked += 1
            continue

        # Explicit RPN syntax & length check
        if len(code) != K or not check_rpn_syntax(code, kind):
            failures.append(('SYNTAX', tbl, name, dom, sem, K, len(code)))
            continue

        # Numerical verification in sem4
        if name in ('-inf', '+inf', 'inf_-', 'inf_+'):
            want = -inf if name in ('-inf', 'inf_-') else inf
            got = sem4.value(code, sem, dps=dps_list[0])
            ok = (got is not None and isinf(got.real) and got.real == want)
        else:
            pts = domain_points(kind, dom)
            tgt = (lambda xx, yy: tval(name)) if kind == 'const' else FV[name]
            ok = all(sem4.agrees(code, tgt, sem, x, y, dps_list=dps_list) for x, y in pts)
        if not ok:
            failures.append(('NUMERICAL', tbl, name, dom, sem, K))
        else:
            num_checked += 1

        # Cross-check build_real.py
        if tbl == 'table11' and sem == 'R' and src == 'h' and name in real_terms:
            if code != real_terms[name]:
                failures.append(('BUILD_REAL_MISMATCH', name))
            else:
                real_checked += 1

        # Cross-check EML compiler
        if src == 'c' and emlc is not None:
            comp_rpn = wl_to_rpn(str(emlc.eml_compile_from_string(WL_MAP[name])))
            if code != comp_rpn:
                failures.append(('COMPILER_MISMATCH', name, len(code), len(comp_rpn)))
            else:
                comp_checked += 1

        # Cross-check Lean Theorem 1a RPN terms
        if src == 'L' and lean_info is not None:
            lean_rpn = lean_info[1].get(name)
            if code != lean_rpn:
                failures.append(('LEAN_1A_MISMATCH', name, len(code), len(lean_rpn) if lean_rpn else None))
            else:
                lean_1a_checked += 1

    print('Numerical checks (sem4, dps=%s): %d explicit RPN terms passed' % (dps_list, num_checked))
    print('Cross-checks: build_real=%d/10, compiler=%d/5, Lean Thm1a RPN=%d/6, Lean Thm1 large trees=%d/2' % (
        real_checked, comp_checked, lean_1a_checked, lean_ref_checked))
    print('Failures: %d' % len(failures))
    for f in failures:
        print('  FAIL:', f)

    if args.latex:
        print()
        print_latex(entries)

    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
