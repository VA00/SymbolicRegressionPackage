"""Bounds for short EML trees. Arithmetic on boxes uses directed MPFR endpoints."""
from functools import lru_cache
from itertools import product
from math import comb
import gmpy2 as g

import os

g.get_context().precision = int(os.environ.get("EML_MPFR_BITS","192"))
down = g.context(g.get_context(), round=g.RoundDown, trap_invalid=True)
up = g.context(g.get_context(), round=g.RoundUp, trap_invalid=True)

def point(x):
    a = g.mpfr(x)
    return a,a

def neg(x):
    return -x[1],-x[0]

def sub(x,y):
    with down: a = x[0]-y[1]
    with up: b = x[1]-y[0]
    return a,b

def mul(x,y):
    if x == O or y == O: return O
    with down: a = min(i*j for i in x for j in y)
    with up: b = max(i*j for i in x for j in y)
    return a,b

def inc(f,x):
    with down: a = f(x[0])
    with up: b = f(x[1])
    return a,b

def overlaps(x,y):
    return x[0] <= y[1] and x[1] >= y[0]

def modulus(x):
    return (0 if overlaps(x,O) else min(map(abs,x))),max(map(abs,x))

def trig(f,x):
    # Both functions are 1-Lipschitz.
    if x[1]-x[0] >= 2 or abs(x[0]) > 100000000: return -ONE[0],ONE[0]
    with up: radius = x[1]-x[0]
    return sub(inc(f,(x[0],x[0])),(-radius,radius))

O,ONE = point(0),point(1)
with down: pi0 = g.const_pi()
with up: pi1 = g.const_pi()
PI = pi0,pi1
# Object identity tags exact +/- pi from Log of a negative real only.
NEG_PI = neg(PI)
e = inc(g.exp,ONE)
Z,U = (O,O),(ONE,O)
P,M,ANY = "plus","minus","unknown"

def exponential(z):
    x,y = z
    r = inc(g.exp,x)
    if y == O: return r,O
    if y is NEG_PI: return neg(r),O
    return mul(r,trig(g.cos,y)),mul(r,trig(g.sin,y))

def logarithm(z):
    x,y = z
    if y == O:
        if x[0] > 0: return inc(g.log,x),O
        if x[1] < 0: return inc(g.log,neg(x)),PI
    u,v = modulus(x),modulus(y)
    with down: a = g.log(g.hypot(u[0],v[0]))
    with up: b = g.log(g.hypot(u[1],v[1]))
    if x[0] <= 0 and overlaps(y,O):
        return (a,b),(-pi1,pi1)
    # No cut or origin. The angle attains its extrema at corners.
    with down: lo = min(g.atan2(j,i) for i in x for j in y)
    with up: hi = max(g.atan2(j,i) for i in x for j in y)
    return (a,b),(lo,hi)

def op(s,t,strict):
    if s is None or t is None: return None
    if ANY in (s,t): return ANY
    if t in (P,M): return None if s == P else M
    if t == Z: return None if strict else P
    if s == P: return P
    if not strict and overlaps(t[0],O) and overlaps(t[1],O): return ANY
    try:
        p = Z if s == M else exponential(s)
        q = logarithm(t)
        return sub(p[0],q[0]), NEG_PI if p[1]==O and q[1] is PI else sub(p[1],q[1])
    except g.InvalidOperationError:
        return ANY

@lru_cache(None)
def trees(n):
    if n == 1: return ("1",)
    return tuple(a+b+"E" for k in range(1,n) for a in trees(k) for b in trees(n-k))

def simplify(a,b):
    # Formal expressions only on defined subtrees. Cancel exp and log
    # in the reverse order only for real exponents.
    x,u = a
    y,v = b
    p = 1 if u == 0 else u[1] if isinstance(u,tuple) and u[0] == "log" else ("exp",u,x[1] == O)
    q = 0 if v == 1 else v[1] if isinstance(v,tuple) and v[0] == "exp" and v[2] else ("log",v)
    if p == q: return 0
    if q == 0: return p
    if isinstance(q,tuple) and q[0] == "sub" and q[1] == p: return q[2]
    return "sub",p,q

def value(word,strict,x=U,y=U):
    stack = []
    before_exp = None
    for i,c in enumerate(word):
        if c == "E":
            b,a = stack.pop(),stack.pop()
            s,u = a
            t,w = b
            v = op(s,t,strict)
            # The right subtree just ended in E(A). Recover its real
            # exponent directly when the left value is 1, even if exp(A)
            # is too small to separate numerically from zero.
            if word[i-2:i]=="1E" and before_exp is not None and before_exp[1] == O and s == U:
                v = (sub(e,before_exp[0]),O)
            if word[i-1:i]=="1":
                before_exp = s if isinstance(s,tuple) else None
            if v is None: return None
            if s in (P,M) or t in (P,M) or v in (P,M,ANY):
                if s == M and t == U: h = 0
                else: h = ("atom",object())
            else:
                h = simplify(a,b)
                if h == 0: v = Z
                if h == 1: v = U
        else:
            v = {"1":U,"x":x,"y":y}[c]
            h = 1 if v == U else 0 if v == Z else (c,)
        if isinstance(v,tuple):
            for lo,hi in v:
                assert not (g.is_nan(lo) or g.is_nan(hi)) and lo <= hi, word
        stack.append((v,h))
    assert len(stack) == 1
    return stack[0][0]

def possible(v,w):
    if v == ANY: return True
    if v in (None,P,M): return False
    return overlaps(v[0],w[0]) and overlaps(v[1],w[1])

# At the all-ones input, leaf labels disappear. First discard shapes,
# then test every labelling of every remaining shape. No approximate
# equality is used to identify trees.
@lru_cache(None)
def closed(shape,strict):
    return value(shape,strict)

inv_e = inc(g.exp,neg(ONE))
def survives(shape,goal,strict):
    if not possible(closed(shape,strict),(goal,O)): return False
    # Finite real a implies exp(a)>0, exp(exp(a))>1, exp(a)-1>-1
    # and exp(exp(a)-1)>1/e, even if a huge exponent underflows.
    for target,suffix in [(O,"1E"),(ONE,"1E1E"),(neg(ONE),"11EE"),(inv_e,"11EE1E")]:
        if target == goal and shape.endswith(suffix):
            a = closed(shape[:-len(suffix)],strict)
            if isinstance(a,tuple) and a[1] == O: return False
    return True

def shapes(limit):
    for n in range(1,(limit+1)//2+1):
        layer = trees(n)
        assert len(layer) == comb(2*n-2,n-1)//n
        yield from layer

def words(shape,labels,left=False):
    # An immediate right leaf is followed by E. A variable that ranges
    # over all reals cannot occur there in R or Rinf (negative inputs)
    # or strict C (input zero). Used only where those inputs are required.
    parts = shape.split("1")
    choices = ["1" if left and tail.startswith("E") else labels for tail in parts[1:]]
    for leaves in product(*choices):
        if not set(labels[1:]).issubset(leaves): continue
        yield parts[0]+"".join(a+b for a,b in zip(leaves,parts[1:]))

def constant(target,K,strict,name):
    hits = [s for s in shapes(K) if survives(s,target,strict)]
    assert not hits, (name,hits)
    print("C" if strict else "Cinf",name,"excluded through",K)

# All input coordinates below are exact dyadic rationals.
def real(x): return point(x),O
def matches(word,strict,probes):
    return all(possible(value(word,strict,x,y),want) for x,y,want in probes)

def univariate(name,K,strict,f,*,left=False,expected=(),extra=(),nonleaf=False):
    goal = f(1)
    tests = [(real(x),U,(f(x),O)) for x in (0.5,1.5,0.25)] + list(extra)
    hits = []
    count = 0
    for shape in shapes(K):
        if nonleaf and shape=="1": continue
        if not survives(shape,goal,strict): continue
        for word in words(shape,"1x",left):
            count += 1
            if matches(word,strict,tests):
                hits.append(word)
    assert sorted(hits)==sorted(expected),(name,hits)
    print("C" if strict else "Cinf",name,"through",K,"labelled",count,
          "remaining",hits,flush=True)
    return hits

def quotient():
    # Extended complex x/y. x=1 alone would leave the length-15 inverse.
    tests = [(real(x),real(y),(inc(g.exp,sub(inc(g.log,point(x)),
                                            inc(g.log,point(y)))),O))
             for x,y in ((0.5,0.75),(1.5,0.5),(0.25,2))]
    hits = [w for s in shapes(15) if survives(s,ONE,False)
            for w in words(s,"1xy") if matches(w,False,tests)]
    assert not hits,hits
    print("Cinf quotient excluded through 15")

def log_base():
    # Set y=1 first. x=1 is outside this domain.
    # Every remaining 1 in the first round may be either 1 or y.
    tests = [(real(x),real(y),real(v)) for x,y,v in
             [(0.5,2,-1),(2,0.25,-2),(0.5,0.25,2),(4,2,0.5),(2,1,0)]]
    count = 0
    for shape in shapes(15):
        for r in words(shape,"1x"):
            if "1" not in r or not possible(value(r,False,real(0.5)),Z): continue
            for w in words(r,"1y"):
                count += 1
                assert not matches(w,False,tests),w
    print("Cinf log base excluded through 15, labelled",count)

def candidates(t):
    # Formal obstruction in TableChecks.lean, with b=1 or b=x.
    # In each case eml(b,t) vanishes somewhere on the complex domain.
    return [a+a+b+t+"EE1EE"+b+"1E1EE1E" for a,b in product("1x",repeat=2)]

def main():
    if not __debug__: raise RuntimeError("Run without -O")
    print("gmpy2",g.version(),g.mpfr_version(),g.get_context().precision,"bits")
    constant(point(2),17,False,"2 at 1: x+x, x+1, x+y, x^2+y^2")
    constant(point(0.5),17,False,"1/2 at 1: x/2")
    constant(neg(ONE),13,False,"-1 at 1: -x")
    constant(neg(ONE),15,True,"-1 at 1: -x")
    constant(inv_e,15,False,"1/e at 1: exp(-x)")
    constant(inv_e,17,True,"1/e at 1: exp(-x)")
    univariate("id",7,False,point,nonleaf=True)
    univariate("ln",5,False,lambda x:inc(g.log,point(x)))
    univariate("1-x",9,False,lambda x:point(1-x))
    univariate("x-1 (also x-y, y=1)",9,False,lambda x:point(x-1))
    # Cinf with right x forbidden covers strict C and both real systems.
    univariate("x-1, left x (also x-y)",17,False,lambda x:point(x-1),left=True)
    reciprocal = lambda x:inc(g.exp,neg(inc(g.log,point(x))))
    univariate("1/x",13,False,reciprocal)
    univariate("1/x",15,True,reciprocal)
    univariate("1/x, left x (also x/y in R and Rinf)",17,False,reciprocal,left=True)
    inv = univariate("1/z",17,True,reciprocal,expected=candidates("x"))
    univariate("exp(-z)",19,True,lambda x:inc(g.exp,neg(point(x))),
               left=True,expected=candidates("x1E"))
    # Specialize x=1 in x/y, then put x back only in left positions.
    tests = [(real(0.5),real(2),real(0.25)),(real(1.5),real(0.5),real(3))]
    for r in inv:
        for w in words(r.replace("x","y"),"1x",True):
            assert not matches(w,True,tests),w
    print("C quotient excluded through 17")
    univariate("square (also xy, y=x)",15,False,lambda x:point(x*x))
    univariate("square, left x (also xy)",17,False,lambda x:point(x*x),left=True)
    univariate("sqrt",17,False,lambda x:inc(g.sqrt,point(x)))
    univariate("mean at y=1",17,False,lambda x:point((x+1)*0.5))
    univariate("power at y=x",17,False,lambda x:inc(g.exp,mul(inc(g.log,point(x)),point(x))))
    for n,label,goal in [(17,"1-z (also z-w)",1),(17,"-z",0)]:
        extra = [((point(x),point(y)),U,(point(goal-x),point(-y))) for x,y in
                 [(0,0),(-1,0),(0,8),(-1,4),(1,4),(-5,7),(2,5),(0,3.5)]]
        univariate(label,n,False,lambda x:point(goal-x),extra=extra,
                   expected=() if goal else ("11xx1E1EEE1EEx1EE","xxxx1E1EEE1EEx1EE"))
    quotient()
    log_base()
    pts = [((point(x),point(y)),U,logarithm((point(x),point(y))))
           for x,y in [(-1,0),(-0.5,0),(-4,0),(1,1),(3,6),(-1,5),(-1,-5),
                       (-6,4),(1,20),(3,120),(4,5000000),(1,30000000)]]
    univariate("principal Log",17,False,lambda x:inc(g.log,point(x)),extra=pts,
               expected=["1111xEE1EE1E1EE","1xx1xEE1EE1E1EE","11E1E11E1ExExEE"])
    print("Reproduced all exclusions and the short lists for the exact checks in Tables_11_12.md.")

if __name__ == "__main__":
    main()
