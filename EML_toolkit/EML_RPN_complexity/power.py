"""Expand the additional Table 11 power using the short real terms of that table."""
def expand(rows):
    terms = {r["name"]:r["rpn"] for r in rows if r["table"]=="table11" and r["sem"]=="R"}
    def use(name, x, y=None):
        return "".join(x if c=="x" else y if c=="y" else c for c in terms[name])
    def op(s,t): return s+t+"E"
    def E(s): return op(s,"1")
    def L(t): return use("ln(x)",t)
    def add(s,t): return use("x+y",s,t)
    x,y = "x","y"
    minus_inf = op("1",op("1",L("1")))
    d = use("x-y",x,y)
    absolute = E(use("x/2",L(use("x^2",d))))  # Table 11 sqrt at zero
    r = use("x/2",add(add(x,y),absolute))
    # Positive exponent P(x,r) of Appendix C, with 1/r = exp(-ln r).
    reciprocal = E(op(minus_inf,r))
    c = add(x,L(r))
    d = op(L(L(op(x,x))),reciprocal)
    b = use("x*y",add(y,op(minus_inf,E(r))),L(r))
    # exp(c) - (exp(d) - b) = r ln x + (y-r) ln r.
    # At x=0 we have d=+infinity and b=0.
    return E(op(c,E(op(d,E(b)))))

if __name__=="__main__":
    import csv
    from pathlib import Path
    with Path(__file__).with_name("tables_10_12_terms.tsv").open() as f:
        records = list(csv.DictReader(f,delimiter="\t"))
    print(expand(records))
