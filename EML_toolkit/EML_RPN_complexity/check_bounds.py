"""Cross-check the published lengths, leaf labels, Lean output and expanded power."""
import argparse
import csv
from pathlib import Path
import re
from power import expand

BASE = Path(__file__).resolve().parent
LEAN = {
 ("table11","R","x+y"):"addR",
 ("table11","Rinf","x+y"):"addR",
 **{("table11","C",k):v for k,v in {"x+y":"addR","-x":"negR","exp(-x)":"expMinusR","2x":"twiceR","1/x":"invR","x/y":"quotReal","log_x(y)":"logBase"}.items()},
 ("table11","Cinf","log_x(y)"):"logBaseX",
 ("table12","C","1/x"):"invC",
 ("table12","C","exp(-x)"):"expMinusC",
 **{("table12","Cinf",k):v for k,v in {"(x+y)/2":"mean","log_x(y)":"logComplexX","x+y":"plusX","x-y":"diffX","x^2+y^2":"squares","-x":"negX","x+1":"plusOneX","1-x":"oneMinusX","2x":"twiceX","ln(x)":"lnX"}.items()}
}
MACRO = {"LEAN:Thm1:Wsqrt(x)": "Wsqrt",
         "LEAN:Thm1:Wsub(Wpow(Wadd(x,H(N(x))),y),H(N(x)))": "powZeroC"}

def read(path):
    with (BASE / path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def key(r):
    return r["table"], r["name"], r["domain"], r["sem"]

def grammar(r):
    word = r["rpn"]
    k = int(r["K"])
    assert k > 0 and k % 2, key(r)
    if word in MACRO:
        return
    assert len(word)==k, key(r)
    arity = {"const":0,"unary":1,"binary":2}[r["kind"]]
    assert set(word) <= set("1E"+"xy"[:arity]), key(r)
    assert set("xy"[:arity]) <= set(word), key(r)
    depth = 0
    for c in word:
        depth += -1 if c=="E" else 1
        assert depth>0, key(r)
    assert depth==1, key(r)

def check_lean(path,rows):
    codes = {}
    for line in path.read_text().splitlines():
        label, size, *w = line.split()
        assert label not in codes and len(w)<=1
        codes[label] = size, "".join(w)
    seen = set()
    for r in rows:
        tab, name, _, sem = key(r)
        if r["rpn"] in MACRO:
            label = MACRO[r["rpn"]]
            assert codes[label] == (r["K"],""), key(r)
            seen.add(label)
            continue
        label = LEAN.get((tab,sem,name))
        if sem=="Cinf" and name in ("x*y","x/y"):
            label = "mul" if name=="x*y" else "div"
        if label:
            assert codes[label] == (r["K"],r["rpn"]), key(r)
            seen.add(label)
    assert seen == set(codes) == set(LEAN.values()) | set(MACRO.values()) | {"mul","div"}
    print("Lean output matches, including both macro lengths.")

def check_paper(path,bounds):
    tex = path.read_text()
    for tab,tag in (("table11","tbl:leaf_count_fun"),("table12","tbl:leaf_count_fun_complex")):
        table = tex.split(r"\label{"+tag+"}",1)[1].split(r"\midrule",1)[1].split(r"\bottomrule",1)[0]
        sems = ("R","Rinf","C","Cinf") if tab=="table11" else ("C","Cinf")
        order = list(dict.fromkeys((k[1],k[2]) for k in bounds if k[0]==tab))
        lines = table.strip().splitlines()
        assert len(lines)==len(order), tag
        for line,(name,domain) in zip(lines,order):
            cells = line.strip().removesuffix(r"\\").strip().split(" & ")[1:]
            for sem in sems:
                k = tab,name,domain,sem
                b = bounds.get(k)
                cell = cells.pop(0)
                if cell.startswith(r"\multicolumn"):
                    val = cell.split("{")[-1].strip("}")
                    if b is None:
                        assert val=="---",k
                    else:
                        assert b["result"]=="minimum" and b["K_max"]==val,k
                else:
                    upper = cells.pop(0)
                    assert b["result"]=="bounds" and cell==b["excluded_through"],k
                    assert b["K_max"]==("open" if "open" in upper else re.sub(r"\D","",upper)),k
            assert not cells
    print("Both LaTeX tables agree with bounds.tsv.")

def validate(rows):
    if not __debug__: raise RuntimeError("Run without -O")
    records = read("bounds.tsv")
    bounds = {key(r):r for r in records}
    assert len(records)==len(bounds)
    assert len({key(r) for r in rows})==len(rows)==259
    assert len(bounds)==122
    for r in rows:
        grammar(r)
        if r["table"] in ("table11","table12"):
            assert bounds[key(r)]["K_max"] == r["K"],key(r)
    assert {k for k,b in bounds.items() if b["K_max"]!="open"} == {
        key(r) for r in rows if r["table"] in ("table11","table12")}
    for k,b in bounds.items():
        limit = 15 if b["name"]=="log_x(y)" else 17
        if k[:2]==("table12","exp(-x)") and k[3]=="C": limit = 19
        assert b["result"] in ("minimum", "bounds"), k
        if b["result"]=="bounds" and b["K_max"]!="open":
            assert int(b["K_max"])>limit+2, k
        if b["result"]=="minimum":
            size = int(b["K_max"])
            assert size<=19
            limit = size-2
        assert b["excluded_through"] == (str(limit) if limit>=1 else "-"), k
    power = next(r for r in rows if r["sem"]=="Rinf" and r["name"]=="x^y" and "or" in r["domain"])
    assert expand(rows)==power["rpn"]
    print(len(rows),"records,",len(bounds),"function cells,",
          sum(r["result"]=="minimum" for r in bounds.values()),"minima.")
    return bounds

def main():
    if not __debug__: raise RuntimeError("Run without -O")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--lean",type=Path,help="Text output of a successful run of TableChecks.lean")
    args.add_argument("--tex",type=Path,help="LaTeX source of the paper")
    opts = args.parse_args()
    rows = read("tables_10_12_terms.tsv")
    bounds = validate(rows)
    if opts.lean: check_lean(opts.lean,rows)
    if opts.tex: check_paper(opts.tex,bounds)

if __name__=="__main__":
    main()
