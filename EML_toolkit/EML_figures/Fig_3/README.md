# Figure 3: EML trees

This directory contains the script that generates the standalone LaTeX/TikZ
source for Fig. 3.

## Files

- `fig3_trees.py`: generator script
- `Fig3_trees.tex`: generated standalone LaTeX file
- `Fig3_trees.pdf`: generated PDF after LaTeX compilation

## Requirements

- Python 3.10+
- `numpy`
- `scipy`
- Optional for PDF compilation: `pdflatex` with `standalone`, `tikz`,
  `amsmath`, `amssymb`, and `newtx`

## Generate the LaTeX source

Run in this directory:

```powershell
python3 fig3_trees.py
```

This writes `Fig3_trees.tex` in the same directory.


## Compile the PDF

```powershell
pdflatex Fig3_trees.tex
```
