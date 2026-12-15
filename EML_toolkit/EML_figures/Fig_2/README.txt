Spiral dependency graph and adjacency matrix of the EML bootstrapping chain
===========================================================================

This directory is self-contained. Source files:

  rust_verify_2.log      Input data: the EML bootstrapping chain found by rust_verify
                         with --explain --branch-aware-witness (a copy of
                         rust_verify/EML_verification/rust_verify_2.log)
  gen_fig2.py            Generator of both panels of Fig. 2 (Python)
  gen_spiral_graph.py    Earlier version of the spiral part alone

Everything else is generated output.


Requirements
------------
  Python 3.10+
  numpy, matplotlib, networkx

  For TikZ compilation: pdflatex with tikz package


Generating the figures
----------------------
  cd Fig_2
  python gen_fig2.py
  pdflatex Fig2a_graph_spiral.tex

Outputs (in the same directory):

  Fig2a_graph_spiral.tex     Spiral graph, standalone TikZ (circular arc edges);
                             its PDF is Fig. 2a of the article
  Fig2b_adjacency_matrix.pdf Adjacency matrix (matplotlib); Fig. 2b of the article
  Fig2b_adjacency_matrix.png The same, raster (300 dpi)
  graph_spiral.png, .pdf     Spiral graph drawn by matplotlib (Bezier edges)

Timestamped copies (e.g. graph_spiral_20260302_131617.png) are also saved
for version tracking.


Custom paths
------------
  python gen_fig2.py <logfile> <output_dir>

Example:
  python gen_fig2.py rust_verify_2.log ../../../../figures/


Design notes
------------
- Archimedean spiral layout with uniform arc-length spacing
- EML at the center, constant 1 second, then discoveries in bootstrapping order
- Matplotlib: outward-convex quadratic Bezier curves with arrowheads
- TikZ: circular arcs (bend left/right) with Stealth arrows, background layer
- Edges from EML are solid, edges from the constant 1 dashed, the others thin gray
- Color scheme:
    Red    = EML (the Sheffer operator)
    Green  = constants and primitives (1, e, -1, 2, pi)
    Gray   = arithmetic operations (unary, binary)
    Blue   = trigonometric functions (cos, sin, tan, arcsin, arccos, arctan)
    Pink   = hyperbolic functions (cosh, sinh, tanh, arsinh, arcosh, artanh)
- Labels use ISO 80000-2 notation for inverse functions
