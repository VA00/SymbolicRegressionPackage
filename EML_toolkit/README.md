## EML Toolkit Reproducibility Quick Start

The reproducibility materials are in `EML_toolkit/`:
- `EML_lean_proofs/` (Lean 4 proofs)
- `EML_compiler/` (compiler + numeric backends)
- `EML_figures/` (figure generators)
- `EML_tree_training/` (PyTorch + Mathematica training artifacts)
- [EML_RPN_complexity/](EML_RPN_complexity/) contains the expressions for Tables 10–12, search tools and [checks for Tables 11 and 12](EML_RPN_complexity/Tables_11_12.md).
- `docs/` (printable software and reproducibility overview: [Software_and_reproducibility.pdf](docs/Software_and_reproducibility.pdf))

For the PyTorch EML tree training sweep (Section 5.4 of the article):

```bash
cd EML_toolkit/EML_tree_training/PyTorch_v16_final
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
bash depth_2_to_6_headless.sh
```

Outputs are written under `eml_*` directories as:
- `*_stdout_*.log` (run logs)
- `*_metrics_*.json` (structured summaries)
- `.m`, `_continuous.m`, `.pt`, and `png/*_loss.png`

Linux validation run (March 22, 2026):
- Host: Intel Ultra 285, 128 GB RAM, NVIDIA GeForce RTX 5080 (16 GB)
- Driver/CUDA: 580.126.20 / 13.0
- Python/PyTorch: 3.12.3 / 2.10.0+cu128
- Full sweep wall time: `2:22:25` (2.5 hours)

Zenodo note: source code and scripts are sufficient to reproduce results; bulky generated outputs (model checkpoints and logs, 350 MB) were omitted as they are regenerable from archived sources.


