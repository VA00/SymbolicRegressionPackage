# EML Tree Training

This directory contains the continuous-optimization experiments for training EML expression trees (Section 5.4 of the article).

## Contents

- `PyTorch_v16_final/`: PyTorch trainer (`tree_prototype_torch_v16_final.py`), headless depth-2 to depth-6 sweep (`depth_2_to_6_headless.sh`), and `requirements.txt`. See [PyTorch_v16_final/README.md](PyTorch_v16_final/README.md) for setup and run commands.
- `Log_fit.nb`: Wolfram Mathematica proof-of-concept notebook.
- `EML_expression_generator.nb`: Wolfram Mathematica generator of test EML expressions for training.
- `docs/`: standalone technical note with architecture details, tables, and loss curves ([EML_tree_training.pdf](docs/EML_tree_training.pdf)).
