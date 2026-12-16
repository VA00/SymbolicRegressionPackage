# Arbitrary-precision mpmath test

This test evaluates compiled EML expressions with arbitrary-precision complex arithmetic from `mpmath`.

Platform:

- Linux, macOS: yes
- Windows 11 PowerShell 7: yes

Set up the shared Python environment first, see README from the parent directory.

To test single function, e.g, ArcCos[x] in the range -1<=x<=1 with step 0.01 using 128-digit arithmetic (the default):

```sh
python make_eml_mpmath.py ArcCos[x] -1 1 0.01 128
python test_eml_mpmath.py
```

Full unary suite:

```sh
python run_unary_suite_mpmath.py
```

Single binary operation:

```sh
python make_eml_binary_mpmath.py Hypot[x,y] -4 4 0.25 -4 4 0.25 128
python test_eml_binary_mpmath.py
```

Full binary suite:

```sh
python run_binary_suite_mpmath.py
```

The unary suite uses the `[-8, 8]` grid with step `0.5`, and the binary suite uses the `[-8, 8] x [-8, 8]` grid with step `0.5` for all operations. Points outside the real domain are counted as `out_of_domain`.


Optional test with higher precision, 256 digits:

```sh
python run_unary_suite_mpmath.py --dps 256
```

Input required from parent directory:

- `../eml_compiler_v4.py`

Generated files:

- `test_eml_mpmath.py`
- `test_eml_binary_mpmath.py`
- `unary_suite_report_mpmath.txt`
- `binary_suite_report_mpmath.txt`
