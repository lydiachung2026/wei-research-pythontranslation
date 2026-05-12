# code_python

Python translation of the MATLAB code for pnne from https://github.com/pnnehome/code_matlab/tree/main

Translated:
- `data_checks.m` to `pnne/data_checks.py`
- `reg_linear.m` to `pnne/reg_linear.py`
- `reg_logit.m` to `pnne/reg_logit.py`
- `moments.m` to `pnne/moments.py`
- `nne_estimate.m` to `pnne/nne_estimate.py`

Note that `trained_nne.mat` contains MATLAB MCOS objects. SciPy can read the simple numeric fields like `reg_lamda`, but cannot evaluate the neural net directly.

Run `scripts/export_trained_nne_for_python.m` inside MATLAB R2024b to export metadata and neural-net weights to `trained_nne_exported.json`, then load that JSON with:

```python
from pnne import load_exported_nne, nne_estimate
nne = load_exported_nne('trained_nne_exported.json')
par = nne_estimate(nne, Y, Xp, Xa, Xc, consumer_idx)
```