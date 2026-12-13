# Environment

Python 3.10, PyTorch 2.1.0, CUDA 11.8:

```bash
pip install -r env/requirements.txt
```

- Container of this environment: `apptainer build env/ctx_lcpfn.sif env/ctx_lcpfn.def`
- LC-PFN baseline: `pip install lcpfn==0.1.3`
- Chronos-2 baseline, in its own environment: `apptainer build env/chronos2.sif env/chronos2.def`

Training one model takes about 2 hours (medium backbone) or 8 to 10 hours (large) on an A100.
