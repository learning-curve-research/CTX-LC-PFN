"""Model registry of the analysis notebooks.

MODEL_LIBRARY maps a key to the legend label, the plot colour and the relative path of a
model's test evaluation (experiments/eval_cutoff.py): `benchmark_relpath_earlystop` for the
early-stopped checkpoints of a trained model; a baseline has one file, under both keys.

Unless the key says "(large)", a model uses the medium backbone. The file names are the run
names of the training and evaluation scripts, <model>-<backbone> (see experiments/README.md).
"""

_EVAL = "save/evaluation/extrap_heavy/eval_cutoffs_test_{run}{suffix}.npz"


def _trained(label, color, run):
    return {"label": label, "color": color, "benchmark_relpath_earlystop": _EVAL.format(run=run, suffix="_earlystop")}


def _baseline(label, color, run):
    path = _EVAL.format(run=run, suffix="")
    return {"label": label, "color": color, "benchmark_relpath": path, "benchmark_relpath_earlystop": path}


MODEL_LIBRARY = {
    # Real-LC-PFN: register token, two-stage augmentation (Section 4.1).
    "Real-LC-PFN": _trained("Real-LC-PFN", "#D55E00", "Real-LC-PFN-medium"),
    # CTX-LC-PFN: learner token z_L and training-performance token z_T (Section 4.2).
    "CTX-LC-PFN": _trained("CTX-LC-PFN", "#2F9C95", "CTX-LC-PFN-medium"),
    # Large-backbone models of the extrapolation benchmark (Section 5.3).
    "Real-LC-PFN (large)": _trained("Real-LC-PFN (large)", "#D55E00", "Real-LC-PFN-large"),
    "CTX-LC-PFN (large)": _trained("CTX-LC-PFN (large)", "#2F9C95", "CTX-LC-PFN-large"),
    # Baselines (Section 5.1): last observed value, the parametric model mmf4, Chronos-2 and the
    # released LC-PFN checkpoint.
    "last1 (naive)": _baseline("last1 (naive)", "#6A3D9A", "last1_truncnorm_bins"),
    "mmf4": _baseline("mmf4", "#CC79A7", "mmf4"),
    "chronos-2": _baseline("Chronos-2", "#17BECF", "chronos-2"),
    "LC-PFN": _baseline("LC-PFN", "#1F77B4", "original_lcpfn"),
}
