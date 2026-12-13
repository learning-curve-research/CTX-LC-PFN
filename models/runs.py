"""The trained models, their run names and their checkpoints.

    --model         name in the paper
    Real-LC-PFN     content-free register token (Section 4.1)
    CTX-LC-PFN      learner token z_L + training-performance token z_T (Section 4.2)
    CTX-LC-PFN-L    learner token z_L only; its learner tokens are analysed in Figure 4

    --backbone      embedding size / layers, peak learning rate, epochs, weight decay (Appendix A.2)
    small           128 / 3,   2e-4, 1000, 0
    medium          256 / 6,   1e-4, 1000, 0
    large           512 / 12,  5e-5, 2000, 0.1

A run is stored under ``run_name(model, backbone)``, e.g. ``CTX-LC-PFN-medium``: checkpoints in
``save/model/<run name>_seed<s>/``.
"""
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# This package used to be two, ctx_lcpfn and baselines. Checkpoints are full-model pickles, so the
# ones saved before the merge name their classes as ctx_lcpfn.<module>.<class>.
_OLD_PACKAGES = ("ctx_lcpfn", "baselines")

MODELS = ("Real-LC-PFN", "CTX-LC-PFN", "CTX-LC-PFN-L")
REGISTER_MODELS = {"Real-LC-PFN"}
LEARNER_MODELS = {"CTX-LC-PFN", "CTX-LC-PFN-L"}
TRAININFO_MODELS = {"CTX-LC-PFN"}

# Architecture and optimisation settings of the three backbone sizes (Appendix A.2);
# nhid = 2 * emsize and nhead = emsize / 128.
BACKBONES = {
    "small": dict(emsize=128, nlayers=3, init_lr=2e-4, epochs=1000, weight_decay=0.0),
    "medium": dict(emsize=256, nlayers=6, init_lr=1e-4, epochs=1000, weight_decay=0.0),
    "large": dict(emsize=512, nlayers=12, init_lr=5e-5, epochs=2000, weight_decay=0.1),
}


def normalize_run_name_suffix(raw_suffix) -> str:
    """'' or '-<suffix>' (leading '-' / '_' of the given suffix are dropped)."""
    suffix = (raw_suffix or "").strip()
    if any(ch.isspace() for ch in suffix):
        raise ValueError(f"--run_name_suffix must not contain whitespace, got {raw_suffix!r}.")
    suffix = suffix.lstrip("_-")
    return f"-{suffix}" if suffix else ""


def run_name(model: str, backbone: str = "medium", run_name_suffix: str = "") -> str:
    """Name under which the checkpoints, loss files and evaluation files of a run are stored:
    ``<model>-<backbone>``, plus ``-<suffix>`` for a run that changes the paper's settings."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Use one of: {', '.join(MODELS)}.")
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}. Use one of: {', '.join(BACKBONES)}.")
    return f"{model}-{backbone}{normalize_run_name_suffix(run_name_suffix)}"


def checkpoint_path(name: str, seed: int, checkpoint_mode: str = "earlystop", epoch: int = 1000) -> Path:
    """Checkpoint of run `name` and `seed`: the one with the lowest proxy validation loss
    (``earlystop``, Appendix A.2) or the one after `epoch` epochs (``final``)."""
    if checkpoint_mode == "earlystop":
        file_name = "model_earlystop_best.pth"
    elif checkpoint_mode == "final":
        file_name = f"model_epoch{epoch}.pth"
    else:
        raise ValueError(f"Unknown checkpoint_mode: {checkpoint_mode!r}")
    path = PROJECT_ROOT / "save" / "model" / f"{name}_seed{seed}" / file_name
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        package, dot, rest = module.partition(".")
        if package in _OLD_PACKAGES:
            module = "models" + dot + rest
        return super().find_class(module, name)


class _pickle_module:
    """The `pickle_module` of torch.load: pickle with the old package names mapped to models."""

    Unpickler = _Unpickler

    @staticmethod
    def load(file, **kwargs):
        return _Unpickler(file, **kwargs).load()


def load_checkpoint(path, map_location=None):
    """A model saved by train.py, also one saved under the old package names."""
    import torch

    return torch.load(path, map_location=map_location, weights_only=False, pickle_module=_pickle_module)
