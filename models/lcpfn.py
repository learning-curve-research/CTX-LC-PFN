"""Baseline: the released LC-PFN of Adriaensen et al., trained on a synthetic prior (paper
Section 5.1): the 12-layer, 512-dimensional checkpoint with 1000 output bins (26.79M parameters)
shipped with the `lcpfn` package (version 0.1.3 in the paper). It takes no context and is not
trained by us, so the same weights are used for every seed.
"""
import torch

# Key of the released checkpoint in `lcpfn.model_dict`.
OFFICIAL_MODEL_KEY = "EMSIZE512_NLAYERS12_NBUCKETS1000"


def load_original_lcpfn(device: torch.device):
    """Load the released LC-PFN. Returns (model, path of the weights)."""
    import importlib
    import inspect
    import lcpfn
    import lcpfn.layer

    # The package was written for an older torch: accept the `is_causal` argument that newer
    # versions of nn.TransformerEncoder pass to their layers.
    candidate_modules = [lcpfn.layer]
    try:
        candidate_modules.append(importlib.import_module("layer"))
    except ModuleNotFoundError:
        pass

    for layer_module in candidate_modules:
        layer_forward = layer_module.TransformerEncoderLayer.forward
        if "is_causal" in inspect.signature(layer_forward).parameters:
            continue

        def forward_with_is_causal(
            self,
            src,
            src_mask=None,
            is_causal=False,
            src_key_padding_mask=None,
            _layer_forward=layer_forward,
        ):
            return _layer_forward(
                self,
                src,
                src_mask=src_mask,
                src_key_padding_mask=src_key_padding_mask,
            )

        layer_module.TransformerEncoderLayer.forward = forward_with_is_causal

    base_model = lcpfn.LCPFN(model_name=OFFICIAL_MODEL_KEY)
    load_source = str(lcpfn.model_dict[OFFICIAL_MODEL_KEY])

    # eval_extrap_metrics expects the low-level PFN module, which has the `.criterion`
    # attribute and the PFN forward signature.
    model = base_model.model.to(device).eval()
    for module in model.modules():
        if isinstance(module, torch.nn.GELU) and not hasattr(module, "approximate"):
            module.approximate = "none"
    return model, load_source
