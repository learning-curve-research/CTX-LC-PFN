"""PFN transformer with optional prefix tokens (Figure 2 of the paper).

The input sequence is ``[prefix tokens, observed curve points, query points]``. An observed
point is the sum of an anchor embedding (training set size index) and a value embedding
(performance); a query point is the anchor embedding alone. Every token attends to the
prefix and to the observed points, and to itself; queries do not attend to each other.

Prefix tokens, in this order:
  * register token z     -- Real-LC-PFN: one content-free, learned token (Section 4.1)
  * learner token z_L    -- linear embedding of the learner one-hot (Section 4.2)
  * training-performance token z_T -- linear embedding of the last observed training
                            performance (Section 4.2)
CTX-LC-PFN uses z_L + z_T.
"""
from typing import Optional

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import Tensor
from torch.nn import TransformerEncoder
from torch.nn.modules.transformer import _get_activation_fn


def bool_mask_to_att_mask(mask):
    return (
        mask.float()
        .masked_fill(mask == 0, float("-inf"))
        .masked_fill(mask == 1, float(0.0))
    )


class NoPositionalEncoding(nn.Module):
    """Identity. Not used by the model; the class stays importable because the released
    checkpoints are full-model pickles that carry an instance of it."""

    def __init__(self, d_model, max_len=None):
        super().__init__()

    def forward(self, x):
        return x


class TransformerEncoderLayer(nn.Module):
    """Post-norm transformer encoder layer (self-attention + feed-forward)."""

    __constants__ = ["batch_first"]

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        layer_norm_eps=1e-5,
        batch_first=False,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first, **factory_kwargs
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, **factory_kwargs)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if "activation" not in state:
            state["activation"] = F.relu
        super().__setstate__(state)

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: Optional[bool] = False,
    ) -> Tensor:
        src2 = self.self_attn(
            src,
            src,
            src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
        )[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src




class TransformerModel(nn.Module):
    def __init__(
        self,
        x_main_embedding,
        x_t_embedding,
        x_l_embedding,
        n_out,
        ninp,
        nhead,
        nhid,
        nlayers,
        dropout=0.0,
        y_embedding=None,
        activation="gelu",
        single_t_prefix=False,
        use_register_prefix=False,
    ):
        super().__init__()
        self.model_type = "Transformer"
        encoder_layer_creator = lambda: TransformerEncoderLayer(
            ninp,
            nhead,
            nhid,
            dropout,
            activation=activation,
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer_creator(), nlayers)
        self.ninp = ninp
        self.x_embedding = x_main_embedding
        self.x_t_embedding = x_t_embedding
        self.x_l_embedding = x_l_embedding
        self.y_embedding = y_embedding
        # single_t_prefix: the z_T prefix token of the last observed training performance.
        self.single_t_prefix = single_t_prefix
        self.use_register_prefix = use_register_prefix
        # Register token z of Real-LC-PFN (Section 4.1): one content-free, learned token.
        self.register_token = None
        if self.use_register_prefix:
            self.register_token = nn.Parameter(torch.empty(1, 1, ninp))
            nn.init.normal_(self.register_token, mean=0.0, std=0.02)
        # Output head: logits of the binned predictive distribution (n_out = 1000 bins).
        self.decoder = nn.Sequential(nn.Linear(ninp, nhid), nn.GELU(), nn.Linear(nhid, n_out))
        self.n_out = n_out
        self.nhid = nhid

    def __setstate__(self, state):
        # Defaults for optional attributes missing from older pickled checkpoints.
        parameters = state.get("_parameters", {})
        if "single_t_prefix" not in state:
            state["single_t_prefix"] = False
        if "use_register_prefix" not in state:
            state["use_register_prefix"] = False
        if "register_token" not in state and "register_token" not in parameters:
            state["register_token"] = None
        super().__setstate__(state)

    @staticmethod
    def generate_D_q_matrix(sz, query_size):
        """Attention mask of Figure 2: every token attends to the prefix and observed tokens
        and to itself; query tokens are not attended to by other tokens."""
        train_size = sz - query_size
        mask = torch.zeros(sz, sz) == 0
        mask[:, train_size:].zero_()
        mask |= torch.eye(sz) == 1
        return bool_mask_to_att_mask(mask)

    def _encode_anchor_tokens(self, input_raw):
        if self.x_t_embedding is None and input_raw.shape[-1] != 1:
            raise ValueError(
                f"Expected x feature dim 1 for a model without training performance, got {input_raw.shape[-1]}."
            )
        return self.x_embedding(input_raw[:, :, 0:1])

    def _build_single_traininfo_token(self, input_raw, single_eval_pos):
        """z_T: embedding of the training performance at the last observed anchor."""
        if not self.single_t_prefix or self.x_t_embedding is None:
            raise ValueError("Single train-info prefix requested but model is not configured for it.")
        if input_raw.shape[-1] != 2:
            raise ValueError(
                f"Expected x feature dim 2 for single train-info prefix model, got {input_raw.shape[-1]}."
            )
        if single_eval_pos <= 0:
            raise ValueError(
                "single_eval_pos must be positive for single train-info prefix models."
            )

        return self.x_t_embedding(input_raw[single_eval_pos - 1:single_eval_pos, :, 1:2])

    def _encode_y_tokens(self, y_curve_raw):
        if y_curve_raw.dim() == 2:
            y_curve_raw = y_curve_raw.unsqueeze(-1)
        return self.y_embedding(y_curve_raw)

    def _build_learner_token(self, l_onehot, batch_size, device):
        """z_L: linear embedding of the learner one-hot (all zeros = unknown learner)."""
        x_l_embedding = getattr(self, "x_l_embedding", None)
        if x_l_embedding is None:
            raise ValueError(
                "Received l_onehot but x_l_embedding is None."
            )

        # Support both scalar id [B] and one-hot/features [B,K].
        if l_onehot.dim() == 1:
            l_input = l_onehot.reshape(1, batch_size, 1)
        elif l_onehot.dim() == 2:
            if l_onehot.shape[0] == batch_size:
                l_input = l_onehot.unsqueeze(0)  # [1,B,K]
            elif l_onehot.shape[0] == 1 and l_onehot.shape[1] == batch_size:
                l_input = l_onehot.unsqueeze(-1)  # [1,B,1]
            else:
                raise ValueError(
                    f"Unsupported l_onehot shape {tuple(l_onehot.shape)} for batch_size={batch_size}"
                )
        elif l_onehot.dim() == 3:
            l_input = l_onehot
        else:
            raise ValueError(
                f"Unsupported l_onehot dim={l_onehot.dim()} for learner token."
            )

        if l_input.shape[0] != 1 or l_input.shape[1] != batch_size:
            raise ValueError(
                f"l_input must be [1,B,*], got {tuple(l_input.shape)} with B={batch_size}"
            )

        l_input = l_input.to(device).float()
        l_token_emb = x_l_embedding(l_input)
        if l_token_emb.shape[0] != 1:
            raise ValueError(
                f"l embedding must return [1,B,D], got {tuple(l_token_emb.shape)}"
            )
        return l_token_emb

    def _build_register_token(self, batch_size):
        if not self.use_register_prefix or self.register_token is None:
            raise ValueError("Register prefix requested but model is not configured for it.")
        return self.register_token.expand(self.register_token.shape[0], batch_size, -1)

    @staticmethod
    def _prepend_prefix_tokens(x_feature_emb, y_curve_emb, prefix_tokens):
        prefix = torch.cat(prefix_tokens, dim=0)
        x_feature_emb = torch.cat([prefix, x_feature_emb], dim=0)
        zero_y = torch.zeros(
            (prefix.shape[0], y_curve_emb.shape[1], y_curve_emb.shape[2]),
            device=y_curve_emb.device,
            dtype=y_curve_emb.dtype,
        )
        y_curve_emb = torch.cat([zero_y, y_curve_emb], dim=0)
        return x_feature_emb, y_curve_emb, prefix.shape[0]

    def forward(self, src, single_eval_pos):
        """``src = (x, y)``; the first ``single_eval_pos`` positions are observed, the rest
        are queries. ``x`` is ``[T, B, 1]`` (anchor) or ``[T, B, 2]`` (anchor, training
        performance) for models with z_T, wrapped in a tuple ``(x, l_onehot)`` for models with
        z_L. Returns the logits at the query positions."""
        x_raw, y_curve_raw = src
        learner_onehot = None
        x_l_embedding = getattr(self, "x_l_embedding", None)
        if x_l_embedding is not None:
            if not isinstance(x_raw, tuple) or len(x_raw) != 2:
                raise ValueError(
                    "A model with a learner token expects x raw as the tuple (x, l_onehot), "
                    f"got {type(x_raw).__name__}."
                )
            x_input_raw, learner_onehot = x_raw
        else:
            if isinstance(x_raw, tuple):
                raise ValueError("A model without a learner token expects x raw to be a tensor.")
            x_input_raw = x_raw

        x_embedding = self._encode_anchor_tokens(x_input_raw)
        y_embedding = self._encode_y_tokens(y_curve_raw)

        prefix_tokens = []
        if self.use_register_prefix:
            prefix_tokens.append(self._build_register_token(x_embedding.shape[1]))
        if x_l_embedding is not None:
            prefix_tokens.append(
                self._build_learner_token(
                    learner_onehot, x_embedding.shape[1], x_embedding.device
                )
            )
        if self.single_t_prefix and self.x_t_embedding is not None:
            prefix_tokens.append(
                self._build_single_traininfo_token(x_input_raw, single_eval_pos)
            )

        if prefix_tokens:
            x_embedding, y_embedding, num_prefix_tokens = self._prepend_prefix_tokens(
                x_embedding, y_embedding, prefix_tokens
            )
            single_eval_pos = single_eval_pos + num_prefix_tokens

        observed_tokens = x_embedding[:single_eval_pos] + y_embedding[:single_eval_pos]
        src = torch.cat([observed_tokens, x_embedding[single_eval_pos:]], dim=0)
        src_mask = self.generate_D_q_matrix(
            len(x_embedding), len(x_embedding) - single_eval_pos
        ).to(x_embedding.device)
        output = self.transformer_encoder(src, src_mask)
        output = self.decoder(output)
        return output[single_eval_pos:]
