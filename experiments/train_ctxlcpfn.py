"""Train one model on the learning curves of LCDB 1.1 Curated.

    --model         name in the paper
    Real-LC-PFN     content-free register token (Section 4.1)
    CTX-LC-PFN      learner token z_L + training-performance token z_T (Section 4.2)
    CTX-LC-PFN-L    learner token z_L only; its learner tokens are analysed in Figure 4

    --backbone      embedding size / layers, peak learning rate, epochs, weight decay (Appendix A.2)
    small           128 / 3,   2e-4, 1000, 0
    medium          256 / 6,   1e-4, 1000, 0   (default)
    large           512 / 12,  5e-5, 2000, 0.1

The run is named ``<model>-<backbone>``, e.g. ``CTX-LC-PFN-medium``. A run that changes one of the
paper's settings (--epochs, --init_lr, ...) needs a --run_name_suffix, which is appended to the name.

``--seed s`` seeds every random number generator and selects the s-th dataset split
(Appendix E.1). The run writes the checkpoints ``model_earlystop_best.pth`` (lowest proxy
validation loss, Appendix A.2) and ``model_epoch<E>.pth`` to ``save/model/<name>_seed<s>/`` and
the loss history plus the run settings to ``save/train_val_loss/<name>_seed<s>_loss.npz``.
"""
import os
# Deterministic cuBLAS matmul under torch.use_deterministic_algorithms; must be set
# before torch / CUDA is initialized.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import numpy as np
import torch
import random
import warnings
import sys
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"Project path: {PROJECT_ROOT}")

from models import bar_distribution
from models.train import (
    Normalize,
    build_lcpfn_dataloader,
    default_data_path,
    default_split_path,
    learner_ids_to_onehot,
    lcdb_sampler,
    lcpfn_train,
    load_lcdb_curve_subset,
    resolve_learner_ids,
    sample_curve_transform,
)
from models.runs import (
    BACKBONES, LEARNER_MODELS, MODELS, REGISTER_MODELS, TRAININFO_MODELS, normalize_run_name_suffix, run_name,
)

# --------------------
# Args
# --------------------
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--seed', type=int, default=0, help='Random seed and index of the dataset split.')
parser.add_argument(
    '--model',
    type=str,
    default='CTX-LC-PFN',
    choices=MODELS,
    help='Model variant (see the table above).',
)
parser.add_argument(
    '--backbone',
    type=str,
    default='medium',
    choices=list(BACKBONES),
    help='Backbone size (see the table above); sets --emsize, --nlayers, --init_lr, --epochs and --weight_decay.',
)
parser.add_argument('--epochs', type=int, default=None, help='Total number of training epochs. Default: from --backbone.')
parser.add_argument(
    '--validation_cutoffs',
    type=int,
    nargs='+',
    default=[4, 8, 12, 16],
    help=(
        'Cutoffs of the proxy validation loss, given as the number of held-out last anchors '
        '(N - n). Their average validation NLL is monitored during training and selects the '
        'early-stopped checkpoint (Appendix A.2).'
    ),
)
parser.add_argument(
    '--emsize',
    type=int,
    default=None,
    help='Embedding size; nhid = 2 * emsize, nhead = emsize / 128. Default: from --backbone.',
)
parser.add_argument(
    '--nlayers',
    type=int,
    default=None,
    help='Number of transformer layers. Default: from --backbone.',
)
parser.add_argument(
    '--init_lr',
    type=float,
    default=None,
    help=(
        'Peak learning rate (linear warmup over the first 25%% of the epochs, then cosine annealing). '
        'Default: from --backbone.'
    ),
)
parser.add_argument(
    '--weight_decay',
    type=float,
    default=None,
    help='Weight decay. >0 uses AdamW (decoupled decay); 0 is plain Adam. Default: from --backbone.',
)
parser.add_argument(
    '--run_name_suffix',
    type=str,
    default='',
    help='Appended to the run name; required for a run that changes one of the paper\'s settings.',
)
parser.add_argument(
    '--squeeze_aug_prob',
    type=float,
    default=0.5,
    help=(
        'Probability rho of the second augmentation stage (Section 4.1): after the first '
        "stage, squeeze the curve toward a common point, y' = gamma + s * (y - gamma), with "
        'gamma ~ U[min, max] of the transformed curve and s ~ LogUniform[--squeeze_aug_smin, 1]. '
        '0 disables the second stage.'
    ),
)
parser.add_argument(
    '--squeeze_aug_smin',
    type=float,
    default=0.001,
    help='Lower end of the LogUniform range of the squeeze factor s.',
)
args = parser.parse_args()

# The settings of --backbone, unless given explicitly. A run that departs from the paper's settings
# must carry a suffix, so that the plain run name <model>-<backbone> always holds the paper's run.
preset = BACKBONES[args.backbone]
changed = [f'--{k}' for k, v in preset.items() if getattr(args, k) not in (None, v)]
changed += [
    f'--{k}' for k in ('validation_cutoffs', 'squeeze_aug_prob', 'squeeze_aug_smin')
    if getattr(args, k) != parser.get_default(k)
]
if changed and not normalize_run_name_suffix(args.run_name_suffix):
    parser.error(
        f"{', '.join(changed)} changed from the paper's settings of --backbone {args.backbone}: "
        'name the run with --run_name_suffix.'
    )
for key, value in preset.items():
    if getattr(args, key) is None:
        setattr(args, key, value)

SEED = args.seed
MODEL = args.model
TRAINING_EPOCHS = args.epochs
MODEL_EMSIZE = args.emsize
MODEL_NLAYERS = args.nlayers
INIT_LR = args.init_lr
WEIGHT_DECAY = args.weight_decay
# The 15 learners of LCDB 1.1 Curated.
ACTIVE_LEARNER_IDS = resolve_learner_ids()
ACTIVE_NUM_LEARNERS = len(ACTIVE_LEARNER_IDS)
L_DIM = ACTIVE_NUM_LEARNERS   # size of the learner one-hot behind z_L
MODEL_HAS_R = MODEL in REGISTER_MODELS
MODEL_HAS_T = MODEL in TRAININFO_MODELS
MODEL_HAS_L = MODEL in LEARNER_MODELS

if TRAINING_EPOCHS <= 0:
    raise ValueError(f'--epochs must be positive, got {TRAINING_EPOCHS}.')
if MODEL_EMSIZE <= 0:
    raise ValueError(f'--emsize must be positive, got {MODEL_EMSIZE}.')
if MODEL_EMSIZE % 128 != 0:
    raise ValueError(
        f'--emsize must be divisible by 128 so the derived attention layout stays well-formed, got {MODEL_EMSIZE}.'
    )
if MODEL_NLAYERS <= 0:
    raise ValueError(f'--nlayers must be positive, got {MODEL_NLAYERS}.')
if INIT_LR <= 0.0:
    raise ValueError(f'--init_lr must be positive, got {INIT_LR}.')
if WEIGHT_DECAY < 0.0:
    raise ValueError(f'--weight_decay must be >= 0, got {WEIGHT_DECAY}.')

MODEL_NHID = MODEL_EMSIZE * 2
MODEL_NHEAD = MODEL_EMSIZE // 128
DISPLAY_MODEL_NAME = run_name(MODEL, args.backbone, args.run_name_suffix)

VALIDATION_CUTOFFS = tuple(sorted({int(c) for c in args.validation_cutoffs}))
if any(c <= 0 for c in VALIDATION_CUTOFFS):
    raise ValueError(f'--validation_cutoffs must be positive, got {list(VALIDATION_CUTOFFS)}.')


def configure_reproducibility(seed: int):
    """Seed the Python, NumPy and PyTorch generators and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Deterministic GPU training for a given seed. warn_only=True warns instead of
    # failing on ops without a deterministic kernel.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


configure_reproducibility(SEED)

# hyperparameters
training_epochs = TRAINING_EPOCHS
# LR warmup: 25% of total epochs.
warmup_epochs = int(round(training_epochs * 25 / 100.0))
# Concentration interval of the first augmentation stage (kappa ~ U[2, 5]; kappa = 2 is the
# identity map).
AUGMENT_KAPPA_RANGE = (2.0, 5.0)
SQUEEZE_AUG_PROB = args.squeeze_aug_prob
SQUEEZE_AUG_SMIN = args.squeeze_aug_smin
if not 0.0 <= SQUEEZE_AUG_PROB <= 1.0:
    raise ValueError(f"--squeeze_aug_prob must be in [0, 1], got {SQUEEZE_AUG_PROB}")
if not 0.0 < SQUEEZE_AUG_SMIN <= 1.0:
    raise ValueError(f"--squeeze_aug_smin must be in (0, 1], got {SQUEEZE_AUG_SMIN}")


def squeeze_anchor(curve):
    """Common point gamma of the second augmentation stage: one uniform draw inside the
    curve's own [min, max]. A constant curve falls back to its single level."""
    lo, hi = float(np.nanmin(curve)), float(np.nanmax(curve))
    return lo if hi <= lo else float(np.random.uniform(lo, hi))


TRAINING_NAME = f"{DISPLAY_MODEL_NAME}_seed{SEED}"

print("Training start: ", TRAINING_NAME)
print("Validation cutoffs: ", list(VALIDATION_CUTOFFS))
print("Squeeze augmentation: ",
      f"prob={SQUEEZE_AUG_PROB:g} (s ~ LogUniform[{SQUEEZE_AUG_SMIN:g}, 1])"
      if SQUEEZE_AUG_PROB > 0 else 'off')
print("Training epochs: ", training_epochs)
print("Warmup epochs: ", warmup_epochs)
print("Model emsize: ", MODEL_EMSIZE)
print("Model nlayers: ", MODEL_NLAYERS)
print("Model nhid: ", MODEL_NHID)
print("Model nhead: ", MODEL_NHEAD)
print("Initial learning rate: ", INIT_LR)
print("Weight decay: ", WEIGHT_DECAY)
print("Display model name: ", DISPLAY_MODEL_NAME)
print("Active learner ids: ", ACTIVE_LEARNER_IDS)

# Save paths
save_root = PROJECT_ROOT / 'save'
save_root.mkdir(exist_ok=True)
loss_root = save_root / 'train_val_loss'
loss_root.mkdir(exist_ok=True)
model_root = save_root / 'model'
model_root.mkdir(exist_ok=True)
checkpoint_path = model_root / TRAINING_NAME
checkpoint_path.mkdir(exist_ok=True)

# --------------------
# Load data
# --------------------
dataset_path = default_data_path()
split_path = default_split_path()

print(f"Dataset path: {dataset_path}")
print(f"Split path: {split_path}")

train_payload = load_lcdb_curve_subset(
    dataset_path,
    split_path,
    SEED,
    "train",
    include_train_curves=MODEL_HAS_T,
    include_learner_id=MODEL_HAS_L,
    learner_ids=ACTIVE_LEARNER_IDS,
)
val_payload = load_lcdb_curve_subset(
    dataset_path,
    split_path,
    SEED,
    "val",
    include_train_curves=MODEL_HAS_T,
    include_learner_id=MODEL_HAS_L,
    learner_ids=ACTIVE_LEARNER_IDS,
)

x1_lc_validation_acc = train_payload["val_curves"]
print(f"x1 lc_validation_acc (training set): {x1_lc_validation_acc.shape}")

x1_validationset = torch.from_numpy(val_payload["val_curves"]).float()
print(f"x1 lc_validation_acc (validation set): {tuple(x1_validationset.shape)}")

if MODEL_HAS_T:
    x3_lc_training_acc = train_payload["train_curves"]
    print(f"x3 lc_training_acc (training set): {x3_lc_training_acc.shape}")

    x3_validationset = torch.from_numpy(val_payload["train_curves"]).float()
    print(f"x3 lc_training_acc (validation set): {tuple(x3_validationset.shape)}")
else:
    x3_lc_training_acc = None

if MODEL_HAS_L:
    x2_lc_learner_id = train_payload["learner_ids"]
    print(f"x2 lc_learner_id (training set): {x2_lc_learner_id.shape}")
    x2_validationset = torch.from_numpy(
        learner_ids_to_onehot(val_payload["learner_ids"], L_DIM)
    ).float()
    print(f"x2 learner_onehot (validation set): {tuple(x2_validationset.shape)}")
else:
    x2_lc_learner_id = None
    x2_validationset = None

# --------------------
# Extract curves + stats
# --------------------
lcdb_curves, lcdb_curve_lengths = [], []
lcdb_valid_anchors, lcdb_valid_y = [], []
if MODEL_HAS_L:
    lcdb_curve_learner_id = []
if MODEL_HAS_T:
    lcdb_curve_traininfo, lcdb_valid_x_extra = [], []

for i in range(x1_lc_validation_acc.shape[0]):
    curve = x1_lc_validation_acc[i, :]
    valid_mask = ~np.isnan(curve)
    clen = int(np.count_nonzero(valid_mask))
    if clen > 0:
        lcdb_curves.append(curve)
        lcdb_curve_lengths.append(clen)
        anchors = np.arange(1, len(curve) + 1)[valid_mask]
        lcdb_valid_anchors.extend(anchors)
        vals = curve[valid_mask]
        lcdb_valid_y.extend(vals)
        if MODEL_HAS_L:
            curve_learner_id = float(x2_lc_learner_id[i])
            lcdb_curve_learner_id.append(curve_learner_id)
        if MODEL_HAS_T:
            extra_curve = x3_lc_training_acc[i, :]
            lcdb_curve_traininfo.append(extra_curve)
            lcdb_valid_x_extra.extend(extra_curve[valid_mask])

print(f"Training set size: {len(lcdb_curves)} curves")

def compute_global_stats(values, label):
    values = np.asarray(values)
    mean = torch.tensor(values.mean(), dtype=torch.float32)
    std = torch.tensor(values.std(ddof=0), dtype=torch.float32)
    print(f"{label}: mean={mean.item():.4f}, std={std.item():.4f}")
    return mean, std


global_mean_x, global_std_x = compute_global_stats(lcdb_valid_anchors, "Anchor statistics")
global_mean_y, global_std_y = compute_global_stats(lcdb_valid_y, "Y value statistics")

if MODEL_HAS_L:
    learner_counts = np.bincount(
        np.asarray(lcdb_curve_learner_id, dtype=np.int64),
        minlength=ACTIVE_NUM_LEARNERS,
    )
    print(f"Learner count per id: {learner_counts.tolist()}")

if MODEL_HAS_T:
    global_mean_x_extra, global_std_x_extra = compute_global_stats(
        lcdb_valid_x_extra, "Train-info statistics"
    )

# --------------------
# Buckets / criterion
# --------------------
# 1000 equal-frequency bins fitted on the generalization performance values of the training
# datasets only; the edges are stored with the checkpoint and reused for validation and test
# (Appendix A.2). The tiny Gaussian jitter breaks ties between identical values.
ys = []
for curve in lcdb_curves:
    ys.extend(curve)
ys = torch.FloatTensor(ys)
ys = torch.normal(ys, 1e-5)
bucket_limits = bar_distribution.get_bucket_limits(1000, ys=ys)
criterion = bar_distribution.FullSupportBarDistribution(bucket_limits)

# curve-length lookup
length_to_curve_ids = defaultdict(list)
for cid, clen in enumerate(lcdb_curve_lengths):
    length_to_curve_ids[int(clen)].append(cid)


# Training cutoff: curve length N ~ training curves, observed points n ~ U{0, ..., N-1}.
lcdb_seq_len_gen, lcdb_single_eval_pos_gen = lcdb_sampler(lcdb_curve_lengths, rng=np.random)

# z_T is read at the last observed anchor, so models with z_T need n >= 1.
if MODEL_HAS_T:
    _base_lcdb_single_eval_pos_gen = lcdb_single_eval_pos_gen
    lcdb_single_eval_pos_gen = lambda: max(1, _base_lcdb_single_eval_pos_gen())


# --------------------
# Dataloader factory
# --------------------
def make_get_batch(with_train_info=False, with_learner_prefix=False):
    # Number of context sources (z_L, z_T) of the model; see the note in get_batch.
    n_context_sources = int(with_learner_prefix) + int(with_train_info)

    def get_batch(batch_size, seq_len, single_eval_pos, device='cpu', **_):
        """One training batch: `batch_size` augmented curves of length `seq_len`, of which the
        first `single_eval_pos` points are observed."""
        if not (0 <= single_eval_pos <= seq_len):
            raise ValueError(
                f"single_eval_pos must satisfy 0<=p<=seq_len, got p={single_eval_pos}, seq_len={seq_len}"
            )

        x_dim = 2 if with_train_info else 1
        x = np.empty((batch_size, seq_len, x_dim), dtype=float)
        y = np.empty((batch_size, seq_len), dtype=float)
        l_onehot = (
            np.zeros((batch_size, L_DIM), dtype=np.float32) if with_learner_prefix else None
        )

        candidates = length_to_curve_ids.get(int(seq_len), [])
        if len(candidates) == 0:
            raise ValueError(f"No curves with raw length={seq_len}")
        cids = np.random.choice(candidates, batch_size, replace=True)

        for i, cid in enumerate(cids):
            curve = lcdb_curves[cid]
            t_curve = lcdb_curve_traininfo[cid] if with_train_info else None
            # One unused uniform draw per context source. The models of the paper were trained
            # with these draws in the random stream, so they are kept to reproduce every batch
            # of those runs exactly.
            for _ in range(n_context_sources):
                np.random.random()

            if with_learner_prefix:
                l_onehot[i, int(lcdb_curve_learner_id[cid])] = 1.0

            # First augmentation stage: one Beta-CDF warp per full curve, before the
            # observed/query split; the (generalization, training-performance) pair shares one map.
            warp = sample_curve_transform(kappa_range=AUGMENT_KAPPA_RANGE)
            curve = warp(curve)
            if with_train_info:
                t_curve = warp(t_curve)

            if SQUEEZE_AUG_PROB > 0 and np.random.random() < SQUEEZE_AUG_PROB:
                # Second stage: with probability rho, squeeze the transformed values toward a
                # common point gamma, y' = gamma + s * (y - gamma), s ~ LogUniform[smin, 1].
                # np.clip returns a fresh array and passes NaNs through, so the mask survives.
                s_sq = float(np.exp(np.random.uniform(np.log(SQUEEZE_AUG_SMIN), 0.0)))
                c_sq = squeeze_anchor(curve)
                curve = np.clip(c_sq + s_sq * (curve - c_sq), 0.0, 1.0)
                if with_train_info:
                    # The training-performance curve follows the same map, except that points
                    # at 1 stay exactly at 1 (the first stage keeps them exact as well).
                    t_sq = np.clip(c_sq + s_sq * (t_curve - c_sq), 0.0, 1.0)
                    t_curve = np.where(t_curve >= 1.0, 1.0, t_sq)

            valid_indices = np.where(~np.isnan(curve))[0]
            if len(valid_indices) != seq_len:
                raise ValueError(
                    f"Raw length mismatch after filtering NaNs: expected={seq_len}, got={len(valid_indices)}"
                )
            x[i, :, 0] = (valid_indices + 1).astype(float)
            if with_train_info:
                x[i, :, 1] = t_curve[valid_indices].astype(float)
            y[i, :] = curve[valid_indices].astype(float)

        x = torch.from_numpy(x).permute(1, 0, 2).to(device).float()
        y = torch.from_numpy(y).permute(1, 0).to(device).float()
        if with_learner_prefix:
            return (x, torch.from_numpy(l_onehot).to(device).float()), y
        return x, y

    return get_batch


get_batch_lcdb_real = make_get_batch(
    with_train_info=MODEL_HAS_T,
    with_learner_prefix=MODEL_HAS_L,
)
dataloader = build_lcpfn_dataloader(get_batch_lcdb_real)


# --- Input encoders (Figure 2): each is a z-score followed by a linear layer ---
l_embedding = None
t_embedding = None
y_enc_norm = (global_mean_y, global_std_y)

if MODEL_HAS_T:
    t_embedding = lambda out_dim: torch.nn.Sequential(
        Normalize(global_mean_x_extra, global_std_x_extra),
        torch.nn.Linear(1, out_dim),
    )

if MODEL_HAS_L:
    l_embedding = lambda out_dim: torch.nn.Linear(L_DIM, out_dim)


# --------------------
# Training config
# --------------------
validation_data_cfg = x1_validationset
if MODEL_HAS_L and MODEL_HAS_T:
    validation_meta_cfg = (x3_validationset, x2_validationset)
elif MODEL_HAS_L:
    validation_meta_cfg = x2_validationset
else:
    validation_meta_cfg = None
validation_period = 10

bptt_cfg = max(lcdb_curve_lengths)

num_features_cfg = 2 if MODEL_HAS_T else 1

config = dict(
    priordataloader_class=dataloader,
    criterion=criterion,
    x_main_encoder_generator=lambda out_dim: torch.nn.Sequential(
        Normalize(global_mean_x, global_std_x),
        torch.nn.Linear(1, out_dim),
    ),
    x_t_encoder_generator=t_embedding,
    x_l_encoder_generator=l_embedding,
    y_encoder_generator=lambda in_dim, out_dim: torch.nn.Sequential(
        Normalize(*y_enc_norm),
        torch.nn.Linear(in_dim, out_dim),
    ),
    emsize=MODEL_EMSIZE,
    nhid=MODEL_NHID,
    nlayers=MODEL_NLAYERS,
    nhead=MODEL_NHEAD,
    epochs=training_epochs,
    warmup_epochs=warmup_epochs,
    init_lr=INIT_LR,
    weight_decay=WEIGHT_DECAY,
    extra_prior_kwargs_dict={"num_features": num_features_cfg, "hyperparameters": {}},
    bptt=bptt_cfg,
    seq_len_gen=lcdb_seq_len_gen,
    single_eval_pos_gen=lcdb_single_eval_pos_gen,
    single_t_prefix=MODEL_HAS_T,
    use_register_prefix=MODEL_HAS_R,
    validation_data=validation_data_cfg,
    validation_meta_data=validation_meta_cfg,
    saving_validation_period=validation_period,
    validation_cutoffs=VALIDATION_CUTOFFS,
    checkpoint_path=checkpoint_path,
)

result = lcpfn_train(**config)


train_loss = np.asarray(result["train_loss_history"])
val_loss = np.asarray(result["validation_loss_history"])
val_mae = np.asarray(result["validation_mae_history"])
train_epochs = np.arange(1, len(train_loss) + 1, dtype=np.int64)
val_epochs = np.asarray(
    list(range(validation_period, training_epochs + 1, validation_period))[:len(val_loss)],
    dtype=np.int64,
)
if val_loss.size > 0:
    best_val_idx = int(np.argmin(val_loss))
    best_val_epoch = int(val_epochs[best_val_idx])
    best_val_loss = float(val_loss[best_val_idx])
    best_val_mae = float(val_mae[best_val_idx])
else:
    best_val_epoch = -1
    best_val_loss = np.nan
    best_val_mae = np.nan

loss_save_path = loss_root / f"{TRAINING_NAME}_loss.npz"

# Loss history (train_loss per epoch, val_loss = proxy validation loss every `validation_period`
# epochs) together with the settings of the run.
np.savez(
    loss_save_path,
    training_name=np.asarray(TRAINING_NAME),
    model=np.asarray(MODEL),
    backbone=np.asarray(args.backbone),
    display_model_name=np.asarray(DISPLAY_MODEL_NAME),
    run_name_suffix=np.asarray(normalize_run_name_suffix(args.run_name_suffix)),
    active_learner_ids=np.asarray(ACTIVE_LEARNER_IDS, dtype=np.int64),
    split_path=np.asarray(str(split_path)),
    seed=np.asarray(SEED),
    emsize=np.asarray(MODEL_EMSIZE, dtype=np.int64),
    nhid=np.asarray(MODEL_NHID, dtype=np.int64),
    nlayers=np.asarray(MODEL_NLAYERS, dtype=np.int64),
    nhead=np.asarray(MODEL_NHEAD, dtype=np.int64),
    init_lr=np.asarray(INIT_LR, dtype=np.float32),
    weight_decay=np.asarray(WEIGHT_DECAY, dtype=np.float32),
    augment_kappa_range=np.asarray(AUGMENT_KAPPA_RANGE, dtype=np.float32),
    squeeze_aug_prob=np.asarray(SQUEEZE_AUG_PROB, dtype=np.float32),
    squeeze_aug_smin=np.asarray(SQUEEZE_AUG_SMIN if SQUEEZE_AUG_PROB > 0 else np.nan, dtype=np.float32),
    validation_cutoffs=np.asarray(VALIDATION_CUTOFFS, dtype=np.int64),
    total_epochs=np.asarray(training_epochs),
    validation_period=np.asarray(validation_period),
    train_epochs=train_epochs,
    train_loss=train_loss,
    val_loss=val_loss,
    val_mae=val_mae,
    val_epochs=val_epochs,
    best_val_epoch=np.asarray(best_val_epoch, dtype=np.int64),
    best_val_loss=np.asarray(best_val_loss, dtype=np.float64),
    best_val_mae=np.asarray(best_val_mae, dtype=np.float64),
)

print(f"Saved loss data to {loss_save_path}")
