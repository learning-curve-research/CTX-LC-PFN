"""Training utilities: LCDB 1.1 curve loading, the curve augmentation, the batch loader and the
training loop.

Paper references (extended version, arXiv:2612.07730):
  * data splits                                  -- Appendix E.1
  * two-stage curve augmentation                 -- Section 4.1 and Appendix A.1
  * optimiser, schedule, proxy validation loss and early stopping
                                                 -- Appendix A.2
"""
import json
import math
from abc import ABCMeta, abstractmethod
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from dataset.lcdb11.meta_feature import resolve_lcdb11_learner_ids

from scipy.special import betainc as _betainc

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from models.bar_distribution import BarDistribution
from models.metric import eval_extrap_metrics
from models.transformer import TransformerModel

LEARNER = resolve_lcdb11_learner_ids()
NUM_LEARNERS = len(LEARNER)


def default_data_path() -> Path:
    return PROJECT_ROOT / "dataset" / "lcdb11" / "LCDB11_ER_265_26.hdf5"


def default_split_path() -> Path:
    """Dataset-level train / validation / test splits of LCDB 1.1 Curated, one line per seed
    (Appendix E.1)."""
    return PROJECT_ROOT / "dataset" / "lcdb11" / "dataset_splits.jsonl"


def resolve_learner_ids() -> list[int]:
    """Indices of the 15 learners of LCDB 1.1 Curated on the learner axis of the HDF5 array."""
    return resolve_lcdb11_learner_ids()


def _normalize_learner_ids(learner_ids=None) -> np.ndarray:
    if learner_ids is None:
        learner_ids = LEARNER
    learner_ids = np.asarray(learner_ids, dtype=np.int64)
    if learner_ids.ndim != 1 or learner_ids.size == 0:
        raise ValueError("learner_ids must be a non-empty 1D array.")
    if np.any(learner_ids < 0):
        raise ValueError(f"learner_ids must be non-negative, got {learner_ids.tolist()}")
    return learner_ids


def load_split_indices(split_path: str | Path, seed: int) -> dict[str, list[int]]:
    """Training / validation / test dataset indices of split ``seed`` (Appendix E.1). The
    indices address axis 0 of the LCDB 1.1 tensor; all learners and all curves of a dataset
    stay in the same split."""
    split_name = f"split_{seed}"
    with open(split_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if entry["name"] == split_name:
                return {
                    "train_idx": entry["train_idx"],
                    "val_idx": entry["val_idx"],
                    "test_idx": entry["test_idx"],
                }
    raise ValueError(f"{split_name} not found in {split_path}")


def learner_ids_to_onehot(learner_ids, num_learners: int = NUM_LEARNERS) -> np.ndarray:
    learner_ids = np.asarray(learner_ids, dtype=np.int64)
    return np.eye(num_learners, dtype=np.float32)[learner_ids]


def _read_error_rate_split(
    error_rate: h5py.Dataset,
    dataset_ids: np.ndarray,
    split_idx: int,
    learner_ids=None,
) -> np.ndarray:
    """Error-rate curves of one split index (0 = training, 1 = validation, 2 = test split of
    the underlying tabular dataset) from the LCDB 1.1 tensor
    ``error rate[dataset, learner, outer seed, inner seed, anchor, split]``."""
    learner_ids = _normalize_learner_ids(learner_ids)
    if error_rate.ndim != 6:
        raise ValueError(
            "Expected the LCDB 1.1 tensor (dataset, learner, outer, inner, anchor, split), "
            f"got shape {error_rate.shape}."
        )
    split_curves = error_rate[dataset_ids, :, :, :, :, split_idx][:, learner_ids]
    return np.asarray(split_curves, dtype=np.float32)


def load_lcdb_error_rate_tensors(
    dataset_path: str | Path,
    include_train_curves: bool = False,
    learner_ids=None,
) -> dict[str, np.ndarray | int | None]:
    """All curves of the given learners, without a dataset split: generalization performance
    ``val_curves`` (1 - validation error rate) and, optionally, training performance
    ``train_curves`` (1 - training error rate), each [dataset, learner, outer, inner, anchor]."""
    learner_ids = _normalize_learner_ids(learner_ids)
    with h5py.File(dataset_path, "r") as f:
        er = f["error rate"]
        n_datasets = int(er.shape[0])
        n_outer = int(er.shape[2])
        n_inner = int(er.shape[3])
        max_t = int(er.shape[4])
        dataset_ids = np.arange(n_datasets, dtype=np.int64)

        val_curves = 1.0 - _read_error_rate_split(
            er, dataset_ids, split_idx=1, learner_ids=learner_ids
        )

        train_curves = None
        if include_train_curves:
            train_curves = 1.0 - _read_error_rate_split(
                er, dataset_ids, split_idx=0, learner_ids=learner_ids
            )

    return {
        "val_curves": val_curves,
        "train_curves": train_curves,
        "n_outer": n_outer,
        "n_inner": n_inner,
        "max_t": max_t,
        "learner_ids": learner_ids,
    }


def load_lcdb_curve_subset(
    dataset_path: str | Path,
    split_path: str | Path,
    seed: int,
    subset: str,
    include_train_curves: bool = False,
    include_learner_id: bool = False,
    learner_ids=None,
) -> dict[str, np.ndarray]:
    """Curves of the training / validation / test datasets of split ``seed`` (Appendix E.1),
    flattened to [dataset * learner * outer * inner, anchor] in that row-major order.

    ``val_curves`` is the generalization performance (1 - validation error rate) that the
    model extrapolates; ``train_curves`` the training performance (1 - training error rate)
    behind the z_T token; ``learner_ids`` the position of each curve's learner in
    ``learner_ids`` (the z_L one-hot index)."""
    if subset not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported subset: {subset}")

    learner_ids = _normalize_learner_ids(learner_ids)
    split = load_split_indices(split_path, seed)
    dataset_ids = np.asarray(split[f"{subset}_idx"], dtype=np.int64)

    with h5py.File(dataset_path, "r") as f:
        er = f["error rate"]
        n_outer = int(er.shape[2])
        n_inner = int(er.shape[3])
        max_t = int(er.shape[4])

        sort_order = np.argsort(dataset_ids)
        restore_order = np.argsort(sort_order)
        dataset_ids_sorted = dataset_ids[sort_order]

        val_sorted = _read_error_rate_split(
            er,
            dataset_ids_sorted,
            split_idx=1,
            learner_ids=learner_ids,
        )
        val_subset = 1.0 - val_sorted[restore_order]

        train_subset = None
        if include_train_curves:
            train_sorted = _read_error_rate_split(
                er,
                dataset_ids_sorted,
                split_idx=0,
                learner_ids=learner_ids,
            )
            train_subset = 1.0 - train_sorted[restore_order]

    val_curves = val_subset.reshape(-1, max_t)
    payload = {
        "dataset_ids": dataset_ids,
        "val_curves": val_curves,
        "n_outer": n_outer,
        "n_inner": n_inner,
        "max_t": max_t,
        "selected_learner_ids": learner_ids,
    }

    if include_train_curves:
        payload["train_curves"] = train_subset.reshape(-1, max_t)

    if include_learner_id:
        compact_learner_ids = np.unravel_index(
            np.arange(val_curves.shape[0], dtype=np.int64),
            (len(dataset_ids), len(learner_ids), n_outer, n_inner),
        )[1].astype(np.int64)
        payload["learner_ids"] = compact_learner_ids

    return payload


class Normalize(nn.Module):
    """z-score with fixed statistics of the training curves, in front of each input encoder."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 1, -1))
        self.register_buffer("std", torch.tensor(std).view(1, 1, -1))

    def forward(self, x):
        return (x - self.mean) / (self.std + 1e-8)


class PriorDataLoader(DataLoader, metaclass=ABCMeta):
    @abstractmethod
    def __init__(
        self,
        num_steps,
        batch_size,
        eval_pos_seq_len_sampler,
        seq_len_maximum,
        device,
        **kwargs,
    ):
        """
        :param num_steps: number of steps per epoch.
        :param batch_size: number of datasets per batch.
        :param eval_pos_seq_len_sampler: callable returning (single_eval_pos, seq_len).
        :param kwargs: reserved for future compatibility.
        """
        pass


def build_lcpfn_dataloader(get_batch_method_):
    class DL(PriorDataLoader):
        get_batch_method = get_batch_method_

        def __init__(self, num_steps, **get_batch_kwargs):
            self.num_steps = num_steps
            self.get_batch_kwargs = get_batch_kwargs
            self.num_features = get_batch_kwargs.get("num_features", None)

        @staticmethod
        def gbm(*args, eval_pos_seq_len_sampler, **kwargs):
            single_eval_pos, seq_len = eval_pos_seq_len_sampler()
            kwargs["single_eval_pos"] = single_eval_pos
            kwargs["seq_len"] = seq_len
            batch = get_batch_method_(*args, **kwargs)
            if len(batch) != 2:
                raise ValueError(
                    f"Current get_batch contract expects (x,y), got len={len(batch)}"
                )
            x, y = batch
            return (x, y), y, single_eval_pos

        def __len__(self):
            return self.num_steps

        def __iter__(self):
            return iter(self.gbm(**self.get_batch_kwargs) for _ in range(self.num_steps))

    return DL

def get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1
):
    """Cosine annealing with a linear warmup, stepped once per epoch (Appendix A.2)."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(
            0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        )

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def sample_curve_transform(rng=np.random, kappa_range=(2.0, 5.0), mu_range=(0.0, 1.0)):
    """First stage of the curve augmentation (Section 4.1): ``y' = F_Beta(y; mu, kappa)``, the
    Beta-CDF transform of Athanasiadis et al. (arXiv:2508.19733), returned as a reusable callable.

    One map is drawn per training curve and applied to every curve it covers: the generalization
    curve, and for models with z_T also its training performance curve, so that the gap seen by
    the z_T token stays consistent. NaN padding passes through untouched.

    The Beta *mode* ``mu`` is drawn uniformly in ``mu_range`` (default [0, 1]) and the
    *concentration* ``kappa`` uniformly in ``kappa_range`` (default [2, 5]). The map is
    monotone, rank preserving and fixes 0 and 1. It uses the mode/concentration
    parametrization ``alpha = mu*(kappa-2)+1``, ``beta = (1-mu)*(kappa-2)+1``
    (``kappa = 2`` is the identity).

        warp = sample_curve_transform()
        curve, t_curve = warp(curve), warp(t_curve)
    """
    mu = rng.uniform(mu_range[0], mu_range[1])
    kappa = rng.uniform(kappa_range[0], kappa_range[1])
    alpha = mu * (kappa - 2.0) + 1.0
    beta = (1.0 - mu) * (kappa - 2.0) + 1.0
    return lambda y: _betainc(alpha, beta, np.clip(y, 0.0, 1.0))


def lcdb_sampler(lengths, rng=np.random):
    """Training cutoffs (Section 3.1): draw a curve length N from the training curves and the
    number of observed points n uniformly from {0, ..., N-1}. Returns the two callables
    (seq_len, single_eval_pos) the dataloader expects; one draw serves one batch."""
    lengths = np.array(lengths, dtype=np.int64)
    if lengths.ndim != 1 or lengths.size == 0:
        raise ValueError("lengths must be a non-empty 1D array.")

    pending = None

    def sample():
        nonlocal pending
        L = int(rng.choice(lengths))
        p = int(rng.randint(L))
        pending = (p, L)

    def single_eval_pos():
        if pending is None:
            sample()
        return int(pending[0])

    def seq_len():
        nonlocal pending
        if pending is None:
            sample()
        L = int(pending[1])
        pending = None
        return L

    return seq_len, single_eval_pos


def lcpfn_train(
    priordataloader_class,
    criterion,
    x_main_encoder_generator,
    x_t_encoder_generator = None,
    x_l_encoder_generator = None,
    y_encoder_generator = None,
    emsize=512,
    nhid=512*2,   # emsize * 2
    nlayers=6,
    nhead=512//128,    # emsize //128
    dropout=0.2,
    epochs=1000,
    steps_per_epoch=100,
    batch_size=100,
    bptt=10,
    init_lr=1e-4,
    weight_decay=0.0,
    warmup_epochs=250,
    extra_prior_kwargs_dict={},
    scheduler=get_cosine_schedule_with_warmup,
    single_eval_pos_gen=None,
    seq_len_gen=None,
    validation_data = None,
    validation_meta_data = None,
    saving_validation_period=10,
    validation_cutoffs=(4, 8, 12, 16),
    checkpoint_path=None,
    **model_extra_args,
):
    """Training loop (Appendix A.2).

    100 steps per epoch with batch size 100, Adam (AdamW when ``weight_decay > 0``), gradient
    clipping at 1.0, linear warmup then cosine annealing. Every ``saving_validation_period``
    epochs the proxy validation loss is evaluated: the validation NLL averaged over the
    prediction points at each of the fixed ``validation_cutoffs`` (number of held-out last
    anchors, N - n in {4, 8, 12, 16}) and then over the cutoffs. The checkpoint with the
    lowest proxy validation loss is saved as ``model_earlystop_best.pth`` (early stopping);
    the last epoch is saved as ``model_epoch<E>.pth``.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    validation_cutoffs = tuple(sorted({int(c) for c in validation_cutoffs}))
    if len(validation_cutoffs) == 0 or any(c <= 0 for c in validation_cutoffs):
        raise ValueError(
            f"validation_cutoffs must be a non-empty set of positive cutoffs, got {list(validation_cutoffs)}."
        )
    validation_cutoff_label = ",".join(str(c) for c in validation_cutoffs)
    single_eval_pos_gen = (
        single_eval_pos_gen
        if callable(single_eval_pos_gen)
        else lambda: single_eval_pos_gen
    )

    def eval_pos_seq_len_sampler():
        single_eval_pos = single_eval_pos_gen()
        current_bptt = seq_len_gen() if callable(seq_len_gen) else bptt
        return single_eval_pos, current_bptt

    dl = priordataloader_class(
        num_steps=steps_per_epoch,
        batch_size=batch_size,
        eval_pos_seq_len_sampler=eval_pos_seq_len_sampler,
        seq_len_maximum=bptt,
        device=device,
        **extra_prior_kwargs_dict,
    )

    x_main_embedding = x_main_encoder_generator(emsize)
    x_t_embedding = (
        x_t_encoder_generator(emsize) 
        if x_t_encoder_generator 
        else None
    )
    x_l_embedding = (
        x_l_encoder_generator(emsize)
        if x_l_encoder_generator
        else None
    )

    if not isinstance(criterion, BarDistribution):
        raise TypeError(f"LC-PFN train expects BarDistribution criterion, got {criterion.__class__.__name__}")
    n_out = criterion.num_bars

    model = TransformerModel(
        x_main_embedding,
        x_t_embedding,
        x_l_embedding,
        n_out,
        emsize,
        nhead,
        nhid,
        nlayers,
        dropout,
        y_embedding=y_encoder_generator(1, emsize),
        **model_extra_args,
    )

    model.criterion = criterion
    print(f"Using a Transformer with {sum(p.numel() for p in model.parameters())/1000/1000:.{2}f} M parameters")
    print(f"Validation cutoffs: {list(validation_cutoffs)}")

    model.to(device)

    # Decoupled decay (AdamW) when weight_decay > 0; plain Adam otherwise.
    if weight_decay and weight_decay > 0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=init_lr, weight_decay=weight_decay)
    scheduler = scheduler(optimizer, warmup_epochs, epochs)

    total_loss = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    list_losses = []
    list_validation_losses = []
    list_validation_maes = []
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for data, targets, single_eval_pos in dl:
                output = model(
                    tuple(e.to(device) if torch.is_tensor(e) else e for e in data)
                    if isinstance(data, tuple)
                    else data.to(device),
                    single_eval_pos=single_eval_pos,
                )
                if single_eval_pos is not None:
                    targets = targets[single_eval_pos:]
                losses = criterion(output, targets).view(*output.shape[0:2])
                loss = losses.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                try:
                    optimizer.step()
                except Exception:
                    print("Invalid optimization step encountered")
                optimizer.zero_grad()
                if not torch.isnan(loss):
                    total_loss += loss.cpu().detach()
            total_loss = total_loss / steps_per_epoch
            list_losses.append(total_loss.item())

            if epoch % saving_validation_period == 0:
                model.eval()

                # Proxy validation loss: NLL at each fixed cutoff, then the mean over cutoffs.
                eval_results = {
                    cutoff: eval_extrap_metrics(
                        model,
                        validation_data,
                        validation_meta_data,
                        num_last_anchor=cutoff,
                        verbose=False,
                        metrics_mode="nll",
                    )
                    for cutoff in validation_cutoffs
                }

                avg_nll_mean = np.mean([eval_results[cutoff]["avg_nll"] for cutoff in validation_cutoffs])
                avg_mae_mean = np.mean([eval_results[cutoff]["avg_mae"] for cutoff in validation_cutoffs])
                list_validation_losses.append(avg_nll_mean)
                list_validation_maes.append(avg_mae_mean)

                if checkpoint_path is not None and avg_nll_mean < best_val_loss:
                    best_val_loss = avg_nll_mean
                    best_epoch = epoch
                    best_alias_ckpt_path = f"{checkpoint_path}/model_earlystop_best.pth"
                    torch.save(model.to("cpu"), best_alias_ckpt_path)
                    print(
                        f"Best validation checkpoint updated at {best_alias_ckpt_path} "
                        f"(avg NLL={avg_nll_mean:.4f})"
                    )
                    model.to(device)

                model.train()

            if epoch % saving_validation_period == 0:
                print(
                    f"[Epoch {epoch:03d}] "
                    f"lr: {scheduler.get_last_lr()[0]:10.8f} | "
                    f"train NLL: {total_loss:.4f} | "
                    f"validation[{validation_cutoff_label}] NLL: {avg_nll_mean:.4f}"
                )
            else:
                print(
                    f"[Epoch {epoch:03d}] "
                    f"lr: {scheduler.get_last_lr()[0]:10.8f} | "
                    f"train NLL: {total_loss:.4f} | "
                )
            scheduler.step()
    except KeyboardInterrupt:
        pass

    if best_epoch > 0:
        print(f"Best validation epoch: {best_epoch} (avg NLL={best_val_loss:.4f})")
    else:
        print("No validation checkpoint was saved during training.")

    if checkpoint_path is not None:
        last_epoch = epoch if "epoch" in locals() else 0
        final_ckpt_path = f"{checkpoint_path}/model_epoch{last_epoch}.pth"
        torch.save(model.to("cpu"), final_ckpt_path)
        print(f"Final model saved to {final_ckpt_path}")

    return {
        "final_train_loss": total_loss,
        "model": model.to("cpu"),
        "dataloader": dl,
        "train_loss_history": list_losses,
        "validation_loss_history": list_validation_losses,
        "validation_mae_history": list_validation_maes,
        "best_validation_epoch": best_epoch,
        "best_validation_loss": best_val_loss if best_epoch > 0 else float("nan"),
    }
