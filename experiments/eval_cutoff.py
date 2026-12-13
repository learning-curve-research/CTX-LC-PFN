"""Extrapolation benchmark (paper Section 5): one model on the held-out curves of every split.

    python experiments/eval_cutoff.py --model CTX-LC-PFN --backbone large

--model selects what is evaluated:
    Real-LC-PFN, CTX-LC-PFN, CTX-LC-PFN-L   our trained checkpoints of size --backbone (default medium)
    original_lcpfn   the released LC-PFN (needs `pip install lcpfn`, version 0.1.3 in the paper)
    last1            the last observed value as the mean of a truncated Gaussian over the PFN bins
    mmf4             the parametric curve mmf4 fitted to the observed prefix, the same way
    chronos-2        Chronos-2 without fine-tuning (needs `pip install chronos-forecasting`, 2.3.1)

For every seed s, the model is evaluated on the validation or test datasets of split s (Appendix
E.1). A cutoff K holds out the last K anchors of every curve: the model observes the first N - K
anchors and predicts the remaining ones (Section 3.1); the default cutoffs 2, 4, ..., 20 are the
ten observed portions of the paper. The metrics (Appendix F.1) are those of models/metric.py
for the PFNs and of the baseline modules of models/ for the other baselines.

Output: save/evaluation/extrap_heavy/eval_cutoffs_<eval_set>_<name>.npz with every metric as an
array of shape (cutoff, seed); <name> is the run name of a trained model, <model>-<backbone> (plus
`_earlystop` for the early-stopped checkpoint), or original_lcpfn, last1_truncnorm_bins, mmf4, chronos-2.

The mmf4 fits are slow. They are seeded per split, so the seeds can also run as separate
processes, `--seeds s --out_npz save/evaluation/extrap_heavy/eval_cutoffs_test_mmf4_seed<s>.npz`,
whose files `--merge` then combines.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.metric import eval_extrap_metrics
from models.runs import (
    BACKBONES, LEARNER_MODELS, MODELS, TRAININFO_MODELS, checkpoint_path, load_checkpoint,
    normalize_run_name_suffix, run_name,
)
from models.train import load_lcdb_error_rate_tensors, resolve_learner_ids

BASELINES = ("original_lcpfn", "last1", "mmf4", "chronos-2")
DATA_PATH = PROJECT_ROOT / "dataset" / "lcdb11" / "LCDB11_ER_265_26.hdf5"
SPLIT_PATH = PROJECT_ROOT / "dataset" / "lcdb11" / "dataset_splits.jsonl"
RESULT_DIR = PROJECT_ROOT / "save" / "evaluation" / "extrap_heavy"
# The bin jitter of last1 and the bins and fits of mmf4 for split s are seeded with SEED_STRIDE * s.
SEED_STRIDE = 1_000_000


def f32(values):
    return np.asarray(values, dtype=np.float32)


def binned_metrics(result):
    """The metrics of the baselines' evaluation tuples (models/last1.py, parametric.py,
    chronos2.py): (avg_rmsle, rmsle_list, avg_mse, mse_list, avg_nll, nll_list, avg_msce,
    avg_pinball, avg_mae, mae_list, avg_mase, mase_list, avg_mae_x, mae_x_list, ...)."""
    return dict(
        avg_rmsle=result[0], avg_mse=result[2], avg_nll=result[4], avg_msce=result[6],
        avg_pinball=result[7], avg_mae=result[8], avg_mase=result[10], avg_mae_x=result[12],
        counts=len(result[1]),
        all_nll=f32(result[5]), all_mae=f32(result[9]), all_mase=f32(result[11]), all_mae_x=f32(result[13]),
    )


# ── the evaluated models ─────────────────────────────────────────────────────────────────────
# Each has a result-file `name`, its own `meta` data, `for_seed(seed, split, data)` returning the
# state of one split (and per-seed arrays to store), and `evaluate(state, K)` returning the
# metrics of one cutoff.

class PFN:
    """Our trained checkpoints (one per seed) or the released LC-PFN (one checkpoint)."""

    def __init__(self, args, device):
        self.args, self.device = args, device
        if args.model == "original_lcpfn":
            from models.lcpfn import load_original_lcpfn

            self.net, source = load_original_lcpfn(device)
            self.name = "original_lcpfn"
            self.meta = dict(display_model_name="LC-PFN", training_display_model_name="LC-PFN",
                             model_name=self.name, model=self.name, official_weight_source=source)
        else:
            self.net = None
            self.run = run_name(args.model, args.backbone, args.run_name_suffix)
            self.name = self.run + ("_earlystop" if args.checkpoint_mode == "earlystop" else "")
            self.meta = dict(display_model_name=self.run, training_display_model_name=self.run,
                             model_name=args.model, model=args.model, backbone=args.backbone,
                             run_name_suffix=normalize_run_name_suffix(args.run_name_suffix),
                             epoch=np.array(args.epoch, dtype=np.int32), checkpoint_mode=args.checkpoint_mode)

    def for_seed(self, seed, split, data):
        idx = split[f"{self.args.eval_set}_idx"]
        curves = torch.from_numpy(data["val"][idx].reshape(-1, data["max_t"])).float()
        # Context of the curves, ordered (dataset, learner, outer, inner) like `curves`.
        n_learners, n_outer, n_inner = data["val"].shape[1:4]
        learner = np.broadcast_to(np.arange(n_learners).reshape(1, -1, 1, 1), (len(idx), n_learners, n_outer, n_inner))
        onehot = torch.from_numpy(np.eye(n_learners, dtype=np.float32)[learner.reshape(-1)]).float()
        context = None
        if self.args.model in TRAININFO_MODELS:
            context = (torch.from_numpy(data["train"][idx].reshape(-1, data["max_t"])).float(), onehot)
        elif self.args.model in LEARNER_MODELS:
            context = onehot
        net = self.net
        if net is None:
            path = checkpoint_path(self.run, seed, self.args.checkpoint_mode, self.args.epoch)
            net = load_checkpoint(path).to(self.device).eval()
        return (net, curves, context), {}

    def evaluate(self, state, num_last_anchor):
        net, curves, context = state
        m = eval_extrap_metrics(
            model=net, test_data=curves, meta_data=context, num_last_anchor=num_last_anchor,
            max_batch_size=self.args.max_batch_size, verbose=False,
            conf_bins=self.args.num_quantile_levels, return_rank_summary=True,
        )
        out = {f"avg_{k}": m[f"avg_{k}"] for k in ("rmsle", "mse", "nll", "msce", "pinball", "mae", "mase", "mae_x", "last_mae")}
        out["counts"] = len(m["rmsle_list"])
        out.update(
            all_nll=f32(m["nll_list"]), all_mae=f32(m["mae_list"]), all_mase=f32(m["mase_list"]),
            all_mae_x=f32(m["x_mae_list"]), all_last_mae=f32(m["last_mae_list"]),
            all_curve_idx=np.asarray(m["curve_idx"], dtype=np.int64),
            all_query_offset=np.asarray(m["query_offset"], dtype=np.int64),
        )
        return out


class Last1:
    """last1 (models/last1.py); the Gaussian scales and the bins come from the training datasets."""

    name = "last1_truncnorm_bins"

    def __init__(self, args, device):
        from models.parametric import BAR_PROB_EPS, BIN_NOISE_STD, NUM_BARS

        self.args, self.device = args, device
        self.meta = dict(model_name=self.name, num_bars=np.array(NUM_BARS, dtype=np.int32),
                         bin_noise_std=np.array(BIN_NOISE_STD, dtype=np.float32),
                         bar_prob_eps=np.array(BAR_PROB_EPS, dtype=np.float32),
                         bin_seed=np.array(0, dtype=np.int32), predictive_distribution="truncnorm_frequency_bins")

    def for_seed(self, seed, split, data):
        from models.parametric import BIN_NOISE_STD, NUM_BARS, build_frequency_bar_criterion

        train = data["val"][split["train_idx"]].reshape(-1, data["max_t"])
        test = data["val"][split[f"{self.args.eval_set}_idx"]].reshape(-1, data["max_t"])
        criterion = build_frequency_bar_criterion(train, NUM_BARS, BIN_NOISE_STD, seed=SEED_STRIDE * int(seed))
        to_torch = lambda a: torch.from_numpy(a).float().to(self.device)
        state = dict(criterion=criterion, train=to_torch(train), test=to_torch(test))
        return state, dict(bucket_limits=criterion.borders.detach().cpu().numpy().astype(np.float32))

    def evaluate(self, state, num_last_anchor):
        from models.last1 import eval_last1_binned_truncnorm, fit_sigma_last1
        from models.parametric import BAR_PROB_EPS

        sigma, points = fit_sigma_last1(state["train"], num_last_anchor, max_batch_size=self.args.max_batch_size, verbose=False)
        out = binned_metrics(eval_last1_binned_truncnorm(
            state["test"], num_last_anchor, sigma, state["criterion"],
            num_quantile_levels=self.args.num_quantile_levels, max_batch_size=self.args.max_batch_size,
            verbose=False, prob_eps=BAR_PROB_EPS,
        ))
        return dict(out, sigma=sigma, sigma_points=points)


class Mmf4:
    """mmf4 (models/parametric.py); the Gaussian scales and the bins come from the training datasets."""

    name = "mmf4"

    def __init__(self, args, device):
        from models.parametric import BAR_PROB_EPS, BIN_NOISE_STD, NUM_BARS, REP

        self.args = args
        self.meta = dict(model_name=self.name, model_id=self.name, num_bars=np.array(NUM_BARS, dtype=np.int32),
                         bin_noise_std=np.array(BIN_NOISE_STD, dtype=np.float32),
                         bar_prob_eps=np.array(BAR_PROB_EPS, dtype=np.float32),
                         predictive_distribution="truncnorm_frequency_bins",
                         rep=np.array(REP, dtype=np.int32), fit_seed=np.array(0, dtype=np.int32))

    def for_seed(self, seed, split, data):
        from models.parametric import BIN_NOISE_STD, NUM_BARS, build_frequency_bar_criterion

        train = data["val"][split["train_idx"]].reshape(-1, data["max_t"])
        test = data["val"][split[f"{self.args.eval_set}_idx"]].reshape(-1, data["max_t"])
        fit_seed = SEED_STRIDE * int(seed)
        criterion = build_frequency_bar_criterion(train, NUM_BARS, BIN_NOISE_STD, seed=fit_seed)
        state = dict(criterion=criterion, train=train, test=test, fit_seed=fit_seed)
        return state, dict(bucket_limits=criterion.borders.detach().cpu().numpy().astype(np.float32))

    def evaluate(self, state, num_last_anchor):
        from models.parametric import BAR_PROB_EPS, REP, eval_parametric_binned_truncnorm, fit_sigma_parametric

        sigma, points, sigma_fails_init, sigma_fails_fit, fit_count = fit_sigma_parametric(
            state["train"], num_last_anchor, model_id=self.name, rep=REP,
            max_batch_size=self.args.max_batch_size, verbose=False, fit_seed=state["fit_seed"],
        )
        result = eval_parametric_binned_truncnorm(
            state["test"], num_last_anchor, self.name, sigma, state["criterion"], rep=REP,
            num_quantile_levels=self.args.num_quantile_levels, max_batch_size=self.args.max_batch_size,
            verbose=False, fit_seed=state["fit_seed"], prob_eps=BAR_PROB_EPS,
        )
        return dict(binned_metrics(result), avg_fails_init=result[14], avg_fails_fit=result[15],
                    sigma=sigma, sigma_points=points, sigma_fit_counts=fit_count,
                    sigma_avg_fails_init=sigma_fails_init, sigma_avg_fails_fit=sigma_fails_fit)


class Chronos2:
    """Chronos-2 (models/chronos2.py)."""

    def __init__(self, args, device):
        from models.chronos2 import CHRONOS_MODEL, MIN_INTERVAL_WIDTH, load_chronos2

        self.args = args
        self.pipeline, self.levels = load_chronos2()
        self.name = CHRONOS_MODEL.rstrip("/").split("/")[-1]
        self.meta = dict(model_name=self.name, chronos_model=CHRONOS_MODEL,
                         density_quantile_levels=np.array(self.levels, dtype=np.float32),
                         min_interval_width=np.array(MIN_INTERVAL_WIDTH, dtype=np.float32),
                         predictive_distribution="chronos2_native_piecewise_quantile",
                         nll_stabilizer="min_knot_separation", range_transform="logit")

    def for_seed(self, seed, split, data):
        test = data["val"][split[f"{self.args.eval_set}_idx"]].reshape(-1, data["max_t"])
        return torch.from_numpy(test).float(), {}

    def evaluate(self, curves, num_last_anchor):
        from models.chronos2 import MIN_INTERVAL_WIDTH, eval_chronos_native

        result = eval_chronos_native(
            self.pipeline, curves, num_last_anchor, self.levels,
            num_quantile_levels=self.args.num_quantile_levels, min_interval_width=MIN_INTERVAL_WIDTH, verbose=False,
        )
        return dict(binned_metrics(result), avg_last_mae=result[14])


EVALUATORS = {**{m: PFN for m in MODELS}, "original_lcpfn": PFN, "last1": Last1, "mmf4": Mmf4, "chronos-2": Chronos2}


# ── results ──────────────────────────────────────────────────────────────────────────────────

class Results:
    """Metrics of shape (cutoff, seed): floats (NaN where missing), counts, per-point arrays
    (`all_*`, object arrays), per-horizon vectors padded to the largest cutoff, and per-seed arrays."""

    def __init__(self, num_cutoffs, num_seeds, max_horizon):
        self.shape, self.max_horizon, self.arrays = (num_cutoffs, num_seeds), max_horizon, {}

    def put(self, cutoff_idx, seed_idx, metrics):
        for key, value in metrics.items():
            if key not in self.arrays:
                if key.startswith("all_"):
                    self.arrays[key] = np.empty(self.shape, dtype=object)
                elif isinstance(value, np.ndarray):
                    padded = self.shape + (self.max_horizon,)
                    self.arrays[key] = (np.full(padded, np.nan) if value.dtype.kind == "f"
                                        else np.zeros(padded, dtype=value.dtype))
                elif isinstance(value, (int, np.integer)):
                    self.arrays[key] = np.zeros(self.shape, dtype=np.int64)
                else:
                    self.arrays[key] = np.full(self.shape, np.nan)
            array = self.arrays[key]
            if array.ndim == 3:
                array[cutoff_idx, seed_idx, :len(value)] = value
            else:
                array[cutoff_idx, seed_idx] = value

    def put_seed(self, seed_idx, arrays):
        for key, value in arrays.items():
            if key not in self.arrays:
                self.arrays[key] = np.full((self.shape[1], len(value)), np.nan, dtype=np.float32)
            self.arrays[key][seed_idx] = value


def merge_seed_files(paths, out):
    """Combine result files of single seeds into one file with the usual (cutoff, seed) layout."""
    parts = [np.load(path, allow_pickle=True) for path in paths]
    merged = {}
    for key in parts[0].files:
        arrays = [part[key] for part in parts]
        if key in ("seeds", "bucket_limits"):
            merged[key] = np.concatenate(arrays, axis=0)
        elif key.startswith(("avg_", "all_", "sigma", "counts")):
            merged[key] = np.concatenate(arrays, axis=1)
        elif all(np.array_equal(arrays[0], a) for a in arrays[1:]):
            merged[key] = arrays[0]
        else:
            raise ValueError(f"{key} differs between the files.")
    np.savez_compressed(out, **merged)


def result_name(args):
    if args.model in MODELS:
        name = run_name(args.model, args.backbone, args.run_name_suffix)
        return name + ("_earlystop" if args.checkpoint_mode == "earlystop" else "")
    return {"original_lcpfn": "original_lcpfn", "last1": "last1_truncnorm_bins", "mmf4": "mmf4", "chronos-2": "chronos-2"}[args.model]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS + BASELINES)
    parser.add_argument("--backbone", default="medium", choices=list(BACKBONES), help="Our models: the --backbone of training.")
    parser.add_argument("--run_name_suffix", default="", help="Our models: the --run_name_suffix of training, if any.")
    parser.add_argument("--checkpoint_mode", default="earlystop", choices=["earlystop", "final"],
                        help="Our models: the early-stopped checkpoint (default) or the one after --epoch epochs.")
    parser.add_argument("--epoch", type=int, default=None,
                        help="Our models, --checkpoint_mode final. Default: the epochs of --backbone.")
    parser.add_argument("--eval_set", default="test", choices=["val", "test"])
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                        help="Numbers K of held-out last anchors.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--num_quantile_levels", type=int, default=15,
                        help="Number m of quantile levels j / (m + 1) for quantile loss and MSCE.")
    parser.add_argument("--max_batch_size", type=int, default=None)
    parser.add_argument("--out_npz", default=None)
    parser.add_argument("--merge", action="store_true",
                        help="Combine the files eval_cutoffs_<eval_set>_<name>_seed<s>.npz of --seeds instead of evaluating.")
    args = parser.parse_args()
    if args.epoch is None:
        args.epoch = BACKBONES[args.backbone]["epochs"]

    name = result_name(args)
    out = Path(args.out_npz) if args.out_npz else RESULT_DIR / f"eval_cutoffs_{args.eval_set}_{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge:
        paths = [out.parent / f"eval_cutoffs_{args.eval_set}_{name}_seed{s}.npz" for s in args.seeds]
        merge_seed_files(paths, out)
        print(f"Merged {len(paths)} files into {out}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    learner_ids = resolve_learner_ids()
    evaluator = EVALUATORS[args.model](args, device)
    tensors = load_lcdb_error_rate_tensors(DATA_PATH, include_train_curves=args.model in TRAININFO_MODELS,
                                           learner_ids=learner_ids)
    data = dict(val=tensors["val_curves"], train=tensors["train_curves"], max_t=tensors["max_t"])
    with open(SPLIT_PATH) as f:
        splits = {entry["name"]: entry for entry in map(json.loads, f)}
    print(f"{args.model} -> {out} ({device}; seeds {args.seeds}, cutoffs {args.cutoffs})")

    results = Results(len(args.cutoffs), len(args.seeds), max(args.cutoffs))
    for seed_idx, seed in enumerate(args.seeds):
        state, seed_arrays = evaluator.for_seed(seed, splits[f"split_{seed}"], data)
        results.put_seed(seed_idx, seed_arrays)
        for cutoff_idx, num_last_anchor in enumerate(args.cutoffs):
            metrics = evaluator.evaluate(state, num_last_anchor)
            results.put(cutoff_idx, seed_idx, metrics)
            print(f"  seed {seed}  K={num_last_anchor:2d} | NLL {metrics['avg_nll']:.4f}  quantile loss "
                  f"{metrics['avg_pinball']:.4f}  MSCE {metrics['avg_msce']:.4f}  MAE {metrics['avg_mae']:.4f}  "
                  f"curves {metrics['counts']}")

    meta = dict(
        evaluator.meta, cutoffs=np.array(args.cutoffs, dtype=np.int32), seeds=np.array(args.seeds, dtype=np.int32),
        eval_set=args.eval_set, num_quantile_levels=np.array(args.num_quantile_levels, dtype=np.int32),
        learners=np.asarray(learner_ids, dtype=np.int32), learner_set="clean",
        active_learner_ids=np.asarray(learner_ids, dtype=np.int32), split_path=str(SPLIT_PATH),
    )
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in meta.items()}, **results.arrays)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
