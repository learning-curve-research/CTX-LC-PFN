"""Learn-Optimize-Collect (paper Section 6, Table 1) with one requirement surrogate.

    python experiments/eval_loc.py --model CTX-LC-PFN --seed 0

--model selects the surrogate of the Learn step of Algorithm 1 (experiments/loc.py):
    pow_law_loc, mmf4               bootstrapped (B = 500) fits of the power law y = a x^b + c of
                                    the original LOC or of mmf4, smoothed by a Gaussian KDE ("KDE-GD")
    Real-LC-PFN, CTX-LC-PFN         our PFNs of size --backbone (default medium, as in the paper)
                                    with the upper bound of Eq. 2 ("GD")
    original_lcpfn                  the released LC-PFN with the same rule (needs `pip install lcpfn`)

One run covers seed S: the held-out curves of split S (dataset/loc_raw/lcdb11_seed<S>_test.csv)
and, for our PFNs, the checkpoint trained on split S. Every curve starts from the 10% observed
portion, and every target of the sweep is run with every round budget T. One CSV row per rollout
goes to save/evaluation/loc/runs/lcdb11_raw_<family>_seed<S>_pen<P>[_mmf4].csv, or, with
--curve_shard K N (every N-th curve from the K-th), to save/evaluation/loc/shards/;
experiments/pack_loc.py folds these files into the per-method files that analysis/loc_lcdb11.ipynb
reads.

The bootstrap random stream of the parametric surrogates starts at 20260522 + S and runs through
the rollouts of a run in order, so the shards are part of the configuration (the paper uses 12).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.runs import BACKBONES, checkpoint_path, load_checkpoint, run_name
from experiments.loc import (
    ROW_FIELDNAMES,
    BootstrapSurrogate,
    PFNSurrogate,
    build_v_star_grid,
    compute_cutoff_from_fraction,
    iter_local_curve_records,
    run_loc_rollout,
)

RESULT_DIR = PROJECT_ROOT / "save" / "evaluation" / "loc"
BOOTSTRAP_SEED = 20260522
# --model: (policy label in the result files, result family, suffix of the run name)
SURROGATES = {
    "pow_law_loc": ("LOC", "baselines_kdegd", ""),
    "mmf4": ("LOC (mmf4)", "baselines_kdegd", "_mmf4"),
    "Real-LC-PFN": ("Real-LC-PFN++ (GD)", "real_lc_pfn_r_gd", ""),
    "CTX-LC-PFN": ("CTX-LC-PFN (GD)", "ctx_lc_pfn_lt_gd", ""),
    "original_lcpfn": ("LC-PFN (GD)", "original_lcpfn_gd", ""),
}


def build_surrogate(args, device):
    """(surrogate, checkpoint path, display name) of --model."""
    if args.model in ("pow_law_loc", "mmf4"):
        return BootstrapSurrogate(args.model, args.num_bootstrap, BOOTSTRAP_SEED + args.seed), "", ""
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("The PFN surrogates need CUDA; pass --allow_cpu to run on the CPU.")
    if args.model == "original_lcpfn":
        from models.lcpfn import load_original_lcpfn

        net, source = load_original_lcpfn(device)
        return PFNSurrogate(args.model, net), str(source), "LC-PFN"
    name = run_name(args.model, args.backbone, args.run_name_suffix)
    path = checkpoint_path(name, args.seed, args.checkpoint_mode, args.epoch)
    return PFNSurrogate(args.model, load_checkpoint(path).to(device).eval()), str(path), name


def output_path(args) -> Path:
    """--out_csv, or the run file that experiments/pack_loc.py expects."""
    if args.out_csv:
        return Path(args.out_csv)
    _, family, suffix = SURROGATES[args.model]
    stem = f"lcdb11_raw_{family}_seed{args.seed}_pen{args.failure_penalty}{suffix}"
    if args.curve_shard is not None:
        return RESULT_DIR / "shards" / f"{stem}.shard{args.curve_shard[0]:02d}of{args.curve_shard[1]:02d}.csv"
    return RESULT_DIR / "runs" / f"{stem}.csv"


def rollout_row(rollout, *, record, cutoff, target_v, horizon_t, **fields) -> dict:
    """One CSV row (experiments.loc.ROW_FIELDNAMES) of a rollout."""
    seen, acc = record.seen, record.acc
    current_seen = float(seen[cutoff - 1])
    oracle_total = float(rollout["oracle_required_train_size"])
    oracle_reachable = int(rollout["oracle_reachable"])
    final_total = float(rollout["final_observed_train_size"])
    decisions = rollout["decisions"]
    first = decisions[0] if decisions else None
    meta = record.metadata
    return dict(
        fields,
        domain="LOC", task=f"lcdb11_seed{fields['seed']}_test",
        data_seed=meta["data_seed"], dataset_id=meta["dataset_id"], learner_id=meta["learner_id"],
        learner=meta["learner"], outer_seed=meta["outer_seed"], inner_seed=meta["inner_seed"],
        split_training_1_points=int(seen.size), split_training_0_points=0, n_points=int(seen.size),
        cutoff=int(cutoff), current_seen=current_seen,
        prefix_best_accuracy=float(np.max(acc[:cutoff])), full_best_accuracy=float(np.max(acc)),
        final_accuracy=float(acc[-1]), target_v=float(target_v), horizon_t=int(horizon_t),
        oracle_reachable=oracle_reachable, oracle_total=oracle_total, final_observed_total=final_total,
        pred_total_first_round=float(first.chosen_total_size if first else final_total),
        first_increment=float(first.first_increment if first else 0.0),
        first_round_success_probability=float(first.estimated_success_probability if first else float("nan")),
        first_round_objective=float(first.objective if first else float("nan")),
        first_round_bandwidth=float(first.bandwidth if first else float("nan")),
        first_round_finite_samples=int(first.finite_sample_count if first else 0),
        optimizer_all_converged=int(all(d.converged for d in decisions)) if decisions else 1,
        optimizer_mean_iterations=float(np.mean([d.iterations for d in decisions])) if decisions else 0.0,
        data_collected_ratio=final_total / oracle_total if oracle_reachable and oracle_total > 0 else float("nan"),
        # Cost ratio of the paper: excess data collected relative to the oracle requirement.
        additional_collected_ratio_minus_one=(
            (final_total - current_seen) / (oracle_total - current_seen) - 1.0
            if oracle_reachable and oracle_total > current_seen else float("nan")
        ),
        policy_success=int(rollout["policy_success"]), rounds_used=int(rollout["rounds_used"]),
        terminated_by_observed_hit=int(rollout["terminated_by_observed_hit"]),
        terminated_by_predicted_unreachable=int(rollout["terminated_by_predicted_unreachable"]),
        terminated_by_no_progress=0, fit_failed=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=list(SURROGATES))
    parser.add_argument("--seed", type=int, default=0, help="Split S: its held-out curves and, for our PFNs, its checkpoint.")
    parser.add_argument("--backbone", default="medium", choices=list(BACKBONES), help="Our PFNs: the --backbone of training.")
    parser.add_argument("--run_name_suffix", default="", help="Our PFNs: the --run_name_suffix of training, if any.")
    parser.add_argument("--checkpoint_mode", default="earlystop", choices=["earlystop", "final"])
    parser.add_argument("--epoch", type=int, default=None,
                        help="Our PFNs, --checkpoint_mode final. Default: the epochs of --backbone.")
    parser.add_argument("--failure_penalty", default="1e7", help="Penalty P for missing the target.")
    parser.add_argument("--horizon_t_values", type=int, nargs="+", default=[1, 3, 5], help="Round budgets T.")
    parser.add_argument("--cutoff_fraction", type=float, default=0.10, help="Initially observed portion of the curve.")
    parser.add_argument("--target_step", type=float, default=0.01, help="Step of the target sweep.")
    parser.add_argument("--target_stride", type=int, default=1)
    parser.add_argument("--cost_per_sample", type=float, default=1.0, help="Per-sample cost c.")
    parser.add_argument("--num_bootstrap", type=int, default=500, help="Parametric surrogates: bootstrap fits per round (B).")
    parser.add_argument("--curve_shard", type=int, nargs=2, metavar=("K", "N"), default=None,
                        help="Run only every N-th curve, starting at the K-th (0-based).")
    parser.add_argument("--gradient_max_iter", type=int, default=240)
    parser.add_argument("--gradient_learning_rates", type=float, nargs="+",
                        default=[0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500])
    parser.add_argument("--gradient_optimizer_methods", nargs="+", default=["momentum", "adam"])
    parser.add_argument("--gradient_tolerance", type=float, default=1e-5)
    parser.add_argument("--loc_data_dir", default="dataset/loc_raw", help="Directory of the LOC curve files.")
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--allow_cpu", action="store_true", help="Let the PFN surrogates run on the CPU.")
    args = parser.parse_args()
    if args.curve_shard is not None and not 0 <= args.curve_shard[0] < args.curve_shard[1]:
        raise ValueError(f"--curve_shard K N needs 0 <= K < N, got {args.curve_shard}.")
    if args.epoch is None:
        args.epoch = BACKBONES[args.backbone]["epochs"]

    policy = SURROGATES[args.model][0]
    out = output_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    surrogate, checkpoint, display_name = build_surrogate(args, device)
    loc_dir = Path(args.loc_data_dir) if Path(args.loc_data_dir).is_absolute() else PROJECT_ROOT / args.loc_data_dir
    records = iter_local_curve_records(loc_dir / f"lcdb11_seed{args.seed}_test.csv")
    surrogate.prepare(records)
    penalty = float(args.failure_penalty)
    gradient = dict(max_iter=args.gradient_max_iter, learning_rates=args.gradient_learning_rates,
                    optimizer_methods=args.gradient_optimizer_methods, tolerance=args.gradient_tolerance)
    fields = dict(policy=policy, model=args.model, seed=args.seed, checkpoint_path=checkpoint,
                  display_model_name=display_name, failure_penalty=penalty,
                  kde_bandwidth_grid=surrogate.bandwidth_label, decision_rule=surrogate.decision_rule)
    print(f"{policy}: {len(records)} curves of seed {args.seed}, P = {penalty:g} -> {out}")

    def rollout(record, context, cutoff, target_v, horizon_t):
        return run_loc_rollout(
            curve=record.acc, anchor_sizes=record.seen, initial_cutoff=cutoff, target_value=float(target_v),
            num_rounds=int(horizon_t), learn=surrogate.learner(context), cost_per_sample=args.cost_per_sample,
            failure_penalty=penalty, gradient=gradient,
        )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with out.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=ROW_FIELDNAMES, lineterminator="\n").writeheader()
    num_rows = 0
    for index, record in enumerate(records):
        if args.curve_shard is not None and index % args.curve_shard[1] != args.curve_shard[0]:
            continue
        cutoff = compute_cutoff_from_fraction(record.seen, args.cutoff_fraction)
        targets = build_v_star_grid(record.acc, cutoff, step=args.target_step, stride=args.target_stride)
        context = surrogate.curve_context(record)
        print(f"  curve {index + 1}/{len(records)}{record.label_suffix}: n={record.seen.size}, cutoff={cutoff}, targets={targets.size}")
        for target_v in targets:
            if surrogate.warmup:
                rollout(record, context, cutoff, target_v, 1)
            rows = []
            for horizon_t in args.horizon_t_values:
                synchronize()
                start = time.perf_counter()
                result = rollout(record, context, cutoff, target_v, horizon_t)
                synchronize()
                rows.append(rollout_row(result, record=record, cutoff=cutoff, target_v=target_v, horizon_t=horizon_t,
                                        rollout_elapsed_seconds=time.perf_counter() - start, **fields))
            # Written after every target, so an interrupted run keeps its finished rollouts.
            with out.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=ROW_FIELDNAMES, lineterminator="\n").writerows(rows)
            num_rows += len(rows)
    print(f"{num_rows} rollouts -> {out}")


if __name__ == "__main__":
    main()
