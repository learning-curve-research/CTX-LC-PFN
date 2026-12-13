"""Export the LOC evaluation curves from the LCDB 1.1 tensor (paper Sec. 6.1).

For every seed S, the curves of the held-out test datasets of split S (all 15 learners) are
written to ``dataset/loc_raw/lcdb11_seed{S}_test.csv`` in long format, one row per (curve,
anchor): one raw curve per dataset-learner pair, that of its first outer and inner split, with
``outer_seed`` / ``inner_seed`` columns so that the training performance token can use the same
split's curve.

Curves with fewer than MIN_FINITE_POINTS finite anchors are dropped; anchors without a value are
not exported.

Run from the repository root:
    python dataset/loc_raw/export_loc_curves.py            # write the files, seeds 0-4
    python dataset/loc_raw/export_loc_curves.py --check    # compare with the files on disk instead
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.loc import build_anchor_list  # noqa: E402
from dataset.lcdb11.meta_feature import (  # noqa: E402
    resolve_lcdb11_learner_ids,
    resolve_lcdb11_learner_names,
)

SPLIT_PATH = PROJECT_ROOT / "dataset" / "lcdb11" / "dataset_splits.jsonl"
DATA_PATH = PROJECT_ROOT / "dataset" / "lcdb11" / "LCDB11_ER_265_26.hdf5"
OUT_DIR = PROJECT_ROOT / "dataset" / "loc_raw"
VAL_SPLIT_IDX = 1  # last axis of the tensor: 0 = training, 1 = validation, 2 = test performance
MIN_FINITE_POINTS = 5  # experiments.loc.validate_local_curve requires >= 5 points
RAW_OUTER = 0
RAW_INNER = 0
EXPORT_SEEDS = [0, 1, 2, 3, 4]
COLUMNS = ["seed", "dataset_id", "learner_id", "learner", "outer_seed", "inner_seed",
           "anchor_idx", "q", "accuracy"]

ANCHOR_SIZES = build_anchor_list(137)
LEARNER_IDS = resolve_lcdb11_learner_ids()
LEARNER_NAMES = resolve_lcdb11_learner_names()


def load_test_idx(seed: int) -> np.ndarray:
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if entry["name"] == f"split_{seed}":
                return np.asarray(entry["test_idx"], dtype=np.int64)
    raise ValueError(f"split_{seed} not found in {SPLIT_PATH}")


def load_val_block(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (test_idx in split order, accuracy[D, L, outer, inner, anchor])."""
    test_idx = load_test_idx(seed)
    sort_order = np.argsort(test_idx)
    with h5py.File(DATA_PATH, "r") as f:
        block = f["error rate"][test_idx[sort_order]][:, LEARNER_IDS][..., VAL_SPLIT_IDX]
    acc_sorted = 1.0 - np.asarray(block, dtype=np.float64)
    return test_idx, acc_sorted[np.argsort(sort_order)]


def build_table(seed: int) -> tuple[pd.DataFrame, dict]:
    test_idx, acc = load_val_block(seed)
    rows: list[dict] = []
    stats = {"candidates": 0, "kept": 0, "dropped_short": 0}
    for di, dataset_id in enumerate(test_idx):
        for li, (lid, lname) in enumerate(zip(LEARNER_IDS, LEARNER_NAMES)):
            stats["candidates"] += 1
            curve = acc[di, li, RAW_OUTER, RAW_INNER]
            if int(np.isfinite(curve).sum()) < MIN_FINITE_POINTS:
                stats["dropped_short"] += 1
                continue
            stats["kept"] += 1
            for a in np.flatnonzero(np.isfinite(curve)):
                rows.append({
                    "seed": int(seed),
                    "dataset_id": int(dataset_id),
                    "learner_id": int(lid),
                    "learner": lname,
                    "outer_seed": RAW_OUTER,
                    "inner_seed": RAW_INNER,
                    "anchor_idx": int(a) + 1,
                    "q": int(ANCHOR_SIZES[a]),
                    "accuracy": float(curve[a]),
                })
    return pd.DataFrame(rows, columns=COLUMNS), stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=EXPORT_SEEDS)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; compare against the files already on disk.",
    )
    args = parser.parse_args()

    if not args.check:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        table, stats = build_table(seed)
        out_path = OUT_DIR / f"lcdb11_seed{seed}_test.csv"
        n_curves = table[["dataset_id", "learner_id"]].drop_duplicates().shape[0] if len(table) else 0
        if args.check:
            if not out_path.exists():
                print(f"seed {seed}: MISSING {out_path}")
                continue
            on_disk = pd.read_csv(out_path)
            same = on_disk.shape == table.shape and list(on_disk.columns) == list(table.columns)
            if same:
                same = all(
                    np.array_equal(on_disk[c].to_numpy(), table[c].to_numpy())
                    if on_disk[c].dtype.kind in "iu" or table[c].dtype.kind in "iuO"
                    else np.allclose(on_disk[c].to_numpy(), table[c].to_numpy(), rtol=0, atol=1e-12)
                    for c in table.columns
                )
            print(f"seed {seed}: {n_curves:3d} curves, {len(table):6d} rows, "
                  f"{'IDENTICAL to' if same else 'DIFFERS from'} {out_path.name}  {stats}")
        else:
            table.to_csv(out_path, index=False)
            print(f"seed {seed}: {n_curves:3d} curves, {len(table):6d} rows -> {out_path.name}  {stats}")


if __name__ == "__main__":
    main()
