# Data

- `lcdb11/LCDB11_ER_265_26.hdf5`: error rates of [LCDB 1.1](https://github.com/learning-curve-research/LCDB-1.1),
  array `error rate` of shape `(265, 26, 5, 5, 137, 3)`: dataset, learner, outer split, inner split, anchor,
  (training, validation, test). Anchor `i` is the training-set size `ceil(16 * 2^(i/8))`.
- `lcdb11/curated_datasets.csv`: the 126 datasets of LCDB 1.1 Curated
- `lcdb11/meta_feature.py`: the 15 learners of LCDB 1.1 Curated
- `lcdb11/dataset_splits.jsonl`: the 80/10/10 dataset splits, one line per seed
- `loc_raw/lcdb11_seed<s>_test.csv`: the raw test curves of split `s` for LOC, written by
  `loc_raw/export_loc_curves.py`

A learning curve is one minus the validation error rate; the training error rate gives the training
performance in the same way.
