# Experiments

- `train_ctxlcpfn.py`: train Real-LC-PFN or CTX-LC-PFN on one dataset split
- `eval_cutoff.py`: evaluate a trained model or a baseline on the extrapolation benchmark
- `eval_loc.py`: run Learn-Optimize-Collect (LOC) with one requirement surrogate
- `pack_loc.py`: fold the LOC result files into one file per method
- `loc.py`: the LOC loop (Algorithm 1) and its surrogates

Run all commands from the repository root. Every script prints its options with `--help` and writes its
results to `save/`.

## 1. Train

`--backbone` sets the paper's hyperparameters of that size; a run is stored as `<model>-<backbone>`.
`CTX-LC-PFN-L` has the learner token only (Figure 4).

```bash
for seed in 0 1 2 3 4; do
  for backbone in small medium large; do
    python experiments/train_ctxlcpfn.py --seed $seed --model Real-LC-PFN --backbone $backbone
    python experiments/train_ctxlcpfn.py --seed $seed --model CTX-LC-PFN --backbone $backbone
  done
  python experiments/train_ctxlcpfn.py --seed $seed --model CTX-LC-PFN-L --backbone large
done
```

## 2. Evaluate

```bash
for backbone in small medium large; do
  python experiments/eval_cutoff.py --model Real-LC-PFN --backbone $backbone
  python experiments/eval_cutoff.py --model CTX-LC-PFN --backbone $backbone
done
```

## 3. Baselines

LC-PFN and Chronos-2 need their packages ([`env/`](../env/README.md)). The mmf4 fits are slow; `--help`
shows how to run their seeds in parallel.

```bash
python experiments/eval_cutoff.py --model last1
python experiments/eval_cutoff.py --model mmf4
python experiments/eval_cutoff.py --model original_lcpfn
python experiments/eval_cutoff.py --model chronos-2
```

## 4. Learn-Optimize-Collect

The 12 shards are part of the configuration of the two bootstrapped baselines: their random stream runs
through the curves of a shard in order.

```bash
for seed in 0 1 2 3 4; do
  for shard in 0 1 2 3 4 5 6 7 8 9 10 11; do
    python experiments/eval_loc.py --model pow_law_loc --seed $seed --curve_shard $shard 12
    python experiments/eval_loc.py --model mmf4 --seed $seed --curve_shard $shard 12
  done
  python experiments/eval_loc.py --model Real-LC-PFN --seed $seed
  python experiments/eval_loc.py --model CTX-LC-PFN --seed $seed
  python experiments/eval_loc.py --model original_lcpfn --seed $seed
done
python experiments/pack_loc.py
```
