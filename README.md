# Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection

<p align="center">
  <a href="https://arxiv.org/abs/2612.07730" target="_blank"><img height="24" src="https://img.shields.io/badge/arXiv-2612.07730-B31B1B"></a>
  <img height="24" src="https://img.shields.io/badge/AAAI-2027-1F4E79">
</p>

<p align="center">
  <img src="./assets/teaser.gif" width="100%" alt="More data gives better performance, but data is costly: collecting too little misses the target accuracy, too much wastes labels. Real-LC-PFN extrapolates the learning curve with high uncertainty; given the learner identity and its training performance as context, CTX-LC-PFN predicts more accurately.">
</p>

- **Real-LC-PFN**: a curve augmentation scheme and a single content-free register token let LC-PFN learn from
  real curves, without a hand-designed prior.
- **CTX-LC-PFN**: conditioning on the learner identity and the observed training performance improves
  likelihood and point accuracy; dataset meta-features do not.
- **PFN-based LOC**: in the Learn-Optimize-Collect data-collection loop, one forward pass replaces the
  bootstrapped parametric fits, failing less often, collecting less excess data and deciding 17–90× faster.


## Getting Started

1. Set up the environment: [`env/`](./env/README.md).
2. The data is included: [`dataset/`](./dataset/README.md).
3. Train and evaluate Real-LC-PFN and CTX-LC-PFN: [`experiments/`](./experiments/README.md).
4. Draw the figures and tables of the paper: [`analysis/`](./analysis/README.md).

For example, training CTX-LC-PFN on the first dataset split and evaluating it on its held-out datasets:

```bash
pip install -r env/requirements.txt
python experiments/train_ctxlcpfn.py --model CTX-LC-PFN --seed 0
python experiments/eval_cutoff.py --model CTX-LC-PFN --seeds 0
```


## Citation

If you find our work useful, please cite our paper:

```bibtex
@article{yan2026beyond,
  title   = {Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection},
  author  = {Yan, Cheng and Adriaensen, Steven and Hog, Johannes and Rakotoarison, Herilalaina and Viering, Tom},
  journal = {arXiv preprint arXiv:2612.07730},
  year    = {2026}
}
```

The learning curves are those of [LCDB 1.1](https://github.com/learning-curve-research/LCDB-1.1):

```bibtex
@article{yan2025lcdb,
  title   = {LCDB 1.1: A Database Illustrating Learning Curves Are More Ill-Behaved Than Previously Thought},
  author  = {Yan, Cheng and Mohr, Felix and Viering, Tom Julian},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {38},
  year    = {2025}
}
```
