"""Real-LC-PFN / CTX-LC-PFN and the baselines of the paper.

Real-LC-PFN and CTX-LC-PFN:
transformer       the PFN transformer with its prefix tokens (Figure 2)
bar_distribution  the binned predictive distribution of the output head
train             LCDB 1.1 curve loading, the curve augmentation and the training loop
metric            the extrapolation metrics
runs              model names, backbone sizes, run names and `load_checkpoint`

The baselines (Section 5.1, Appendix A.3 and A.4):
curves            parametric curve models (mmf4, the power law of LOC) and their least-squares fits
parametric        mmf4 as a predictive distribution: truncated Gaussian over the PFN bins
last1             the last observed value as a predictive distribution, the same way
chronos2          Chronos-2 quantile forecasts as a predictive distribution
lcpfn             the released LC-PFN checkpoint
"""
