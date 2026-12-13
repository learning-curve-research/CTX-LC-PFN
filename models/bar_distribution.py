"""Binned (piecewise-uniform) predictive distribution of the PFN output head, adapted from
LC-PFN (Adriaensen et al., 2023).

All models output a distribution over the performance value y with 1000 bins. The bin edges
are an equal-frequency discretization of the generalization performance values of the
training datasets of a split (`get_bucket_limits`); they are stored with the checkpoint and
reused unchanged for validation and test (Appendix A.2).
"""
import torch
from torch import nn


class BarDistribution(nn.Module):
    """Bin edges and the quantile function of a binned distribution given as logits."""

    def __init__(
        self, borders: torch.Tensor, smoothing=0.0
    ):  # borders: sorted, from min to max; all values lie in (min, max)
        super().__init__()
        assert len(borders.shape) == 1
        self.register_buffer("borders", borders)
        self.register_buffer("smoothing", torch.tensor(smoothing))
        self.register_buffer("bucket_widths", self.borders[1:] - self.borders[:-1])
        full_width = self.bucket_widths.sum()
        border_order = torch.argsort(borders)
        assert (
            full_width - (self.borders[-1] - self.borders[0])
        ).abs() < 1e-4, f"diff: {full_width - (self.borders[-1] - self.borders[0])}"
        assert (
            border_order == torch.arange(len(borders)).to(border_order.device)
        ).all(), "Please provide sorted borders!"
        self.num_bars = len(borders) - 1

    def map_to_bucket_idx(self, y):
        target_sample = torch.searchsorted(self.borders, y) - 1
        target_sample[y == self.borders[0]] = 0
        target_sample[y == self.borders[-1]] = self.num_bars - 1
        return target_sample

    def icdf(self, logits, left_prob):
        """
        Implementation of the quantile function
        :param logits: Tensor of any shape, with the last dimension being logits
        :param left_prob: float: The probability mass to the left of the result.
        :return: Position with `left_prob` probability weight to the left.
        """
        probs = logits.softmax(-1)
        cumprobs = torch.cumsum(probs, -1)
        idx = (
            torch.searchsorted(
                cumprobs,
                left_prob * torch.ones(*cumprobs.shape[:-1], 1, device=probs.device),
            )
            .squeeze(-1)
            .clamp(0, cumprobs.shape[-1] - 1)
        )  # this might not do the right for outliers
        cumprobs = torch.cat(
            [torch.zeros(*cumprobs.shape[:-1], 1, device=logits.device), cumprobs], -1
        )

        rest_prob = left_prob - cumprobs.gather(-1, idx[..., None]).squeeze(-1)
        left_border = self.borders[idx]
        right_border = self.borders[idx + 1]
        return left_border + (right_border - left_border) * rest_prob / probs.gather(
            -1, idx[..., None]
        ).squeeze(-1)


class FullSupportBarDistribution(BarDistribution):
    """Binned distribution whose first and last bin are replaced by half-normal tails, so the
    density is positive on the whole real line. Calling it returns the negative log density
    (the training loss and the NLL metric of Appendix F.1)."""

    @staticmethod
    def halfnormal_with_p_weight_before(range_max, p=0.5):
        s = range_max / torch.distributions.HalfNormal(torch.tensor(1.0)).icdf(
            torch.tensor(p)
        )
        return torch.distributions.HalfNormal(s)

    def forward(
        self, logits, y
    ):  # gives the negative log density (the _loss_), y: T x B, logits: T x B x self.num_bars
        assert self.num_bars > 1
        target_sample = self.map_to_bucket_idx(y)
        target_sample.clamp_(0, self.num_bars - 1)
        assert logits.shape[-1] == self.num_bars

        bucket_log_probs = torch.log_softmax(logits, -1)
        scaled_bucket_log_probs = bucket_log_probs - torch.log(self.bucket_widths)
        log_probs = scaled_bucket_log_probs.gather(
            -1, target_sample.unsqueeze(-1)
        ).squeeze(-1)

        side_normals = (
            self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
            self.halfnormal_with_p_weight_before(self.bucket_widths[-1]),
        )

        log_probs[target_sample == 0] += side_normals[0].log_prob(
            (self.borders[1] - y[target_sample == 0]).clamp(min=0.00000001)
        ) + torch.log(self.bucket_widths[0])
        log_probs[target_sample == self.num_bars - 1] += side_normals[1].log_prob(
            y[target_sample == self.num_bars - 1] - self.borders[-2]
        ) + torch.log(self.bucket_widths[-1])

        nll_loss = -log_probs

        smooth_loss = -scaled_bucket_log_probs.mean(dim=-1)
        smoothing = self.smoothing if self.training else 0.0
        loss = (1.0 - smoothing) * nll_loss + smoothing * smooth_loss

        return loss


def get_bucket_limits(num_outputs: int, ys: torch.Tensor):
    """Edges of `num_outputs` equal-frequency bins over the values `ys` (Appendix A.2)."""
    ys = ys.flatten()
    ys = ys[~torch.isnan(ys)]
    n_cut = len(ys) % num_outputs
    if n_cut:
        ys = ys[:-n_cut]
    print(f"Using {len(ys)} y values to estimate {num_outputs} bins (the last {n_cut} values are cut off).")
    ys_per_bucket = len(ys) // num_outputs
    full_range = (ys.min(), ys.max())
    ys_sorted, ys_order = ys.sort(0)
    bucket_limits = (
        ys_sorted[ys_per_bucket - 1 :: ys_per_bucket][:-1]
        + ys_sorted[ys_per_bucket::ys_per_bucket]
    ) / 2
    bucket_limits = torch.cat(
        [full_range[0].unsqueeze(0), bucket_limits, full_range[1].unsqueeze(0)], 0
    )

    assert (
        len(bucket_limits) - 1 == num_outputs
    ), f"len(bucket_limits) - 1 == {len(bucket_limits) - 1} != {num_outputs} == num_outputs"
    assert full_range[0] == bucket_limits[0], f"{full_range[0]} != {bucket_limits[0]}"
    assert (
        full_range[-1] == bucket_limits[-1]
    ), f"{full_range[-1]} != {bucket_limits[-1]}"

    return bucket_limits
