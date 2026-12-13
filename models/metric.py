"""Extrapolation metrics.

`eval_extrap_metrics` evaluates one cutoff: every curve is split into an observed prefix and its
last `num_last_anchor` anchors (the held-out query points, Section 3.1), and the predictive
distribution of the model at the query points is scored with

* NLL            negative log-likelihood of the true value, averaged over query points;
* quantile loss  pinball loss averaged over the levels tau_j = j / (m + 1), j = 1..m (m = 15);
* MSCE           mean squared difference between tau_j and the fraction of targets below the
                 predicted tau_j-quantile;
* MAE, MSE, RMSLE, MASE   point metrics of the predictive median, computed per curve and
                 averaged over curves (MASE scales the MAE by the mean absolute one-step
                 difference of the observed prefix).

Two further per-curve quantities are stored in the result files but not reported in the paper:
the absolute error weighted by the training-set size of the anchor (`mae_x`) and the absolute
error at the last anchor (`last_mae`).
"""
import numpy as np
import torch
from tqdm import tqdm
from collections import defaultdict


class MSCECoverageAccumulator:
    """Mean squared calibration error over the levels tau_j."""

    def __init__(self, confidence_levels, device):
        self.device = device
        self.levels = torch.tensor(confidence_levels, device=device, dtype=torch.float32)  # [m]
        self.m = self.levels.numel()
        self.count = torch.zeros(self.m, device=device)  # counts of {y <= F^{-1}(p_j)}
        self.total = 0

    @torch.no_grad()
    def update(self, crit, logits: torch.Tensor, y: torch.Tensor):
        """
        logits: [T,B,K]
        y:      [T,B]
        """
        eps = 1e-6
        T, B = y.shape
        self.total += T * B

        for j, p in enumerate(self.levels):

            q = torch.clamp(p, eps, 1.0 - eps)

            # y_q = F^{-1}(q)
            y_q = crit.icdf(logits, float(q.item()))  # [T,B] 

            # F(y) <= p  <=>  y <= F^{-1}(p)
            true = (y <= y_q)                          # [T,B] bool
            self.count[j] += true.sum().to(self.count.dtype)

    @torch.no_grad()
    def compute(self) -> float:
        if self.total == 0:
            return float("nan")
        observed = self.count / float(self.total)          # p_hat_j
        msce = (observed - self.levels).pow(2).mean()
        return msce.item()


class PinballLossAccumulator:
    """Quantile (pinball) loss averaged over the levels tau_j and all query points (Appendix F.1)."""

    def __init__(self, taus, device):
        self.device = device
        self.taus = torch.tensor(taus, device=device, dtype=torch.float32)  # [m]
        self.m = self.taus.numel()
        self.total_points = 0
        self.sum_loss = torch.tensor(0.0, device=device)

    @torch.no_grad()
    def update(self, crit, logits: torch.Tensor, y: torch.Tensor):
        """
        logits: [T,B,K]
        y:      [T,B]
        """
        eps = 1e-6
        T, B = y.shape
        self.total_points += T * B

        for tau in self.taus:
            q = torch.clamp(tau, eps, 1.0 - eps)
            q_pred = crit.icdf(logits, float(q.item()))  # [T,B] 
            r = y - q_pred  
            # pinball: tau*r if r>=0 else (tau-1)*r
            loss = torch.where(r >= 0, q * r, (q - 1.0) * r)  
            self.sum_loss += loss.sum()

    @torch.no_grad()
    def compute(self) -> float:
        if self.total_points == 0:
            return float("nan")
        denom = float(self.total_points * self.m)
        return (self.sum_loss / denom).item()


@torch.no_grad()
def eval_extrap_metrics(
    model,
    test_data,
    meta_data,
    num_last_anchor,
    max_batch_size=None,   # optional cap on the batch size of one length group
    verbose=True,
    conf_bins: int = 10,
    return_rank_summary: bool = False,
    metrics_mode: str = "all",
):
    """Score the model on the last `num_last_anchor` anchors of every curve (one cutoff).

    Curves are grouped by their number of observed anchors, so that all curves of a batch share
    `single_eval_pos = valid_length - num_last_anchor`.

    Args:
        test_data: `[N, T]` (or `[N, 1, T]`) performance curves, NaN where an anchor is missing.
        meta_data: the context of the model, indexed by curve:
          - None                        no context (Real-LC-PFN)
          - `[N, T]` tensor             training performance curve (z_T)
          - `[N, K]` tensor             learner one-hot (z_L)
          - `(train, learner)`          both (CTX-LC-PFN); either entry may be None
        conf_bins: number m of quantile levels tau_j = j / (m + 1) for quantile loss and MSCE.
        return_rank_summary: also return, for every query point, the index of its curve
          (`curve_idx`) and its offset after the cutoff (`query_offset`).
        metrics_mode: "all", or "nll" to compute only the NLL (the proxy validation loss used
          for early stopping).

    Returns a dict with the averages (`avg_*`) and the per-point / per-curve lists.
    """
    def pack_result(
        avg_rmsle, rmsle_list, avg_mse, mse_list,
        avg_nll, nll_list, avg_msce, avg_pinball,
        avg_mae, mae_list,
        avg_mase, mase_list,
        avg_mae_x, x_mae_list,
        avg_last_mae=None, last_mae_list=None,
        rank_summary=None,
    ):
        result = {
            "avg_rmsle": avg_rmsle,
            "rmsle_list": rmsle_list,
            "avg_mse": avg_mse,
            "mse_list": mse_list,
            "avg_nll": avg_nll,
            "nll_list": nll_list,
            "avg_msce": avg_msce,
            "avg_pinball": avg_pinball,
            "avg_mae": avg_mae,
            "mae_list": mae_list,
            "avg_mase": avg_mase,
            "mase_list": mase_list,
            "avg_mae_x": avg_mae_x,
            "x_mae_list": x_mae_list,
            "avg_last_mae": float("nan") if avg_last_mae is None else avg_last_mae,
            "last_mae_list": [] if last_mae_list is None else last_mae_list,
        }
        if rank_summary is not None:
            result.update(rank_summary)
        return result

    device = next(model.parameters()).device
    criterion = getattr(model, "criterion", None)
    if criterion is None:
        raise AttributeError("eval_extrap_metrics expects `model.criterion`.")
    metrics_mode = str(metrics_mode).lower()
    if metrics_mode not in {"all", "nll"}:
        raise ValueError(f"metrics_mode must be 'all' or 'nll', got {metrics_mode!r}.")
    if metrics_mode == "nll" and return_rank_summary:
        raise ValueError("metrics_mode='nll' cannot return the rank summary.")
    compute_full_metrics = metrics_mode == "all"

    anchor_list = None
    if compute_full_metrics:
        # training-set sizes of the LCDB 1.1 anchor grid, ceil(16 * 2^(k/8))
        anchor_list = torch.ceil(16 * 2 ** (torch.arange(137, dtype=torch.float32) / 8)).to(torch.int64).to(device)

    rmsle_list, mse_list, nll_list, mae_list, mase_list, x_mae_list, last_mae_list = [], [], [], [], [], [], []
    curve_idx_chunks = []
    query_offset_chunks = []

    if compute_full_metrics:
        conf_levels = (torch.arange(1, conf_bins + 1, device=device).float() / (conf_bins + 1)).tolist()
        msce_acc = MSCECoverageAccumulator(confidence_levels=conf_levels, device=device)
        pinball_acc = PinballLossAccumulator(taus=conf_levels, device=device)
    else:
        msce_acc = None
        pinball_acc = None
    # ------------------------------------------------------------
    # Group curves by valid length (dropping NaNs)
    # ------------------------------------------------------------
    length_to_curve_indices = defaultdict(list)  # L -> [idx0, idx1, ...]
    total_num_curves = len(test_data)
    for i in range(total_num_curves):
        curve = test_data[i].squeeze()
        mask_not_nan = ~torch.isnan(curve)
        valid_length = int(mask_not_nan.sum().item())
        if valid_length > num_last_anchor:
            length_to_curve_indices[valid_length].append(i)

    if not length_to_curve_indices:
        return pack_result(
            float("nan"), [], float("nan"), [],
            float("inf"), [], float("nan"), float("nan"),
            float("nan"), [],
            float("nan"), [],
            float("nan"), [],
            float("nan"), [],
        )

    #  One global progress bar (across all curves)
    total_valid_curves = sum(len(v) for v in length_to_curve_indices.values())
    if total_valid_curves == 0:
        return pack_result(
            float("nan"), [], float("nan"), [],
            float("inf"), [], float("nan"), float("nan"),
            float("nan"), [],
            float("nan"), [],
            float("nan"), [],
            float("nan"), [],
        )

    pbar = tqdm(total=total_valid_curves, desc="Total curves processed", disable=not verbose)

    # ------------------------------------------------------------
    # For each valid length group, run batched inference
    # ------------------------------------------------------------
    for valid_length in tqdm(sorted(length_to_curve_indices.keys()), desc="Groups by length", disable=not verbose):
        idxs = length_to_curve_indices[valid_length]
        cutoff = valid_length - num_last_anchor  # Group consistency
        batch_limit = len(idxs) if max_batch_size is None else max_batch_size

        # --------------------------------------------------------
        # Chunked processing within this length group
        # --------------------------------------------------------
        for s in tqdm(range(0, len(idxs), batch_limit), desc=f"Len={valid_length}", leave=False, disable=not verbose):
            chunk_curve_indices = idxs[s : s + batch_limit]
            batch_size = len(chunk_curve_indices)

            # x_batch, y_batch, y_test_batch
            x_list = []
            learner_list = []
            ytr_list = []
            yte_list = []

            for i in chunk_curve_indices:
                curve = test_data[i].squeeze()            # [T]
                mask_not_nan = ~torch.isnan(curve)
                curve = curve[mask_not_nan]                        # [L]

                # Real anchor indices of the observed points, not densified 1..L, to match
                # training on leading-NaN / mid-hole curves.
                real_anchors = torch.nonzero(mask_not_nan, as_tuple=False).reshape(-1) + 1
                x = real_anchors.to(device=device, dtype=torch.float32).unsqueeze(-1)  # [L, 1]

                learner_feat = None
                if meta_data is not None:
                    if isinstance(meta_data, tuple):
                        if len(meta_data) != 2:
                            raise ValueError("tuple meta_data must be (train_info_data, learner_data).")
                        train_info_data, learner_data = meta_data
                        if train_info_data is not None:
                            train_info_i = train_info_data[i].to(device)
                            if train_info_i.dim() != 1 or train_info_i.shape[0] != mask_not_nan.shape[0]:
                                raise ValueError(
                                    f"train_info meta must be [T], got {tuple(train_info_i.shape)}"
                                )
                            meta_feat = train_info_i[mask_not_nan].float().unsqueeze(-1)  # [L,1]
                            x = torch.cat([x, meta_feat], dim=1)
                        if learner_data is not None:
                            learner_feat = learner_data[i].to(device).float()
                    else:
                        meta_i = meta_data[i].to(device)
                        if meta_i.dim() == 1 and meta_i.shape[0] == mask_not_nan.shape[0]:
                            meta_feat = meta_i[mask_not_nan].float().unsqueeze(-1)    # [L,1]
                            x = torch.cat([x, meta_feat], dim=1)
                        elif meta_i.dim() == 1:
                            learner_feat = meta_i.float()                              # [K]
                        else:
                            raise ValueError(
                                f"meta_data[i] must be [T] or [K], got shape={tuple(meta_i.shape)}"
                            )

                y = curve.float().unsqueeze(-1).to(device) # [L, 1]

                # cutoff train / test
                x_train, y_train = x[:cutoff], y[:cutoff]                  # [cutoff, feat], [cutoff, 1]
                x_test,  y_test  = x[cutoff:], y[cutoff:]                  # [num_last_anchor, feat], [num_last_anchor, 1]

                # Model input: time on dim 0, batch on dim 1
                x_input = torch.cat([x_train, x_test], dim=0).unsqueeze(1) # [L, 1, feat]
                y_input = y_train.unsqueeze(1)                              # [cutoff, 1, 1]

                x_list.append(x_input)
                ytr_list.append(y_input)
                yte_list.append(y_test)  # for concatenate batches
                if learner_feat is not None:
                    learner_list.append(learner_feat)

            # Concatenate batches: along the batch dimension (dim=1)
            x_batch   = torch.cat(x_list,  dim=1)                  # [L, B, feat]
            y_batch   = torch.cat(ytr_list, dim=1)                 # [cutoff, B, 1]
            yte_batch3d = torch.stack(yte_list, dim=1)             # [T, B, 1] -> point metrics
            yte_batch2d = yte_batch3d.squeeze(-1)                  # [T, B]    -> NLL

            # ------------------------------------------------------------
            # Forward + metrics (single_eval_pos batched path only)
            # ------------------------------------------------------------
            prefix_batches = []
            if len(learner_list) > 0:
                if len(learner_list) != batch_size:
                    raise ValueError("Learner metadata must be provided for every curve in the batch.")
                prefix_batches.append(torch.stack(learner_list, dim=0))   # [B, K]

            if prefix_batches:
                logits = model(((x_batch, *prefix_batches), y_batch), single_eval_pos=cutoff)
            else:
                logits = model((x_batch, y_batch), single_eval_pos=cutoff)  # [T, B, num_bars]

            nlls = criterion(logits, yte_batch2d)  # [T, B]
            nll_list.extend(nlls.detach().reshape(-1).cpu().tolist())

            if not compute_full_metrics:
                pbar.update(batch_size)
                continue

            if return_rank_summary:
                horizon = yte_batch2d.shape[0]
                curve_idx_chunks.append(np.tile(np.asarray(chunk_curve_indices, dtype=np.int64), horizon))
                query_offset_chunks.append(np.repeat(np.arange(horizon, dtype=np.int64), batch_size))

            msce_acc.update(criterion, logits, yte_batch2d)
            pinball_acc.update(criterion, logits, yte_batch2d)

            for b in range(batch_size):
                logits_b = logits[:, b]  # [T, num_bars]
                y_test_b = yte_batch3d[:, b].squeeze(-1)  # [T]
                x_test_b = x_batch[cutoff:, b, 0]  # [T]

                pred_median = criterion.icdf(logits_b, 0.5)
                if pred_median.ndim > 1:
                    pred_median = pred_median.squeeze(-1)
                pred_median = torch.clamp(pred_median, min=1e-8)

                y_test_clamped = torch.clamp(y_test_b, min=1e-8)

                mse = torch.mean(torch.clamp((pred_median - y_test_clamped) ** 2, min=1e-8)).item()
                mse_list.append(mse)

                mae = torch.mean(torch.abs(pred_median - y_test_clamped)).item()
                mae_list.append(mae)

                # MASE scale: mean absolute one-step difference of the observed prefix
                # (Hyndman & Koehler); undefined for <2 observed points or a flat prefix.
                if cutoff >= 2:
                    y_obs_b = y_batch[:, b, 0]
                    mase_scale = torch.mean(torch.abs(y_obs_b[1:] - y_obs_b[:-1])).item()
                else:
                    mase_scale = 0.0
                mase_list.append(mae / mase_scale if mase_scale > 0 else float("nan"))

                rmsle = torch.sqrt(torch.mean((torch.log1p(pred_median) - torch.log1p(y_test_clamped)) ** 2)).item()
                rmsle_list.append(rmsle)

                idx = (x_test_b.long() - 1).clamp(0, anchor_list.numel() - 1)
                data_estimation = anchor_list[idx]
                mae_x = (data_estimation * (pred_median - y_test_clamped)).abs().mean().item()
                x_mae_list.append(mae_x)
                last_mae = torch.abs(pred_median[-1] - y_test_clamped[-1]).item()
                last_mae_list.append(last_mae)

            pbar.update(batch_size)


    pbar.close()

    avg_rmsle = sum(rmsle_list) / len(rmsle_list) if rmsle_list else float("nan")
    avg_mse = sum(mse_list) / len(mse_list) if mse_list else float("nan")
    avg_nll = (sum(nll_list) / len(nll_list)) if nll_list else float("inf")
    avg_mae = sum(mae_list) / len(mae_list) if mae_list else float("nan")
    _mase_arr = np.asarray(mase_list, dtype=np.float64)
    avg_mase = float(np.nanmean(_mase_arr)) if np.sum(~np.isnan(_mase_arr)) > 0 else float("nan")
    avg_mae_x = sum(x_mae_list) / len(x_mae_list) if x_mae_list else float("nan")
    avg_last_mae = sum(last_mae_list) / len(last_mae_list) if last_mae_list else float("nan")
    avg_msce = msce_acc.compute() if compute_full_metrics else float("nan")
    avg_pinball = pinball_acc.compute() if compute_full_metrics else float("nan")

    rank_summary = None
    if return_rank_summary:
        def concat_or_empty(chunks, dtype):
            if not chunks:
                return np.empty(0, dtype=dtype)
            return np.concatenate(chunks).astype(dtype, copy=False)

        rank_summary = {
            "curve_idx": concat_or_empty(curve_idx_chunks, np.int64),
            "query_offset": concat_or_empty(query_offset_chunks, np.int64),
        }

    return pack_result(
        avg_rmsle, rmsle_list, avg_mse, mse_list,
        avg_nll, nll_list, avg_msce, avg_pinball,
        avg_mae, mae_list,
        avg_mase, mase_list,
        avg_mae_x, x_mae_list,
        avg_last_mae, last_mae_list,
        rank_summary=rank_summary,
    )
