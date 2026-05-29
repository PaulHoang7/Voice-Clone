"""
Variant E: Auxiliary F0 prediction head.

A lightweight head on the tonal encoder output that predicts per-phoneme
log-F0 values. Supervised by ground-truth F0 extracted via PyWorld DIO.

The loss is L1 between predicted and GT log-F0, weighted by c_f0 (0.1-0.5)
and masked to voiced frames only.

Architecture:
    h_tone [b, h, t]  →  Conv1d(h, h//2, 3)  →  ReLU
                       →  Conv1d(h//2, 1, 1)  →  f0_pred [b, 1, t]
"""

import torch
from torch import nn


class F0PredictionHead(nn.Module):
    """Predicts log-F0 contour from tonal encoder hidden states."""

    def __init__(self, hidden_channels):
        super().__init__()
        mid = hidden_channels // 2
        self.net = nn.Sequential(
            nn.Conv1d(hidden_channels, mid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, 1, 1),
        )

    def forward(self, h_tone, x_mask):
        """
        Args:
            h_tone: [b, h, t] tonal encoder output.
            x_mask: [b, 1, t] padding mask.
        Returns:
            f0_pred: [b, 1, t] predicted log-F0 (masked).
        """
        return self.net(h_tone) * x_mask


def compute_f0_loss(f0_pred, f0_gt, x_mask):
    """Compute masked L1 loss between predicted and ground-truth log-F0.

    Only voiced frames (f0_gt > 0) contribute to the loss.

    Args:
        f0_pred: [b, 1, t] predicted log-F0 at phoneme level.
        f0_gt: [b, 1, t] ground-truth log-F0 (aligned to phoneme level via attn).
        x_mask: [b, 1, t] padding mask.
    Returns:
        Scalar loss.
    """
    # Voiced mask: GT F0 > 0 (unvoiced = 0 in log-F0 representation)
    voiced = (f0_gt > 0).float()
    mask = x_mask * voiced

    n_voiced = mask.sum().clamp(min=1.0)
    loss = (torch.abs(f0_pred - f0_gt) * mask).sum() / n_voiced
    return loss
