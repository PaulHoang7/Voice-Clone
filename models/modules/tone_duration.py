"""
Variant F: Tone-Aware Duration Predictor.

Wraps the baseline StochasticDurationPredictor / DurationPredictor by
concatenating a tone embedding to the encoder output before feeding
it into the predictor.

Vietnamese tones have different natural durations:
    ngã (5) = longest, sắc (2) = shortest.
Conditioning DP on tone lets it learn these patterns explicitly.

Architecture:
    encoder_output [b, h, t]
    tone [b, t] → tone_emb [b, d, t]
    concat → Linear(h+d, h) → standard DP
"""

import torch
from torch import nn

from models import StochasticDurationPredictor, DurationPredictor


class ToneAwareDurationPredictor(nn.Module):
    """Duration predictor conditioned on tone labels.

    Prepends a tone projection layer before the standard DP, then delegates.
    """

    def __init__(
        self,
        hidden_channels,
        n_tones=8,
        tone_emb_dim=16,
        use_sdp=True,
        gin_channels=0,
    ):
        super().__init__()
        self.tone_emb = nn.Embedding(n_tones, tone_emb_dim)
        self.merge = nn.Conv1d(hidden_channels + tone_emb_dim, hidden_channels, 1)

        if use_sdp:
            self.dp = StochasticDurationPredictor(
                hidden_channels, 192, 3, 0.5, 4, gin_channels=gin_channels,
            )
        else:
            self.dp = DurationPredictor(
                hidden_channels, 256, 3, 0.5, gin_channels=gin_channels,
            )
        self.use_sdp = use_sdp

    def forward(self, x, x_mask, tone=None, w=None, g=None, reverse=False, noise_scale=1.0):
        """
        Same interface as StochasticDurationPredictor / DurationPredictor,
        but with an extra `tone` argument.

        Args:
            x: [b, h, t] encoder output.
            x_mask: [b, 1, t] mask.
            tone: [b, t] tone IDs (optional — identity if None).
            w: [b, 1, t] ground truth durations (training, SDP only).
            g: [b, gin, 1] speaker conditioning.
            reverse: SDP reverse mode (inference).
            noise_scale: SDP noise scale (inference).
        """
        if tone is not None:
            t_emb = self.tone_emb(tone).transpose(1, 2)  # [b, d, t]
            x = self.merge(torch.cat([x, t_emb], dim=1))  # [b, h, t]

        if self.use_sdp:
            if w is not None:
                return self.dp(x, x_mask, w, g=g)
            else:
                return self.dp(x, x_mask, g=g, reverse=reverse, noise_scale=noise_scale)
        else:
            return self.dp(x, x_mask, g=g)
