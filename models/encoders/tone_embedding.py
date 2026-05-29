"""
Variant B encoder: TextEncoderWithTone.

Phoneme embedding [h] + tone embedding [tone_emb_dim] → concat → Linear → [h]
→ shared Transformer Encoder → proj → (m, logs).

This is a clean reference copy. The original in models_tone.py is kept for
backward compatibility with Variant B checkpoints.
"""

import math

import torch
from torch import nn

import attentions
import commons


class TextEncoderWithTone(nn.Module):
    """TextEncoder with shallow tone fusion via embedding concatenation."""

    def __init__(
        self,
        n_vocab,
        out_channels,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size,
        p_dropout,
        n_tones=8,
        tone_emb_dim=32,
        gin_channels=0,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.tone_emb_dim = tone_emb_dim

        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)

        self.tone_emb = nn.Embedding(n_tones, tone_emb_dim)
        nn.init.normal_(self.tone_emb.weight, 0.0, tone_emb_dim ** -0.5)

        self.merge_proj = nn.Linear(hidden_channels + tone_emb_dim, hidden_channels)

        self.encoder = attentions.Encoder(
            hidden_channels, filter_channels, n_heads, n_layers,
            kernel_size, p_dropout, gin_channels=gin_channels,
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, tone=None, g=None):
        x_emb = self.emb(x) * math.sqrt(self.hidden_channels)
        if tone is not None:
            t_emb = self.tone_emb(tone)
            x_emb = self.merge_proj(torch.cat([x_emb, t_emb], dim=-1))

        x_emb = x_emb.transpose(1, -1)  # [b, h, t]
        x_mask = commons.sequence_mask(x_lengths, x_emb.size(2)).unsqueeze(1).to(x_emb.dtype)

        x_emb = self.encoder(x_emb * x_mask, x_mask, g=g)
        stats = self.proj(x_emb) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return x_emb, m, logs, x_mask
