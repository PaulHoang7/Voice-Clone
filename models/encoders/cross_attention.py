"""
Cross-Attention Fusion module for Variant D.

Bidirectional cross-attention between linguistic and tonal representations:
    L→T: phoneme context informs tone realization
    T→L: tone context informs phoneme duration/energy

Stores attention weights for visualization/debugging.
"""

import torch
from torch import nn


class CrossAttentionFusion(nn.Module):
    """Bidirectional cross-attention between linguistic and tonal paths.

    After cross-attention, both representations are updated in-place
    (residual connection), then returned for late fusion.
    """

    def __init__(self, hidden_channels, n_heads=2, p_dropout=0.1):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_heads = n_heads

        # L→T: linguistic queries attend to tonal keys/values
        self.cross_attn_l2t = nn.MultiheadAttention(
            embed_dim=hidden_channels, num_heads=n_heads,
            dropout=p_dropout, batch_first=False,
        )
        self.norm_l = nn.LayerNorm(hidden_channels)

        # T→L: tonal queries attend to linguistic keys/values
        self.cross_attn_t2l = nn.MultiheadAttention(
            embed_dim=hidden_channels, num_heads=n_heads,
            dropout=p_dropout, batch_first=False,
        )
        self.norm_t = nn.LayerNorm(hidden_channels)

        # Store attention weights for visualization
        self._attn_weights_l2t = None
        self._attn_weights_t2l = None

    def forward(self, h_ling, h_tone, x_mask):
        """
        Args:
            h_ling: [b, h, t] linguistic representation.
            h_tone: [b, h, t] tonal representation.
            x_mask: [b, 1, t] padding mask.
        Returns:
            h_ling_out: [b, h, t] updated linguistic representation.
            h_tone_out: [b, h, t] updated tonal representation.
        """
        # Transpose to [t, b, h] for nn.MultiheadAttention
        ling = h_ling.permute(2, 0, 1)  # [t, b, h]
        tone = h_tone.permute(2, 0, 1)  # [t, b, h]

        # Key padding mask: True = padded position (inverted from x_mask)
        key_pad_mask = ~x_mask.squeeze(1).bool()  # [b, t]

        # L→T: linguistic updated by attending to tonal
        ling_cross, attn_l2t = self.cross_attn_l2t(
            query=ling, key=tone, value=tone,
            key_padding_mask=key_pad_mask,
        )
        self._attn_weights_l2t = attn_l2t.detach()
        ling = self.norm_l((ling + ling_cross).transpose(0, 1)).transpose(0, 1)

        # T→L: tonal updated by attending to linguistic
        tone_cross, attn_t2l = self.cross_attn_t2l(
            query=tone, key=ling, value=ling,
            key_padding_mask=key_pad_mask,
        )
        self._attn_weights_t2l = attn_t2l.detach()
        tone = self.norm_t((tone + tone_cross).transpose(0, 1)).transpose(0, 1)

        # Back to [b, h, t]
        h_ling_out = ling.permute(1, 2, 0)
        h_tone_out = tone.permute(1, 2, 0)

        return h_ling_out, h_tone_out
