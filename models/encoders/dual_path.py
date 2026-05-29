"""
Variant C/D encoder: DualPathEncoder.

Two independent encoders process phoneme and tone sequences in parallel,
then fuse the representations.

Variant C: late concat fusion (no cross-attention).
Variant D: bidirectional cross-attention before fusion (set use_cross_attention=True).

Architecture (Variant C):
    phoneme_seq → Embedding → LinguisticEncoder (N layers) → h_ling [b, h, t]
    tone_seq    → Embedding → TonalEncoder     (M layers) → h_tone [b, h, t]
    concat(h_ling, h_tone) → Linear(2h, h) → proj → (m, logs)

Architecture (Variant D):
    ... same as C but before fusion:
    h_ling, h_tone = CrossAttentionFusion(h_ling, h_tone)
"""

import math

import torch
from torch import nn

import attentions
import commons


class TonalEncoder(nn.Module):
    """Standalone encoder for tone sequences.

    Smaller than the linguistic encoder (fewer layers) because tone vocabulary
    is small (7 tones) and patterns are simpler than phoneme coarticulation.
    """

    def __init__(
        self,
        n_tones,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size,
        p_dropout,
        gin_channels=0,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels

        self.emb = nn.Embedding(n_tones, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)

        self.encoder = attentions.Encoder(
            hidden_channels, filter_channels, n_heads, n_layers,
            kernel_size, p_dropout, gin_channels=gin_channels,
        )

    def forward(self, tone, x_mask, g=None):
        """
        Args:
            tone: [b, t] tone IDs (0-7).
            x_mask: [b, 1, t] same mask as linguistic encoder.
            g: optional speaker conditioning.
        Returns:
            h_tone: [b, h, t] tonal representation.
        """
        h = self.emb(tone) * math.sqrt(self.hidden_channels)  # [b, t, h]
        h = h.transpose(1, -1)  # [b, h, t]
        h = self.encoder(h * x_mask, x_mask, g=g)
        return h


class DualPathEncoder(nn.Module):
    """Dual-Path text encoder for Variants C and D.

    Processes phoneme and tone through separate transformer encoders,
    then fuses representations via concatenation + linear projection.

    When use_cross_attention=True (Variant D), applies bidirectional
    cross-attention between the two paths before fusion.
    """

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
        tonal_n_layers=3,
        tonal_hidden_channels=None,
        gin_channels=0,
        use_cross_attention=False,
        cross_attn_n_heads=2,
        fusion_type="concat",
    ):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.use_cross_attention = use_cross_attention
        self.fusion_type = fusion_type

        if tonal_hidden_channels is None:
            tonal_hidden_channels = hidden_channels

        # --- Linguistic path (phoneme) ---
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)

        self.ling_encoder = attentions.Encoder(
            hidden_channels, filter_channels, n_heads, n_layers,
            kernel_size, p_dropout, gin_channels=gin_channels,
        )

        # --- Tonal path (tone) ---
        self.tonal_encoder = TonalEncoder(
            n_tones=n_tones,
            hidden_channels=tonal_hidden_channels,
            filter_channels=filter_channels,
            n_heads=n_heads,
            n_layers=tonal_n_layers,
            kernel_size=kernel_size,
            p_dropout=p_dropout,
            gin_channels=gin_channels,
        )

        # --- Cross-attention (Variant D only) ---
        if use_cross_attention:
            from .cross_attention import CrossAttentionFusion
            self.cross_attn = CrossAttentionFusion(
                hidden_channels=hidden_channels,
                n_heads=cross_attn_n_heads,
                p_dropout=p_dropout,
            )

        # --- Fusion ---
        if fusion_type == "gated":
            # Gated residual: h_out = h_ling + gate * proj(h_tone)
            self.tone_proj = nn.Linear(tonal_hidden_channels, hidden_channels)
            self.gate_proj = nn.Linear(hidden_channels + tonal_hidden_channels, hidden_channels)
            # Init gate bias to 0.0 so sigmoid(0)=0.5 → tonal gets 50% from start
            nn.init.zeros_(self.gate_proj.bias)
        else:
            # Default: concat + linear
            fusion_in = hidden_channels + tonal_hidden_channels
            self.fusion_proj = nn.Linear(fusion_in, hidden_channels)

        # --- Output projection → prior stats (m, logs) ---
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, tone=None, g=None):
        """
        Args:
            x: [b, t] phoneme IDs.
            x_lengths: [b] lengths.
            tone: [b, t] tone IDs. Required for dual-path.
            g: [b, gin, 1] optional speaker conditioning.
        Returns:
            x_out: [b, h, t] encoder output (fed to duration predictor, flow).
            m: [b, out, t] prior mean.
            logs: [b, out, t] prior log-variance.
            x_mask: [b, 1, t].
        """
        # Phoneme embedding
        h_ling = self.emb(x) * math.sqrt(self.hidden_channels)  # [b, t, h]
        h_ling = h_ling.transpose(1, -1)  # [b, h, t]

        # Mask
        x_mask = commons.sequence_mask(x_lengths, h_ling.size(2))
        x_mask = x_mask.unsqueeze(1).to(h_ling.dtype)  # [b, 1, t]

        # Linguistic encoder
        h_ling = self.ling_encoder(h_ling * x_mask, x_mask, g=g)  # [b, h, t]

        # Tonal encoder (falls back to zeros if tone is None)
        if tone is not None:
            h_tone = self.tonal_encoder(tone, x_mask, g=g)  # [b, h, t]
        else:
            h_tone = torch.zeros_like(h_ling)

        # Cross-attention (Variant D only)
        if self.use_cross_attention:
            h_ling, h_tone = self.cross_attn(h_ling, h_tone, x_mask)

        # Expose h_tone for Variant E's F0 prediction head
        self._h_tone = h_tone

        # Fusion
        if self.fusion_type == "gated":
            # Gated residual: h_out = h_ling + sigmoid(gate) * proj(h_tone)
            ling_t = h_ling.transpose(1, -1)  # [b, t, h]
            tone_t = h_tone.transpose(1, -1)  # [b, t, h]
            gate_in = torch.cat([ling_t, tone_t], dim=-1)  # [b, t, 2h]
            gate = torch.sigmoid(self.gate_proj(gate_in))    # [b, t, h] ∈ (0,1)
            h_fused = (ling_t + gate * self.tone_proj(tone_t)).transpose(1, -1)
        else:
            # Concat + linear
            h_fused = torch.cat([h_ling, h_tone], dim=1)  # [b, 2h, t]
            h_fused = h_fused.transpose(1, -1)             # [b, t, 2h]
            h_fused = self.fusion_proj(h_fused)             # [b, t, h]
            h_fused = h_fused.transpose(1, -1)              # [b, h, t]

        # Output projection
        stats = self.proj(h_fused) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)

        return h_fused, m, logs, x_mask
