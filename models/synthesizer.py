"""
Shared SynthesizerTrn for all variants (B through F).

This is the SINGLE synthesizer class. The only variant-specific component
is self.enc_p (the text encoder), which is built externally and passed in
via build_synthesizer() in models/__init__.py.

Differences from vits2_pytorch/models.py SynthesizerTrn:
    - forward() and infer() accept optional `tone` kwarg, passed to enc_p.
    - enc_p is set externally (not built inside __init__).

Everything else (decoder, posterior encoder, flow, duration predictor,
monotonic alignment search) is identical to the baseline.
"""

import math
import sys
import os

import torch
from torch import nn

_VITS2_DIR = os.path.join(os.path.dirname(__file__), '../../vits2_pytorch')
if _VITS2_DIR not in sys.path:
    sys.path.insert(0, os.path.abspath(_VITS2_DIR))

import commons
import monotonic_align
from models import (
    StochasticDurationPredictor,
    DurationPredictor,
    PosteriorEncoder,
    Generator,
    ResidualCouplingTransformersBlock,
    AVAILABLE_FLOW_TYPES,
)


class SynthesizerTrn(nn.Module):
    """Shared VITS2 synthesizer for all tone-aware variants.

    The text encoder (enc_p) is injected after construction by the factory
    in models/__init__.py. This keeps variant-specific logic out of the
    synthesizer entirely.
    """

    def __init__(
        self,
        n_vocab,
        spec_channels,
        segment_size,
        inter_channels,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size,
        p_dropout,
        resblock,
        resblock_kernel_sizes,
        resblock_dilation_sizes,
        upsample_rates,
        upsample_initial_channel,
        upsample_kernel_sizes,
        n_speakers=0,
        gin_channels=0,
        use_sdp=True,
        **kwargs,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.spec_channels = spec_channels
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.segment_size = segment_size
        self.n_speakers = n_speakers
        self.gin_channels = gin_channels
        self.use_sdp = use_sdp

        # VITS2 feature flags
        self.use_transformer_flows = kwargs.get("use_transformer_flows", False)
        self.transformer_flow_type = kwargs.get(
            "transformer_flow_type", "mono_layer_post_residual"
        )
        if self.use_transformer_flows:
            assert self.transformer_flow_type in AVAILABLE_FLOW_TYPES
        self.use_noise_scaled_mas = kwargs.get("use_noise_scaled_mas", False)
        self.mas_noise_scale_initial = kwargs.get("mas_noise_scale_initial", 0.01)
        self.noise_scale_delta = kwargs.get("noise_scale_delta", 2e-6)
        self.current_mas_noise_scale = self.mas_noise_scale_initial

        # enc_p is set externally by build_synthesizer()
        self.enc_p = None

        # Variant E: F0 prediction head (set externally)
        self.f0_head = None

        # Variant F flag: if True, dp expects tone argument
        self.use_tone_duration = kwargs.get("use_tone_duration", False)
        # tone is stored here during forward for DP access
        self._tone = None

        # Decoder
        self.dec = Generator(
            inter_channels, resblock, resblock_kernel_sizes,
            resblock_dilation_sizes, upsample_rates,
            upsample_initial_channel, upsample_kernel_sizes,
            gin_channels=gin_channels,
        )

        # Posterior Encoder
        self.enc_q = PosteriorEncoder(
            spec_channels, inter_channels, hidden_channels,
            5, 1, 16, gin_channels=gin_channels,
        )

        # Flow
        self.flow = ResidualCouplingTransformersBlock(
            inter_channels, hidden_channels, 5, 1, 4,
            gin_channels=gin_channels,
            use_transformer_flows=self.use_transformer_flows,
            transformer_flow_type=self.transformer_flow_type,
        )

        # Duration Predictor
        if use_sdp:
            self.dp = StochasticDurationPredictor(
                hidden_channels, 192, 3, 0.5, 4, gin_channels=gin_channels,
            )
        else:
            self.dp = DurationPredictor(
                hidden_channels, 256, 3, 0.5, gin_channels=gin_channels,
            )

        # Speaker embedding
        if n_speakers > 1:
            self.emb_g = nn.Embedding(n_speakers, gin_channels)

    # ------------------------------------------------------------------
    # Forward (training)
    # ------------------------------------------------------------------
    def forward(self, x, x_lengths, y, y_lengths, sid=None, tone=None):
        g = self.emb_g(sid).unsqueeze(-1) if self.n_speakers > 0 else None
        self._tone = tone  # store for tone-aware DP

        # --- Text encoder (tone passed through uniformly) ---
        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, tone=tone, g=g)

        # --- Variant E: F0 prediction from tonal encoder ---
        f0_pred = None
        if self.f0_head is not None and hasattr(self.enc_p, '_h_tone'):
            f0_pred = self.f0_head(self.enc_p._h_tone, x_mask)

        # --- Posterior encoder ---
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)

        # --- Flow ---
        z_p = self.flow(z, y_mask, g=g)

        # --- Monotonic alignment search ---
        with torch.no_grad():
            s_p_sq_r = torch.exp(-2 * logs_p)
            neg_cent1 = torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
            neg_cent2 = torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s_p_sq_r)
            neg_cent3 = torch.matmul(z_p.transpose(1, 2), m_p * s_p_sq_r)
            neg_cent4 = torch.sum(-0.5 * (m_p ** 2) * s_p_sq_r, [1], keepdim=True)
            neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4

            if self.use_noise_scaled_mas:
                epsilon = (
                    torch.std(neg_cent)
                    * torch.randn_like(neg_cent)
                    * self.current_mas_noise_scale
                )
                neg_cent = neg_cent + epsilon

            attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
            attn = (
                monotonic_align.maximum_path(neg_cent, attn_mask.squeeze(1))
                .unsqueeze(1).detach()
            )

        # --- Duration predictor (Variant F passes tone) ---
        w = attn.sum(2)
        dp_tone = self._tone if self.use_tone_duration else None
        if self.use_sdp:
            if self.use_tone_duration:
                l_length = self.dp(x, x_mask, tone=dp_tone, w=w, g=g)
                l_length = l_length / torch.sum(x_mask)
                logw = self.dp(x, x_mask, tone=dp_tone, g=g, reverse=True, noise_scale=1.0)
            else:
                l_length = self.dp(x, x_mask, w, g=g)
                l_length = l_length / torch.sum(x_mask)
                logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=1.0)
            logw_ = torch.log(w + 1e-6) * x_mask
        else:
            logw_ = torch.log(w + 1e-6) * x_mask
            if self.use_tone_duration:
                logw = self.dp(x, x_mask, tone=dp_tone, g=g)
            else:
                logw = self.dp(x, x_mask, g=g)
            l_length = torch.sum((logw - logw_) ** 2, [1, 2]) / torch.sum(x_mask)

        # --- Expand prior ---
        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        # --- Decode ---
        z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
        o = self.dec(z_slice, g=g)

        return (
            o, l_length, attn, ids_slice, x_mask, y_mask,
            (z, z_p, m_p, logs_p, m_q, logs_q),
            (x, logw, logw_),
            f0_pred,  # None unless Variant E+
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def infer(
        self, x, x_lengths, sid=None, tone=None,
        noise_scale=1, length_scale=1, noise_scale_w=1.0, max_len=None,
    ):
        g = self.emb_g(sid).unsqueeze(-1) if self.n_speakers > 0 else None

        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, tone=tone, g=g)

        dp_tone = tone if self.use_tone_duration else None
        if self.use_sdp:
            if self.use_tone_duration:
                logw = self.dp(x, x_mask, tone=dp_tone, g=g, reverse=True, noise_scale=noise_scale_w)
            else:
                logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
        else:
            if self.use_tone_duration:
                logw = self.dp(x, x_mask, tone=dp_tone, g=g)
            else:
                logw = self.dp(x, x_mask, g=g)

        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = commons.sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
        attn = commons.generate_path(w_ceil, attn_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)
        o = self.dec((z * y_mask)[:, :, :max_len], g=g)
        return o, attn, y_mask, (z, z_p, m_p, logs_p)

    # ------------------------------------------------------------------
    # Voice conversion (unchanged from baseline)
    # ------------------------------------------------------------------
    def voice_conversion(self, y, y_lengths, sid_src, sid_tgt):
        g_src = self.emb_g(sid_src).unsqueeze(-1)
        g_tgt = self.emb_g(sid_tgt).unsqueeze(-1)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g_src)
        z_p = self.flow(z, y_mask, g=g_src)
        z_hat = self.flow(z_p, y_mask, g=g_tgt, reverse=True)
        o_hat = self.dec(z_hat * y_mask, g=g_tgt)
        return o_hat, y_mask, (z, z_p, z_hat)
