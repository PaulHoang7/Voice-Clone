"""
Extended VITS2 models with tone embedding support (Variant B).

TextEncoderWithTone: Separate tone embedding concatenated with phoneme embedding.
SynthesizerTrnTone: Extended SynthesizerTrn that passes tone through the pipeline.

Imports base classes from vits2_pytorch/ without modifying them.
"""

import copy
import math
import sys
import os

import torch
from torch import nn
from torch.nn import functional as F

# Add vits2_pytorch to path
_VITS2_DIR = os.path.join(os.path.dirname(__file__), '../../vits2_pytorch')
if _VITS2_DIR not in sys.path:
    sys.path.insert(0, os.path.abspath(_VITS2_DIR))

import attentions
import commons
import modules
import monotonic_align
from models import (
    SynthesizerTrn,
    StochasticDurationPredictor,
    DurationPredictor,
    TextEncoder,
    PosteriorEncoder,
    Generator,
    ResidualCouplingTransformersBlock,
    ResidualCouplingBlock,
    MultiPeriodDiscriminator,
    DurationDiscriminatorV1,
    DurationDiscriminatorV2,
    AVAILABLE_FLOW_TYPES,
)


class TextEncoderWithTone(nn.Module):
    """TextEncoder with separate tone embedding (Variant B).

    Architecture:
        phoneme_emb [hidden_channels] + tone_emb [tone_emb_dim]
        -> concat -> Linear -> [hidden_channels]
        -> Transformer Encoder (same as baseline)
        -> projection to prior stats (mu, sigma)

    The merge_proj is initialized to identity-like for smooth warmstart:
        weight[:, :hidden_channels] ~ eye(hidden_channels)
        weight[:, hidden_channels:] ~ small random
        bias ~ zeros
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
        tone_emb_dim=32,
        gin_channels=0,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.n_tones = n_tones
        self.tone_emb_dim = tone_emb_dim
        self.gin_channels = gin_channels

        # Phoneme embedding (same as baseline TextEncoder)
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)

        # Tone embedding (NEW)
        self.tone_emb = nn.Embedding(n_tones, tone_emb_dim)
        nn.init.normal_(self.tone_emb.weight, 0.0, tone_emb_dim ** -0.5)

        # Merge projection: concat(phoneme_emb, tone_emb) -> hidden_channels
        self.merge_proj = nn.Linear(hidden_channels + tone_emb_dim, hidden_channels)

        # Transformer encoder (same as baseline)
        self.encoder = attentions.Encoder(
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
            gin_channels=gin_channels,
        )

        # Output projection to prior stats (same as baseline)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def init_merge_proj_identity(self):
        """Initialize merge_proj for smooth warmstart from baseline.

        Sets the phoneme portion to identity and tone portion to small noise,
        so the initial output is approximately equal to the baseline.
        """
        with torch.no_grad():
            h = self.hidden_channels
            self.merge_proj.weight[:, :h] = torch.eye(h)
            self.merge_proj.weight[:, h:] = 0.01 * torch.randn(
                h, self.tone_emb_dim
            )
            self.merge_proj.bias.zero_()

    def forward(self, x, x_lengths, tone=None, g=None):
        # Phoneme embedding
        x_emb = self.emb(x) * math.sqrt(self.hidden_channels)  # [b, t, h]

        # Tone embedding and fusion
        if tone is not None:
            tone_emb = self.tone_emb(tone)  # [b, t, tone_emb_dim]
            x_emb = torch.cat([x_emb, tone_emb], dim=-1)  # [b, t, h + tone_emb_dim]
            x_emb = self.merge_proj(x_emb)  # [b, t, h]

        x_emb = torch.transpose(x_emb, 1, -1)  # [b, h, t]
        x_mask = torch.unsqueeze(
            commons.sequence_mask(x_lengths, x_emb.size(2)), 1
        ).to(x_emb.dtype)

        x_emb = self.encoder(x_emb * x_mask, x_mask, g=g)
        stats = self.proj(x_emb) * x_mask

        m, logs = torch.split(stats, self.out_channels, dim=1)
        return x_emb, m, logs, x_mask


class SynthesizerTrnTone(nn.Module):
    """Extended SynthesizerTrn with tone embedding support.

    When use_tone_embedding=True (Variant B), uses TextEncoderWithTone
    instead of TextEncoder. The forward() and infer() methods accept
    an optional `tone` argument.

    This is a standalone class (not subclassed from SynthesizerTrn) because
    the forward/infer methods need to inject `tone` into the enc_p call,
    and the rest of the logic depends on enc_p's output.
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
        self.resblock = resblock
        self.resblock_kernel_sizes = resblock_kernel_sizes
        self.resblock_dilation_sizes = resblock_dilation_sizes
        self.upsample_rates = upsample_rates
        self.upsample_initial_channel = upsample_initial_channel
        self.upsample_kernel_sizes = upsample_kernel_sizes
        self.segment_size = segment_size
        self.n_speakers = n_speakers
        self.gin_channels = gin_channels

        self.use_spk_conditioned_encoder = kwargs.get(
            "use_spk_conditioned_encoder", False
        )
        self.use_transformer_flows = kwargs.get("use_transformer_flows", False)
        self.transformer_flow_type = kwargs.get(
            "transformer_flow_type", "mono_layer_post_residual"
        )
        if self.use_transformer_flows:
            assert (
                self.transformer_flow_type in AVAILABLE_FLOW_TYPES
            ), f"transformer_flow_type must be one of {AVAILABLE_FLOW_TYPES}"
        self.use_sdp = use_sdp
        self.use_noise_scaled_mas = kwargs.get("use_noise_scaled_mas", False)
        self.mas_noise_scale_initial = kwargs.get("mas_noise_scale_initial", 0.01)
        self.noise_scale_delta = kwargs.get("noise_scale_delta", 2e-6)
        self.current_mas_noise_scale = self.mas_noise_scale_initial

        # Tone embedding config
        self.use_tone_embedding = kwargs.get("use_tone_embedding", False)
        n_tones = kwargs.get("n_tones", 8)
        tone_emb_dim = kwargs.get("tone_emb_dim", 32)

        if self.use_spk_conditioned_encoder and gin_channels > 0:
            self.enc_gin_channels = gin_channels
        else:
            self.enc_gin_channels = 0

        # Text Encoder (conditionally use tone variant)
        if self.use_tone_embedding:
            self.enc_p = TextEncoderWithTone(
                n_vocab,
                inter_channels,
                hidden_channels,
                filter_channels,
                n_heads,
                n_layers,
                kernel_size,
                p_dropout,
                n_tones=n_tones,
                tone_emb_dim=tone_emb_dim,
                gin_channels=self.enc_gin_channels,
            )
        else:
            self.enc_p = TextEncoder(
                n_vocab,
                inter_channels,
                hidden_channels,
                filter_channels,
                n_heads,
                n_layers,
                kernel_size,
                p_dropout,
                gin_channels=self.enc_gin_channels,
            )

        # Decoder
        self.dec = Generator(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
        )

        # Posterior Encoder
        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            5,
            1,
            16,
            gin_channels=gin_channels,
        )

        # Flow
        self.flow = ResidualCouplingTransformersBlock(
            inter_channels,
            hidden_channels,
            5,
            1,
            4,
            gin_channels=gin_channels,
            use_transformer_flows=self.use_transformer_flows,
            transformer_flow_type=self.transformer_flow_type,
        )

        # Duration Predictor
        if use_sdp:
            self.dp = StochasticDurationPredictor(
                hidden_channels, 192, 3, 0.5, 4, gin_channels=gin_channels
            )
        else:
            self.dp = DurationPredictor(
                hidden_channels, 256, 3, 0.5, gin_channels=gin_channels
            )

        # Speaker embedding
        if n_speakers > 1:
            self.emb_g = nn.Embedding(n_speakers, gin_channels)

    def forward(self, x, x_lengths, y, y_lengths, sid=None, tone=None, g=None):
        if g is None:
            if self.n_speakers > 0:
                g = self.emb_g(sid).unsqueeze(-1)  # [b, h, 1]
            else:
                g = None

        # Text encoder (with optional tone)
        if self.use_tone_embedding and tone is not None:
            x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, tone=tone, g=g)
        else:
            x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)

        # Posterior encoder
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)

        # Flow
        z_p = self.flow(z, y_mask, g=g)

        # Monotonic alignment search
        with torch.no_grad():
            s_p_sq_r = torch.exp(-2 * logs_p)
            neg_cent1 = torch.sum(
                -0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True
            )
            neg_cent2 = torch.matmul(
                -0.5 * (z_p ** 2).transpose(1, 2), s_p_sq_r
            )
            neg_cent3 = torch.matmul(
                z_p.transpose(1, 2), (m_p * s_p_sq_r)
            )
            neg_cent4 = torch.sum(
                -0.5 * (m_p ** 2) * s_p_sq_r, [1], keepdim=True
            )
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
                .unsqueeze(1)
                .detach()
            )

        w = attn.sum(2)
        if self.use_sdp:
            l_length = self.dp(x, x_mask, w, g=g)
            l_length = l_length / torch.sum(x_mask)
            logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=1.0)
            logw_ = torch.log(w + 1e-6) * x_mask
        else:
            logw_ = torch.log(w + 1e-6) * x_mask
            logw = self.dp(x, x_mask, g=g)
            l_length = torch.sum((logw - logw_) ** 2, [1, 2]) / torch.sum(x_mask)

        # Expand prior
        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_slice, ids_slice = commons.rand_slice_segments(
            z, y_lengths, self.segment_size
        )
        o = self.dec(z_slice, g=g)

        return (
            o,
            l_length,
            attn,
            ids_slice,
            x_mask,
            y_mask,
            (z, z_p, m_p, logs_p, m_q, logs_q),
            (x, logw, logw_),
        )

    def infer(
        self,
        x,
        x_lengths,
        sid=None,
        tone=None,
        noise_scale=1,
        length_scale=1,
        noise_scale_w=1.0,
        max_len=None,
        g=None,
    ):
        if g is None:
            if self.n_speakers > 0:
                g = self.emb_g(sid).unsqueeze(-1)
            else:
                g = None

        # Text encoder (with optional tone)
        if self.use_tone_embedding and tone is not None:
            x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, tone=tone, g=g)
        else:
            x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)

        if self.use_sdp:
            logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
        else:
            logw = self.dp(x, x_mask, g=g)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = torch.unsqueeze(
            commons.sequence_mask(y_lengths, None), 1
        ).to(x_mask.dtype)
        attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
        attn = commons.generate_path(w_ceil, attn_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)
        o = self.dec((z * y_mask)[:, :, :max_len], g=g)
        return o, attn, y_mask, (z, z_p, m_p, logs_p)

    def voice_conversion(self, y, y_lengths, sid_src, sid_tgt):
        assert self.n_speakers > 0, "n_speakers have to be larger than 0."
        g_src = self.emb_g(sid_src).unsqueeze(-1)
        g_tgt = self.emb_g(sid_tgt).unsqueeze(-1)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g_src)
        z_p = self.flow(z, y_mask, g=g_src)
        z_hat = self.flow(z_p, y_mask, g=g_tgt, reverse=True)
        o_hat = self.dec(z_hat * y_mask, g=g_tgt)
        return o_hat, y_mask, (z, z_p, z_hat)
