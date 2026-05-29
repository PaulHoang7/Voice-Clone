"""
Encoder factory for VITS2 variants.

Each variant swaps only the text encoder; the rest of SynthesizerTrn is shared.

Variant mapping:
    A  → baseline TextEncoder           (vits2_pytorch/models.py)
    B  → TextEncoderWithTone            (encoders/tone_embedding.py)
    C  → DualPathEncoder                (encoders/dual_path.py)
    D  → DualPathEncoder + CrossAttn    (encoders/dual_path.py, cross_attn=True)
    E  → same as D (extra F0 loss head handled in synthesizer)
    F  → same as E (duration predictor change handled in synthesizer)
"""

import sys
import os

_VITS2_DIR = os.path.join(os.path.dirname(__file__), '../../../vits2_pytorch')
if _VITS2_DIR not in sys.path:
    sys.path.insert(0, os.path.abspath(_VITS2_DIR))

from models import TextEncoder  # Variant A baseline


def build_encoder(hps, n_vocab, enc_gin_channels=0):
    """Build the text encoder based on config.

    Args:
        hps: HParams with hps.model containing variant flags.
        n_vocab: vocabulary size (len(symbols)).
        enc_gin_channels: gin_channels for speaker-conditioned encoder (0 = off).

    Returns:
        nn.Module: the text encoder.
    """
    m = hps.model
    variant = getattr(m, "variant", None)

    common = dict(
        n_vocab=n_vocab,
        out_channels=m.inter_channels,
        hidden_channels=m.hidden_channels,
        filter_channels=m.filter_channels,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        kernel_size=m.kernel_size,
        p_dropout=m.p_dropout,
        gin_channels=enc_gin_channels,
    )

    # --- Variant C / D: Dual-Path Encoder ---
    if variant in ("C", "D", "E", "F"):
        from .dual_path import DualPathEncoder
        use_cross_attn = variant in ("D", "E", "F")
        return DualPathEncoder(
            **common,
            n_tones=getattr(m, "n_tones", 8),
            tonal_n_layers=getattr(m, "tonal_n_layers", 3),
            tonal_hidden_channels=getattr(m, "tonal_hidden_channels", m.hidden_channels),
            use_cross_attention=use_cross_attn,
            cross_attn_n_heads=getattr(m, "cross_attn_n_heads", m.n_heads),
            fusion_type=getattr(m, "fusion_type", "concat"),
        )

    # --- Variant B: Tone Embedding ---
    if getattr(m, "use_tone_embedding", False):
        from .tone_embedding import TextEncoderWithTone
        return TextEncoderWithTone(
            **common,
            n_tones=getattr(m, "n_tones", 8),
            tone_emb_dim=getattr(m, "tone_emb_dim", 32),
        )

    # --- Variant A: Baseline ---
    return TextEncoder(
        common["n_vocab"],
        common["out_channels"],
        common["hidden_channels"],
        common["filter_channels"],
        common["n_heads"],
        common["n_layers"],
        common["kernel_size"],
        common["p_dropout"],
        gin_channels=enc_gin_channels,
    )
