"""
Model factory for VITS2 variants.

Usage:
    from Capstone_project.models import build_synthesizer

    net_g = build_synthesizer(hps, n_vocab=187)
"""

import sys
import os

_VITS2_DIR = os.path.join(os.path.dirname(__file__), '../../vits2_pytorch')
if _VITS2_DIR not in sys.path:
    sys.path.insert(0, os.path.abspath(_VITS2_DIR))


def build_synthesizer(hps, n_vocab):
    """Build the correct SynthesizerTrn based on hps.model.variant.

    Variant A/B: uses models_tone.SynthesizerTrnTone (backward compat).
    Variant C+:  uses synthesizer.SynthesizerTrn + encoders.build_encoder().

    Args:
        hps: HParams from config JSON.
        n_vocab: vocabulary size (len(symbols)).
    Returns:
        nn.Module: the synthesizer, ready for .cuda().
    """
    variant = getattr(hps.model, "variant", None)

    # --- Variant A or B: use existing SynthesizerTrnTone ---
    if variant is None or variant in ("A", "B"):
        from .models_tone import SynthesizerTrnTone
        return SynthesizerTrnTone(
            n_vocab,
            hps.data.filter_length // 2 + 1
            if not getattr(hps.data, "use_mel_posterior_encoder", False)
            else hps.data.n_mel_channels,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **hps.model,
        )

    # --- Variant C through F: shared synthesizer + pluggable encoder ---
    from .synthesizer import SynthesizerTrn
    from .encoders import build_encoder

    # Determine posterior channels
    if getattr(hps.data, "use_mel_posterior_encoder", False):
        posterior_channels = hps.data.n_mel_channels
    else:
        posterior_channels = hps.data.filter_length // 2 + 1

    # Determine encoder gin_channels
    use_spk_cond = getattr(hps.model, "use_spk_conditioned_encoder", False)
    enc_gin = hps.model.gin_channels if (use_spk_cond and hps.model.gin_channels > 0) else 0

    # Build synthesizer shell (enc_p=None initially)
    net_g = SynthesizerTrn(
        n_vocab,
        posterior_channels,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )

    # Build and attach encoder
    enc_p = build_encoder(hps, n_vocab=n_vocab, enc_gin_channels=enc_gin)
    net_g.enc_p = enc_p

    # --- Attach F0 prediction head if c_f0 > 0 in config (D-v2, E, F) ---
    if variant in ("E", "F") or getattr(hps.train, "c_f0", 0) > 0:
        from .modules.f0_predictor import F0PredictionHead
        net_g.f0_head = F0PredictionHead(hps.model.hidden_channels)

    # --- Variant F: replace DP with tone-aware version ---
    if variant == "F":
        from .modules.tone_duration import ToneAwareDurationPredictor
        net_g.dp = ToneAwareDurationPredictor(
            hidden_channels=hps.model.hidden_channels,
            n_tones=getattr(hps.model, "n_tones", 8),
            tone_emb_dim=getattr(hps.model, "tone_dp_emb_dim", 16),
            use_sdp=hps.model.use_sdp,
            gin_channels=hps.model.gin_channels if hps.data.n_speakers > 0 else 0,
        )
        net_g.use_tone_duration = True

    return net_g
