"""
Branch implementations (Equations 6-8).

Every branch follows the same protocol:
    - has an `embed_dim` attribute
    - forward(waveform) → embedding tensor of shape (B, embed_dim)

Phase 1: MelCNNBranch only.
Phase 2: Add SSLBranch here — same interface, plugs into BirdModel unchanged.
"""

from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn
import timm
import torchaudio

from src.config import AudioConfig


@runtime_checkable
class Branch(Protocol):
    embed_dim: int

    def forward(self, waveform: torch.Tensor) -> torch.Tensor: ...


class MelCNNBranch(nn.Module):
    """Spectrogram → CNN branch (Equations 6-7).

    Converts raw waveform to log-mel spectrogram on the fly,
    then passes through a pretrained EfficientNet backbone.
    """

    def __init__(
        self,
        backbone_name: str = "tf_efficientnet_b0_ns",
        pretrained: bool = True,
        audio_cfg: AudioConfig | None = None,
    ):
        super().__init__()
        cfg = audio_cfg or AudioConfig()

        # Mel spectrogram transform (runs on GPU with the model)
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sr,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.fmin,
            f_max=cfg.fmax,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
            stype="power", top_db=80
        )

        # Backbone
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, in_chans=3, num_classes=0
        )
        # num_classes=0 removes the classifier head, returns pooled features
        self.embed_dim = self.backbone.num_features  # 1280 for efficientnet_b0

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, num_samples) raw audio

        Returns:
            embedding: (B, embed_dim)
        """
        # Waveform → mel spectrogram: (B, n_mels, time)
        mel = self.mel_spec(waveform)
        mel = self.amplitude_to_db(mel)

        # Normalize per-example to [0, 1]
        B = mel.shape[0]
        mel_flat = mel.reshape(B, -1)
        mel_min = mel_flat.min(dim=1, keepdim=True).values
        mel_max = mel_flat.max(dim=1, keepdim=True).values
        mel_flat = (mel_flat - mel_min) / (mel_max - mel_min + 1e-6)
        mel = mel_flat.reshape(mel.shape)

        # Stack to 3 channels for pretrained CNN: (B, 3, n_mels, time)
        mel = mel.unsqueeze(1).expand(-1, 3, -1, -1)

        return self.backbone(mel)


# ---------- Phase 2 placeholder ----------
# class SSLBranch(nn.Module):
#     """Pretrained SSL raw-audio branch (Equation 8).
#
#     Loads a pretrained audio transformer (BEATs, HuBERT, etc.),
#     resamples to 16kHz, and pools frame-level outputs to clip-level.
#     """
#     embed_dim = 768
#
#     def __init__(self, model_name="beats", pretrained=True, audio_cfg=None):
#         super().__init__()
#         ...
#
#     def forward(self, waveform):
#         resampled = torchaudio.functional.resample(waveform, 32000, 16000)
#         frame_embeddings = self.encoder(resampled)
#         return frame_embeddings.mean(dim=1)  # mean pool
