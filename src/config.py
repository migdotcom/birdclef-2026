"""
BirdCLEF+ 2026 baseline configuration.

All constants from the mathematical formulation (v9) are defined here.
If an implementation decision conflicts with this file, this file wins.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class AudioConfig:
    sr: int = 32000
    duration: int = 5  # seconds per clip/window
    n_mels: int = 128
    n_fft: int = 2048
    hop_length: int = 512
    fmin: int = 50
    fmax: int = 14000

    @property
    def target_samples(self) -> int:
        return self.sr * self.duration


@dataclass
class LabelConfig:
    """Baseline constants from spec Table 54."""
    K: int = 234                    # total target taxa
    n_soundscape_only: int = 28     # |O|, taxa with no clip supervision
    alpha: float = 0.35             # secondary-label weight (Eq 15)
    eta_p: float = 0.5              # primary-clip count weight (Eq 18)
    eta_s: float = 0.35             # secondary-clip count weight (Eq 18)
    epsilon: float = 1.0            # class-weight stability constant (Eq 19)
    gamma: float = 0.5              # class-weight tempering exponent (Eq 19)
    lambda_clip: float = 1.0        # clip loss weight (Eq 21)
    lambda_scape: float = 1.5       # soundscape loss weight (Eq 21)
    lambda_rank: float = 0.0        # ranking loss weight (Eq 21), off in baseline


@dataclass
class ModelConfig:
    backbone: str = "tf_efficientnet_b0_ns"
    pretrained: bool = True
    head_hidden: int = 512
    head_dropout: float = 0.3


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-5
    n_folds: int = 5
    fold: int = 0
    clip_scape_ratio: float = 0.7   # fraction of batch that is clips
    num_workers: int = 2
    label_smoothing: float = 0.0    # not used with BCE, kept for reference


@dataclass
class PathConfig:
    data_dir: str = ""
    output_dir: str = ""
    train_csv: str = "train.csv"
    taxonomy_csv: str = "taxonomy.csv"
    soundscape_labels_csv: str = "train_soundscapes_labels.csv"
    sample_submission_csv: str = "sample_submission.csv"
    train_audio_dir: str = "train_audio"
    train_soundscapes_dir: str = "train_soundscapes"
    test_soundscapes_dir: str = "test_soundscapes"

    def resolve(self, name: str) -> Path:
        return Path(self.data_dir) / getattr(self, name)


@dataclass
class CFG:
    audio: AudioConfig = field(default_factory=AudioConfig)
    label: LabelConfig = field(default_factory=LabelConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # Populated at runtime by reading taxonomy vs train_audio dirs
    soundscape_only_taxa: set = field(default_factory=set)
    label2idx: dict = field(default_factory=dict)
    idx2label: dict = field(default_factory=dict)
    all_labels: list = field(default_factory=list)

    def setup_labels(self, taxonomy_labels: list[str], clip_labels: set[str]):
        """Compute label mappings and soundscape-only taxa set."""
        self.all_labels = sorted(taxonomy_labels)
        self.label2idx = {l: i for i, l in enumerate(self.all_labels)}
        self.idx2label = {i: l for l, i in self.label2idx.items()}
        self.soundscape_only_taxa = set(taxonomy_labels) - clip_labels
        assert len(self.all_labels) == self.label.K, (
            f"Expected {self.label.K} taxa, got {len(self.all_labels)}"
        )
