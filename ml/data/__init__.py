"""
ml/data — Audio dataset, augmentation, and speaker-disjoint split utilities.

Public API
----------
    AudioDataset          core PyTorch Dataset
    Compose               chain multiple augmentors
    AddGaussianNoise      SNR-based white-noise injection
    VolumeJitter          random gain perturbation
    MP3Compression        encode→decode round-trip (codec artifact simulation)
    make_speaker_disjoint_splits   build leakage-free train/val/test DataFrames
"""

from .dataset import AudioDataset, SAMPLE_RATE, SEGMENT_SAMPLES
from .augment import Compose, AddGaussianNoise, VolumeJitter, MP3Compression
from .splits import make_speaker_disjoint_splits

__all__ = [
    "AudioDataset",
    "SAMPLE_RATE",
    "SEGMENT_SAMPLES",
    "Compose",
    "AddGaussianNoise",
    "VolumeJitter",
    "MP3Compression",
    "make_speaker_disjoint_splits",
]
