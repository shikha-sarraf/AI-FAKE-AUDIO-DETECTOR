"""
ml/data/dataset.py
==================
Core PyTorch Dataset for deepfake audio detection.

Each item returned by __getitem__ is a dict:

    {
        "waveform":   torch.Tensor  shape (1, SEGMENT_SAMPLES)   float32 in [-1, 1]
        "label":      int           0 = genuine / real
                                    1 = spoof / fake
        "speaker_id": str           speaker identifier (for speaker-level analysis)
        "path":       str           absolute path to the source audio file
    }

The pipeline applied to every file:
    1.  Load with torchaudio (any sample rate, any channel count)
    2.  Mix down to mono  (mean across channels)
    3.  Resample to SAMPLE_RATE (16 000 Hz)
    4.  Pad with zeros OR randomly crop to SEGMENT_SAMPLES (4 s = 64 000 samples)
    5.  Apply optional augmentation  (training only)
    6.  Clamp to [-1, 1]

Usage
-----
    from ml.data import AudioDataset, Compose, AddGaussianNoise, VolumeJitter

    aug = Compose([AddGaussianNoise(min_snr_db=10, max_snr_db=40),
                   VolumeJitter(min_gain_db=-6, max_gain_db=6)])

    train_ds = AudioDataset.from_csv("splits/train.csv", augmentor=aug)
    val_ds   = AudioDataset.from_csv("splits/val.csv")

    loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True,
                                          num_workers=4, pin_memory=True)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Optional, Union

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

# ── Constants ─────────────────────────────────────────────────────────────────
SAMPLE_RATE: int = 16_000          # Hz — all audio is resampled to this
SEGMENT_SAMPLES: int = 64_000      # 4 seconds × 16 000 Hz

# Expected manifest column names (can be overridden via the constructor)
_COL_PATH       = "path"
_COL_LABEL      = "label"
_COL_SPEAKER    = "speaker_id"

# Label string → int mapping (case-insensitive)
_LABEL_MAP: Dict[str, int] = {
    "real": 0, "genuine": 0, "bonafide": 0, "0": 0,
    "fake": 1, "spoof":   1, "spoofed":  1, "1": 1,
}


class AudioDataset(Dataset):
    """
    Loads audio files listed in a pandas DataFrame manifest.

    Parameters
    ----------
    manifest : pd.DataFrame
        Must contain at minimum the columns ``path``, ``label``, ``speaker_id``.
        ``label`` can be an int (0/1) or a string ('real'/'spoof'/'bonafide'/…).
    augmentor : callable, optional
        Any callable with signature ``augmentor(waveform: Tensor, sr: int) -> Tensor``.
        Applied only when ``training=True``.
    training : bool
        Enables augmentation and random cropping.  Set False for val/test.
    sample_rate : int
        Target sample rate.  Default: 16 000 Hz.
    segment_samples : int
        Fixed waveform length in samples.  Default: 64 000 (4 s @ 16 kHz).
    col_path, col_label, col_speaker : str
        Column name overrides for non-standard CSVs.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        *,
        augmentor: Optional[Callable] = None,
        training: bool = False,
        sample_rate: int = SAMPLE_RATE,
        segment_samples: int = SEGMENT_SAMPLES,
        col_path: str = _COL_PATH,
        col_label: str = _COL_LABEL,
        col_speaker: str = _COL_SPEAKER,
    ) -> None:
        super().__init__()

        # Validate required columns
        for col in (col_path, col_label, col_speaker):
            if col not in manifest.columns:
                raise ValueError(
                    f"Manifest is missing required column '{col}'. "
                    f"Available columns: {list(manifest.columns)}"
                )

        self.manifest        = manifest.reset_index(drop=True)
        self.augmentor       = augmentor
        self.training        = training
        self.sample_rate     = sample_rate
        self.segment_samples = segment_samples
        self._col_path       = col_path
        self._col_label      = col_label
        self._col_speaker    = col_speaker

        # Pre-build a resampler cache  {original_sr: Resample transform}
        # Populated lazily in _load_audio to avoid importing until needed.
        self._resamplers: Dict[int, torchaudio.transforms.Resample] = {}

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_csv(
        cls,
        csv_path: Union[str, Path],
        **kwargs,
    ) -> "AudioDataset":
        """
        Convenience constructor that reads a CSV manifest and returns a dataset.

        Example
        -------
            ds = AudioDataset.from_csv("splits/train.csv", training=True, augmentor=aug)
        """
        df = pd.read_csv(csv_path, dtype={_COL_SPEAKER: str})
        return cls(df, **kwargs)

    # ── Dataset protocol ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.manifest.iloc[idx]

        path       = str(row[self._col_path])
        raw_label  = row[self._col_label]
        speaker_id = str(row[self._col_speaker])
        label      = self._parse_label(raw_label, path)

        # 1–4: load → mono → resample → fix length
        waveform = self._load_audio(path)

        # 5: augment (training only)
        if self.training and self.augmentor is not None:
            waveform = self.augmentor(waveform, self.sample_rate)

        # 6: safety clamp
        waveform = waveform.clamp(-1.0, 1.0)

        return {
            "waveform":   waveform,        # (1, SEGMENT_SAMPLES) float32
            "label":      label,            # int  0=real  1=spoof
            "speaker_id": speaker_id,
            "path":       path,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_audio(self, path: str) -> torch.Tensor:
        """
        Load an audio file and return a fixed-length mono waveform tensor.

        Steps
        -----
        1. ``torchaudio.load`` — reads file (wav / flac / mp3 / ogg / …)
        2. Mix channels to mono by averaging
        3. Resample to ``self.sample_rate``
        4. Pad with zeros or crop to ``self.segment_samples``
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Audio file not found: {path!r}")

        waveform, sr = torchaudio.load(path)   # (C, T)

        # Step 2 — mono mix-down
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)  # (1, T)

        # Step 3 — resample
        if sr != self.sample_rate:
            if sr not in self._resamplers:
                self._resamplers[sr] = torchaudio.transforms.Resample(
                    orig_freq=sr, new_freq=self.sample_rate
                )
            waveform = self._resamplers[sr](waveform)

        # Step 4 — pad / crop
        waveform = self._fix_length(waveform)

        return waveform  # (1, segment_samples) float32

    def _fix_length(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Ensure the waveform is exactly ``segment_samples`` long.

        * If shorter  → zero-pad at the end.
        * If longer   → random crop during training, centre crop during eval.
        """
        n = waveform.shape[-1]
        target = self.segment_samples

        if n < target:
            # Pad right with silence
            pad_len = target - n
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))

        elif n > target:
            if self.training:
                # Random crop — different position every epoch
                start = torch.randint(0, n - target + 1, (1,)).item()
            else:
                # Centre crop — deterministic for val/test
                start = (n - target) // 2
            waveform = waveform[..., start : start + target]

        return waveform  # guaranteed (1, target)

    @staticmethod
    def _parse_label(raw: object, path: str) -> int:
        """Convert a label value (int or string) to 0/1."""
        if isinstance(raw, (int, np.integer)):
            v = int(raw)
            if v not in (0, 1):
                raise ValueError(f"Integer label must be 0 or 1, got {v!r} ({path})")
            return v
        key = str(raw).strip().lower()
        if key not in _LABEL_MAP:
            raise ValueError(
                f"Unrecognised label {raw!r} in {path}. "
                f"Accepted values: {list(_LABEL_MAP)}"
            )
        return _LABEL_MAP[key]

    # ── Repr ──────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        n_real  = (self.manifest[self._col_label].apply(self._parse_label, path="") == 0).sum()
        n_spoof = len(self.manifest) - n_real
        return (
            f"AudioDataset("
            f"n={len(self)}, real={n_real}, spoof={n_spoof}, "
            f"sr={self.sample_rate}, seg={self.segment_samples/self.sample_rate:.1f}s, "
            f"training={self.training})"
        )
