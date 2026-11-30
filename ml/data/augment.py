"""
ml/data/augment.py
==================
On-the-fly audio augmentation transforms for deepfake detection training.

All transforms follow a consistent callable interface:

    transform(waveform: torch.Tensor, sr: int) -> torch.Tensor

Where ``waveform`` is shape ``(1, T)`` float32 in approximately [-1, 1].
The output has the same shape and dtype as the input.

Available transforms
---------------------
    AddGaussianNoise    White-noise injection at a random SNR
    VolumeJitter        Random gain (dB) applied uniformly to the waveform
    MP3Compression      Encode → decode round-trip that introduces codec artifacts
    Compose             Sequentially applies a list of transforms
    RandomApply         Wraps a single transform and applies it with probability p

Typical training augmentor
--------------------------
    from ml.data.augment import Compose, AddGaussianNoise, VolumeJitter, MP3Compression

    aug = Compose([
        AddGaussianNoise(min_snr_db=15, max_snr_db=40, p=0.4),
        VolumeJitter(min_gain_db=-6,  max_gain_db=6,  p=0.5),
        MP3Compression(min_bitrate=32, max_bitrate=128, p=0.3),
    ])

    # In AudioDataset: augmentor=aug, training=True
"""

from __future__ import annotations

import io
import logging
import warnings
from typing import List, Optional

import torch
import torchaudio

logger = logging.getLogger(__name__)

# ── Base / helpers ─────────────────────────────────────────────────────────────


class _BaseAugment:
    """Mixin that provides a probability gate and repr."""

    def __init__(self, p: float = 0.5) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = p

    def _should_apply(self) -> bool:
        return torch.rand(1).item() < self.p

    def apply(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if self._should_apply():
            return self.apply(waveform, sr)
        return waveform

    def __repr__(self) -> str:
        attrs = ", ".join(
            f"{k}={v!r}" for k, v in self.__dict__.items() if not k.startswith("_")
        )
        return f"{self.__class__.__name__}({attrs})"


# ── Transforms ─────────────────────────────────────────────────────────────────


class AddGaussianNoise(_BaseAugment):
    """
    Add white Gaussian noise at a uniformly sampled SNR.

    The noise level is computed per-utterance from the signal RMS power so that
    quiet and loud recordings receive the same perceived noise intensity.

    Parameters
    ----------
    min_snr_db : float
        Lower bound of the SNR range (dB).  E.g. 10 dB = moderately noisy.
    max_snr_db : float
        Upper bound of the SNR range (dB).  E.g. 40 dB = barely perceptible.
    p : float
        Probability of applying this transform.  Default: 0.5.
    """

    def __init__(
        self,
        min_snr_db: float = 10.0,
        max_snr_db: float = 40.0,
        p: float = 0.5,
    ) -> None:
        super().__init__(p)
        if min_snr_db >= max_snr_db:
            raise ValueError("min_snr_db must be strictly less than max_snr_db")
        self.min_snr_db = min_snr_db
        self.max_snr_db = max_snr_db

    def apply(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        # Sample a target SNR for this utterance
        snr_db = (
            torch.rand(1).item() * (self.max_snr_db - self.min_snr_db)
            + self.min_snr_db
        )

        # Compute signal power (avoid log(0) with a small epsilon)
        signal_power = waveform.pow(2).mean().clamp(min=1e-9)

        # Desired noise power from SNR definition: SNR = 10·log10(P_s / P_n)
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise_std   = noise_power.sqrt()

        noise = torch.randn_like(waveform) * noise_std
        return waveform + noise


class VolumeJitter(_BaseAugment):
    """
    Apply a random gain (in dB) uniformly sampled from [min_gain_db, max_gain_db].

    A gain of 0 dB is the identity.  Negative values attenuate; positive amplify.
    The result is **not** clamped here — AudioDataset.clamp(-1,1) handles that.

    Parameters
    ----------
    min_gain_db : float
        Minimum gain.  Default: -6 dB (≈ half amplitude).
    max_gain_db : float
        Maximum gain.  Default: +6 dB (≈ double amplitude).
    p : float
        Probability of applying this transform.  Default: 0.5.
    """

    def __init__(
        self,
        min_gain_db: float = -6.0,
        max_gain_db: float = 6.0,
        p: float = 0.5,
    ) -> None:
        super().__init__(p)
        self.min_gain_db = min_gain_db
        self.max_gain_db = max_gain_db

    def apply(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        gain_db = (
            torch.rand(1).item() * (self.max_gain_db - self.min_gain_db)
            + self.min_gain_db
        )
        gain_linear = 10.0 ** (gain_db / 20.0)
        return waveform * gain_linear


class MP3Compression(_BaseAugment):
    """
    Simulate MP3 codec artifacts by encoding to MP3 in-memory and decoding back.

    This mimics real-world transmission pipelines where audio is stored or sent
    as compressed MP3, a common post-processing step that anti-spoofing models
    must be robust to.

    Requires torchaudio built with FFmpeg or SoX MP3 support.  If the encode/
    decode round-trip fails (missing codec), a warning is logged once and the
    original waveform is returned unchanged.

    Parameters
    ----------
    min_bitrate : int
        Minimum MP3 bitrate in kbps.  Default: 32.
    max_bitrate : int
        Maximum MP3 bitrate in kbps.  Default: 128.
        Bitrate is sampled uniformly from the set of standard MP3 bitrates
        within [min_bitrate, max_bitrate].
    p : float
        Probability of applying this transform.  Default: 0.3.
    """

    # Standard MP3 bitrates (kbps)
    _STANDARD_BITRATES: List[int] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]

    # Flag so we warn only once per session if the codec is unavailable
    _warned: bool = False

    def __init__(
        self,
        min_bitrate: int = 32,
        max_bitrate: int = 128,
        p: float = 0.3,
    ) -> None:
        super().__init__(p)
        self.min_bitrate = min_bitrate
        self.max_bitrate = max_bitrate

        # Pre-filter to the valid standard bitrates in the requested range
        self._bitrates = [
            b for b in self._STANDARD_BITRATES
            if min_bitrate <= b <= max_bitrate
        ]
        if not self._bitrates:
            raise ValueError(
                f"No standard MP3 bitrates between {min_bitrate} and {max_bitrate} kbps. "
                f"Available: {self._STANDARD_BITRATES}"
            )

    def apply(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        # Pick a random bitrate from the pre-filtered list
        bitrate = self._bitrates[torch.randint(len(self._bitrates), (1,)).item()]

        try:
            return self._mp3_roundtrip(waveform, sr, bitrate)
        except Exception as exc:
            if not MP3Compression._warned:
                warnings.warn(
                    f"MP3Compression: encode/decode failed ({exc}). "
                    "Returning original waveform. "
                    "Install torchaudio with FFmpeg support to enable this augmentation.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                MP3Compression._warned = True
            return waveform

    @staticmethod
    def _mp3_roundtrip(
        waveform: torch.Tensor, sr: int, bitrate_kbps: int
    ) -> torch.Tensor:
        """
        Encode waveform to an in-memory MP3 buffer and decode it back.

        Uses ``torchaudio.save`` / ``torchaudio.load`` on a ``io.BytesIO`` buffer
        so no temporary files are written to disk.
        """
        buf = io.BytesIO()

        # torchaudio.save accepts compression as a float for MP3:
        # negative values → CBR bitrate in kbps (e.g., -128.0 → 128 kbps)
        torchaudio.save(
            buf,
            waveform,
            sr,
            format="mp3",
            compression=-float(bitrate_kbps),
        )
        buf.seek(0)

        decoded, decoded_sr = torchaudio.load(buf, format="mp3")

        # The decoded waveform may differ slightly in length after encode/decode
        # — align it back to the input length
        target_len = waveform.shape[-1]
        if decoded.shape[-1] > target_len:
            decoded = decoded[..., :target_len]
        elif decoded.shape[-1] < target_len:
            pad = target_len - decoded.shape[-1]
            decoded = torch.nn.functional.pad(decoded, (0, pad))

        # Resample if the decoded SR differs (shouldn't happen, but defensive)
        if decoded_sr != sr:
            decoded = torchaudio.functional.resample(decoded, decoded_sr, sr)

        return decoded


# ── Composition ────────────────────────────────────────────────────────────────


class Compose:
    """
    Sequentially apply a list of augmentation transforms.

    Each transform is called with ``(waveform, sr)`` and the output is passed
    as input to the next transform.  Individual transforms control their own
    application probability via their ``p`` parameter.

    Parameters
    ----------
    transforms : list
        Ordered list of callables with signature ``(waveform, sr) -> waveform``.

    Example
    -------
        aug = Compose([
            AddGaussianNoise(min_snr_db=15, max_snr_db=40, p=0.4),
            VolumeJitter(min_gain_db=-6, max_gain_db=6,   p=0.5),
            MP3Compression(min_bitrate=32, max_bitrate=128, p=0.3),
        ])
        augmented = aug(waveform, sr=16000)
    """

    def __init__(self, transforms: list) -> None:
        self.transforms = transforms

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        for t in self.transforms:
            waveform = t(waveform, sr)
        return waveform

    def __repr__(self) -> str:
        lines = ["Compose(["]
        for t in self.transforms:
            lines.append(f"    {t!r},")
        lines.append("])")
        return "\n".join(lines)


class RandomApply:
    """
    Apply a single transform with probability ``p``, regardless of the
    transform's own ``p`` attribute.

    Useful for wrapping third-party transforms or ``Compose`` pipelines
    that should be applied as a group.

    Parameters
    ----------
    transform : callable
        A callable ``(waveform, sr) -> waveform``.
    p : float
        Overall application probability.  Default: 0.5.
    """

    def __init__(self, transform: object, p: float = 0.5) -> None:
        self.transform = transform
        self.p = p

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            return self.transform(waveform, sr)
        return waveform

    def __repr__(self) -> str:
        return f"RandomApply(p={self.p}, transform={self.transform!r})"
