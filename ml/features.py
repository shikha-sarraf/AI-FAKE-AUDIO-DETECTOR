"""Switchable front-end: log-mel or LFCC, per-utterance normalised."""
import os

import torch
import torch.nn as nn
import torchaudio


class FeatureExtractor(nn.Module):
    def __init__(self, kind="logmel", sr=16000, n_fft=512, win=400, hop=160,
                 n_mels=80, n_lfcc=60, norm=None):
        super().__init__()
        self.kind = kind
        # norm: "cmvn" (subtract mean, divide by std), "mean" (subtract mean only), "none"
        # TEMPORARY for experiments: can be set with the ML_NORM environment variable.
        self.norm = norm or "cmvn"
        if self.norm not in ("cmvn", "mean", "none"):
            raise ValueError(f"unknown norm: {self.norm}")
        if kind == "logmel":
            self.tf = torchaudio.transforms.MelSpectrogram(
                sample_rate=sr, n_fft=n_fft, win_length=win,
                hop_length=hop, n_mels=n_mels)
            self.n_feat = n_mels
        elif kind == "lfcc":
            self.tf = torchaudio.transforms.LFCC(
                sample_rate=sr, n_lfcc=n_lfcc,
                speckwargs={"n_fft": n_fft, "win_length": win, "hop_length": hop})
            self.n_feat = n_lfcc
        else:
            raise ValueError(f"unknown feature kind: {kind}")

    def forward(self, wav):            # wav: (B, 1, T)
        x = self.tf(wav.squeeze(1))    # (B, F, frames)
        if self.kind == "logmel":
            x = torch.log(x + 1e-6)
        if self.norm == "cmvn":
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
        elif self.norm == "mean":
            x = x - x.mean(-1, keepdim=True)
        return x.unsqueeze(1)          # (B, 1, F, frames)