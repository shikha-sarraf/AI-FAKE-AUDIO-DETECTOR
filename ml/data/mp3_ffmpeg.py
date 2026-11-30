"""MP3 compression augmentation using the ffmpeg command line.

Fails loudly if ffmpeg is missing or errors, instead of silently
returning the original audio.
"""
import os
import random
import subprocess
import tempfile

import soundfile as sf
import torch


class MP3FFmpeg:
    def __init__(self, bitrates=(32, 48, 64, 96, 128), p=1.0):
        self.bitrates = bitrates
        self.p = p

    def __call__(self, waveform, sr):
        if random.random() > self.p:
            return waveform
        n = waveform.shape[-1]
        br = random.choice(self.bitrates)
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.wav")
            mp3 = os.path.join(d, "x.mp3")
            dst = os.path.join(d, "out.wav")
            sf.write(src, waveform.detach().cpu().squeeze(0).numpy(), sr)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                 "-codec:a", "libmp3lame", "-b:a", f"{br}k", mp3],
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3,
                 "-ar", str(sr), "-ac", "1", dst],
                check=True,
            )
            y, _ = sf.read(dst, dtype="float32")
        y = torch.from_numpy(y).unsqueeze(0)
        if y.shape[-1] < n:
            y = torch.nn.functional.pad(y, (0, n - y.shape[-1]))
        return y[..., :n]
