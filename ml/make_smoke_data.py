"""Tiny synthetic dataset: real = stationary noise, spoof = amplitude-modulated noise."""
import os
import numpy as np
import pandas as pd
import soundfile as sf

OUT = "/tmp/ml_smoke3"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
rows = []
for s in range(30):
    for k in range(4):
        dur = 3 if k % 2 == 0 else 5
        n = 16000 * dur
        x = rng.standard_normal(n)
        if k >= 2:  # spoof: 4 Hz amplitude modulation, random phase
            t = np.arange(n) / 16000
            x = x * (1 + 0.8 * np.sin(2 * np.pi * 4 * t + rng.uniform(0, 6.28)))
        x = (x / x.std() * 0.1).astype("float32")
        path = f"{OUT}/s{s}_{k}.wav"
        sf.write(path, x, 16000)
        rows.append((path, "real" if k < 2 else "spoof", f"spk{s}"))
pd.DataFrame(rows, columns=["path", "label", "speaker_id"]).to_csv(f"{OUT}/manifest.csv", index=False)
print("wrote", len(rows), "files to", OUT)
