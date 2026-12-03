"""Loads the trained SpoofNet checkpoint and scores raw 16 kHz mono audio."""
import sys
from pathlib import Path

import numpy as np
import torch

# make the project-root `ml` package importable from ai-engine/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.features import FeatureExtractor  # noqa: E402
from ml.train import build_model  # noqa: E402

SR = 16000
SEG = 4 * SR          # model was trained on 4 s segments
MIN_TAIL = SR         # a leftover tail shorter than 1 s is ignored
MAX_SEGS = 15         # cap at 60 s of audio to bound CPU time


def make_segments(wav):
    n = len(wav)
    if n < SEG:  # short clip: repeat it to fill 4 s
        return [np.tile(wav, int(np.ceil(SEG / max(n, 1))))[:SEG]]
    segs = [wav[i:i + SEG] for i in range(0, n - SEG + 1, SEG)]
    if n - len(segs) * SEG >= MIN_TAIL:
        segs.append(wav[-SEG:])  # last 4 s, overlapping the previous segment
    return segs[:MAX_SEGS]


class SpoofDetector:
    def __init__(self, ckpt_path, device="cpu"):
        self.dev = torch.device(device)
        ck = torch.load(ckpt_path, map_location=self.dev, weights_only=False)
        norm = ck.get("norm", "cmvn")
        self.fe = FeatureExtractor(ck["feature"], norm=norm).to(self.dev).eval()
        self.model = build_model(ck["model_name"], ck["n_feat"]).to(self.dev)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.name = f'{ck["model_name"]}/{ck["feature"]}/{norm}'
        self.train_threshold = float(ck["threshold"])

    @torch.no_grad()
    def score(self, wav):
        """wav: 1-D float array at 16 kHz. Returns (mean score, n_segments).
        Higher score = more likely spoof."""
        segs = np.stack(make_segments(wav.astype(np.float32)))
        x = torch.from_numpy(segs).unsqueeze(1).to(self.dev)   # (S, 1, 64000)
        logits = self.model(self.fe(x))
        s = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        return float(s.mean()), len(s)