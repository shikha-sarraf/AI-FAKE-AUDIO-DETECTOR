"""Train SpoofNet or the baseline. Model is chosen by validation EER."""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.data.dataset import AudioDataset
from ml.data.augment import Compose, AddGaussianNoise, VolumeJitter
from ml.data.mp3_ffmpeg import MP3FFmpeg
from ml.features import FeatureExtractor
from ml.models import SpoofNet, BaselineCNN
from ml.metrics import report

MODELS = {"spoofnet": SpoofNet, "baseline": BaselineCNN}


def build_model(name, n_feat):
    return MODELS[name](n_feat)


def make_aug():
    return Compose([
        AddGaussianNoise(min_snr_db=15, max_snr_db=40, p=0.4),
        VolumeJitter(min_gain_db=-6, max_gain_db=6, p=0.5),
        MP3FFmpeg(bitrates=(32, 48, 64, 96, 128), p=0.3),
    ])


@torch.no_grad()
def predict(model, fe, loader, dev):
    model.eval()
    labels, scores = [], []
    for b in loader:
        logits = model(fe(b["waveform"].to(dev)))
        scores.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        labels.append(b["label"].numpy())
    return np.concatenate(labels), np.concatenate(scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--out-dir", default="runs/exp")
    p.add_argument("--feature", default="logmel", choices=["logmel", "lfcc"])
    p.add_argument("--norm", default="cmvn", choices=["cmvn", "mean", "none"])
    p.add_argument("--model", default="spoofnet", choices=list(MODELS))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    aug = None if a.no_aug else make_aug()
    tr = AudioDataset.from_csv(a.train_csv, training=True, augmentor=aug)
    va = AudioDataset.from_csv(a.val_csv, training=False)
    print(tr); print(va); print("device:", dev)

    y = np.array([tr._parse_label(v, "") for v in tr.manifest[tr._col_label]])
    counts = np.bincount(y, minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)),
                           dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=weights)

    bs = a.batch_size
    tl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=a.num_workers,
                    drop_last=len(tr) > bs)
    vl = DataLoader(va, batch_size=bs, shuffle=False, num_workers=a.num_workers)

    fe = FeatureExtractor(a.feature, norm=a.norm).to(dev)
    model = build_model(a.model, fe.n_feat).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    hist = out / "history.csv"
    with open(hist, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_eer", "val_auc", "seconds"])

    best, bad = 1.0, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for b in tl:
            x = fe(b["waveform"].to(dev))
            yb = b["label"].to(dev)
            loss = crit(model(x), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(yb); n += len(yb)
        sched.step()

        labels, scores = predict(model, fe, vl, dev)
        r = report(labels, scores)
        dt = time.time() - t0
        print(f"epoch {ep:3d}  loss {tot/n:.4f}  val EER {r['eer']:.4f}  "
              f"AUC {r['auc']:.4f}  ({dt:.0f}s)")
        with open(hist, "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{tot/n:.5f}", f"{r['eer']:.5f}",
                                    f"{r['auc']:.5f}", f"{dt:.1f}"])

        if r["eer"] < best:
            best, bad = r["eer"], 0
            torch.save({"model": model.state_dict(), "model_name": a.model,
                        "feature": a.feature, "norm": a.norm, "n_feat": fe.n_feat, "epoch": ep,
                        "val_eer": r["eer"], "threshold": r["eer_threshold"]},
                       out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break
    print(f"best val EER {best:.4f}  ->  {out/'best.pt'}")


if __name__ == "__main__":
    main()