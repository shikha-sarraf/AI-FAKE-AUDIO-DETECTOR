"""Evaluate a saved model on a test CSV."""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from ml.data.dataset import AudioDataset
from ml.features import FeatureExtractor
from ml.metrics import report
from ml.train import build_model, predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threshold", type=float, default=None,
                   help="default: the threshold chosen on validation during training")
    p.add_argument("--fnr", type=float, default=0.05)
    p.add_argument("--out", default=None, help="optional JSON output path")
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    fe = FeatureExtractor(ck["feature"], norm=ck.get("norm", "cmvn")).to(dev)
    model = build_model(ck["model_name"], ck["n_feat"]).to(dev)
    model.load_state_dict(ck["model"])

    ds = AudioDataset.from_csv(a.test_csv, training=False)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False)
    labels, scores = predict(model, fe, dl, dev)

    thr = ck["threshold"] if a.threshold is None else a.threshold
    r = report(labels, scores, thr=thr, target_fnr=a.fnr)
    r["model"] = ck["model_name"]; r["feature"] = ck["feature"]
    r["best_epoch"] = ck["epoch"]; r["val_eer"] = ck["val_eer"]

    print(f"\nModel {r['model']} / {r['feature']}  (best epoch {r['best_epoch']}, val EER {r['val_eer']:.4f})")
    print(f"Test set: {r['n_real']} real, {r['n_spoof']} spoof")
    print(f"EER {r['eer']:.4f}   AUC {r['auc']:.4f}   FPR@FNR={a.fnr:.2f}: {r[f'fpr_at_fnr_{a.fnr:.2f}']:.4f}")
    print(f"At threshold {r['threshold_used']:.3f}: precision {r['precision']:.3f}  "
          f"recall {r['recall']:.3f}  F1 {r['f1']:.3f}  accuracy {r['accuracy']:.3f}")
    print("Confusion matrix (rows = true, cols = predicted):")
    print("             pred real  pred spoof")
    print(f"  true real  {r['tn']:9d}  {r['fp']:10d}")
    print(f"  true spoof {r['fn']:9d}  {r['tp']:10d}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()