"""EER, ROC-AUC, F1, FPR@FNR and confusion matrix. Positive class = spoof (1)."""
import numpy as np


def _roc(labels, scores):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    P = int(labels.sum())
    N = len(labels) - P
    if P == 0 or N == 0:
        raise ValueError("Need both real and spoof samples to compute EER/AUC "
                         f"(got {N} real, {P} spoof).")
    order = np.argsort(-scores, kind="mergesort")
    s, l = scores[order], labels[order]
    tp, fp = np.cumsum(l), np.cumsum(1 - l)
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]   # end of each tie group
    tpr = np.r_[0.0, tp[last] / P]
    fpr = np.r_[0.0, fp[last] / N]
    thr = np.r_[s[0] + 1.0, s[last]]                     # spoof if score >= thr
    return fpr, tpr, thr


def report(labels, scores, thr=None, target_fnr=0.05):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    fpr, tpr, thrs = _roc(labels, scores)
    fnr = 1.0 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    eer = float((fnr[i] + fpr[i]) / 2)
    eer_thr = float(thrs[i])
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
    fpr_at = float(fpr[fnr <= target_fnr].min())

    t = eer_thr if thr is None else float(thr)
    pred = scores >= t
    tp = int((pred & (labels == 1)).sum())
    fp_ = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    tn = int((~pred & (labels == 0)).sum())
    prec = tp / max(tp + fp_, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "eer": eer, "eer_threshold": eer_thr, "auc": auc,
        f"fpr_at_fnr_{target_fnr:.2f}": fpr_at,
        "threshold_used": t,
        "tp": tp, "fp": fp_, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "accuracy": (tp + tn) / len(labels),
        "n_real": int((labels == 0).sum()), "n_spoof": int((labels == 1).sum()),
    }