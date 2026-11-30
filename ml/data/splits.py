"""
ml/data/splits.py
=================
Build speaker-disjoint train / val / test splits from a manifest CSV.

Speaker-disjoint means: no speaker ID appears in more than one split.
This prevents the model from exploiting voice-identity cues instead of
learning genuine anti-spoofing features, which would inflate test metrics.

Expected CSV columns
--------------------
    path        str   Absolute or relative path to the audio file
    label       str   'real' / 'spoof'  (or 0 / 1 — any value accepted by AudioDataset)
    speaker_id  str   Unique speaker identifier

Algorithm
---------
    1.  Compute the spoof-fraction for each speaker.
    2.  Sort speakers by spoof-fraction so the pool is ordered from most-genuine
        to most-spoofed.
    3.  Shuffle the sorted order with a fixed random seed for reproducibility.
    4.  Assign the first ``n_val`` speakers to val, the next ``n_test`` to test,
        and the rest to train.  This distributes speakers with varied spoof
        ratios across all three splits.
    5.  Verify zero overlap before writing output.

Usage — as a library
--------------------
    from ml.data.splits import make_speaker_disjoint_splits
    import pandas as pd

    df = pd.read_csv("manifest.csv")
    train, val, test = make_speaker_disjoint_splits(df, val_ratio=0.1, test_ratio=0.1)

Usage — as a script
-------------------
    python -m ml.data.splits \\
        --manifest  /path/to/manifest.csv \\
        --out-dir   /path/to/splits/ \\
        --val-ratio  0.1 \\
        --test-ratio 0.1 \\
        --seed       42

    # Writes:  splits/train.csv  splits/val.csv  splits/test.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Column name defaults (can be overridden in make_speaker_disjoint_splits) ──
_COL_PATH    = "path"
_COL_LABEL   = "label"
_COL_SPEAKER = "speaker_id"


# ── Public API ────────────────────────────────────────────────────────────────

def make_speaker_disjoint_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    col_label: str = _COL_LABEL,
    col_speaker: str = _COL_SPEAKER,
    min_speakers_per_split: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Partition a manifest DataFrame into speaker-disjoint train / val / test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Full manifest.  Must contain ``col_label`` and ``col_speaker`` columns.
    val_ratio : float
        Fraction of **speakers** (not utterances) assigned to validation.
    test_ratio : float
        Fraction of **speakers** assigned to test.
    seed : int
        Random seed for speaker shuffling.  Use the same seed across runs to
        get identical splits.
    col_label : str
        Name of the label column.
    col_speaker : str
        Name of the speaker ID column.
    min_speakers_per_split : int
        Raise an error if any split would receive fewer than this many speakers.

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
        Three non-overlapping DataFrames.  Index is reset in each.

    Raises
    ------
    ValueError
        If the input DataFrame is empty, required columns are missing,
        or the ratios leave any split with too few speakers.
    """
    # ── Validation ────────────────────────────────────────────────────────────
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    for col in (col_label, col_speaker):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found. Available: {list(df.columns)}"
            )

    if not (0 < val_ratio < 1) or not (0 < test_ratio < 1):
        raise ValueError("val_ratio and test_ratio must be strictly between 0 and 1.")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError(
            f"val_ratio ({val_ratio}) + test_ratio ({test_ratio}) must be < 1.0"
        )

    # ── Build speaker pool ────────────────────────────────────────────────────
    # Normalise label to 0/1 for spoof-fraction calculation
    label_numeric = _label_to_numeric(df[col_label])

    speaker_stats = (
        df.assign(_label_num=label_numeric)
        .groupby(col_speaker)
        .agg(
            n_utterances=(_COL_PATH if _COL_PATH in df.columns else col_speaker, "count"),
            spoof_frac=("_label_num", "mean"),
        )
        .reset_index()
    )

    # Sort by spoof fraction so the shuffled pool spans the whole distribution
    speaker_stats = speaker_stats.sort_values("spoof_frac").reset_index(drop=True)

    all_speakers = speaker_stats[col_speaker].tolist()
    n_speakers   = len(all_speakers)

    n_val   = max(min_speakers_per_split, round(n_speakers * val_ratio))
    n_test  = max(min_speakers_per_split, round(n_speakers * test_ratio))
    n_train = n_speakers - n_val - n_test

    if n_train < min_speakers_per_split:
        raise ValueError(
            f"Only {n_speakers} unique speakers found. With val_ratio={val_ratio} and "
            f"test_ratio={test_ratio}, train would have {n_train} speaker(s) — "
            f"below the minimum of {min_speakers_per_split}. "
            "Use a dataset with more unique speakers or reduce the split ratios."
        )

    # ── Shuffle with fixed seed ───────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(all_speakers).tolist()

    val_speakers   = set(shuffled[:n_val])
    test_speakers  = set(shuffled[n_val : n_val + n_test])
    train_speakers = set(shuffled[n_val + n_test :])

    # ── Verify disjointness ───────────────────────────────────────────────────
    _assert_disjoint(train_speakers, val_speakers, test_speakers)

    # ── Slice the manifest ────────────────────────────────────────────────────
    train_df = df[df[col_speaker].isin(train_speakers)].reset_index(drop=True)
    val_df   = df[df[col_speaker].isin(val_speakers)  ].reset_index(drop=True)
    test_df  = df[df[col_speaker].isin(test_speakers) ].reset_index(drop=True)

    _log_split_stats(train_df, val_df, test_df, col_label, col_speaker)
    return train_df, val_df, test_df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _label_to_numeric(series: pd.Series) -> pd.Series:
    """Map label strings/ints to 0 (real) / 1 (spoof), best-effort."""
    _MAP = {
        "real": 0, "genuine": 0, "bonafide": 0,
        "fake": 1, "spoof": 1,   "spoofed": 1,
    }
    def _convert(v):
        if isinstance(v, (int, float, np.integer, np.floating)):
            return int(v)
        return _MAP.get(str(v).strip().lower(), 0)  # default 0 on unknown

    return series.apply(_convert)


def _assert_disjoint(
    train: set, val: set, test: set
) -> None:
    """Raise AssertionError if any speaker appears in more than one split."""
    tv = train & val
    tt = train & test
    vt = val   & test
    bad = tv | tt | vt
    if bad:
        raise AssertionError(
            f"Speaker-disjoint invariant violated! "
            f"The following speakers appear in multiple splits: {bad}"
        )


def _log_split_stats(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    col_label: str,
    col_speaker: str,
) -> None:
    """Print a formatted summary table to the logger."""
    def _stats(df: pd.DataFrame, name: str) -> str:
        label_num = _label_to_numeric(df[col_label])
        n_real  = (label_num == 0).sum()
        n_spoof = (label_num == 1).sum()
        n_spk   = df[col_speaker].nunique()
        pct_spoof = 100.0 * n_spoof / max(len(df), 1)
        return (
            f"  {name:<6}  utterances={len(df):>6}  "
            f"real={n_real:>5}  spoof={n_spoof:>5} ({pct_spoof:4.1f}%)  "
            f"speakers={n_spk:>4}"
        )

    lines = ["\nSplit statistics (speaker-disjoint):"]
    lines.append("  split   utterances    real  spoof  (%)   speakers")
    lines.append("  " + "-" * 62)
    for df, name in [(train, "train"), (val, "val"), (test, "test")]:
        lines.append(_stats(df, name))
    logger.info("\n".join(lines))

    # Also print to stdout so it's visible when run as a script
    print("\n".join(lines))


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ml.data.splits",
        description=(
            "Build speaker-disjoint train/val/test splits from a manifest CSV. "
            "Writes train.csv, val.csv, test.csv to --out-dir."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--manifest", required=True, metavar="PATH",
        help="Input CSV with columns: path, label, speaker_id",
    )
    p.add_argument(
        "--out-dir", default="splits", metavar="DIR",
        help="Directory where train.csv / val.csv / test.csv will be written",
    )
    p.add_argument("--val-ratio",  type=float, default=0.1,  help="Fraction of speakers for validation")
    p.add_argument("--test-ratio", type=float, default=0.1,  help="Fraction of speakers for test")
    p.add_argument("--seed",       type=int,   default=42,   help="Random seed for speaker shuffling")
    p.add_argument(
        "--label-col",   default=_COL_LABEL,   metavar="COL",
        help="CSV column name for labels",
    )
    p.add_argument(
        "--speaker-col", default=_COL_SPEAKER, metavar="COL",
        help="CSV column name for speaker IDs",
    )
    p.add_argument(
        "--verify", action="store_true",
        help="After writing, reload and verify speaker-disjointness (slow on large datasets)",
    )
    return p


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _build_parser().parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"ERROR: manifest file not found: {manifest_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading manifest: {manifest_path}")
    df = pd.read_csv(manifest_path, dtype={args.speaker_col: str})
    print(f"  {len(df):,} utterances  |  {df[args.speaker_col].nunique():,} unique speakers")

    train_df, val_df, test_df = make_speaker_disjoint_splits(
        df,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        col_label=args.label_col,
        col_speaker=args.speaker_col,
    )

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, split_df in splits.items():
        out_path = out_dir / f"{name}.csv"
        split_df.to_csv(out_path, index=False)
        print(f"  Written: {out_path}  ({len(split_df):,} rows)")

    if args.verify:
        print("\nVerifying speaker disjointness on disk...")
        loaded = {name: pd.read_csv(out_dir / f"{name}.csv") for name in splits}
        for a_name, b_name in [("train", "val"), ("train", "test"), ("val", "test")]:
            a_spk = set(loaded[a_name][args.speaker_col].unique())
            b_spk = set(loaded[b_name][args.speaker_col].unique())
            overlap = a_spk & b_spk
            if overlap:
                print(f"  FAIL: {a_name} ∩ {b_name} = {overlap}", file=sys.stderr)
                return 2
            print(f"  OK: {a_name} ∩ {b_name} = ∅")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
