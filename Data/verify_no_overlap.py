"""Check that the training set and the reporting set don't overlap.

This is separate from the modeling notebook on purpose. It is the only place the
reporting set is opened, and only to check row identities. Nothing here trains,
tunes, preprocesses or evaluates a model.

Usage (from the repo root):
    python Data/verify_no_overlap.py path/to/combats.csv

combats.csv is the original 50,000-battle Kaggle file
(https://github.com/dannypadilla/pokemon-battle-predictor/blob/master/combats.csv).
"""
import sys
import hashlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent
SEED, A, C, N_REPORT = 4021, 1664525, 1013904223, 10_000


def reporting_indices(n):
    """Re-run the shuffle documented in the group README (Fisher-Yates + 32-bit LCG, seed 4021)."""
    idx, state = list(range(n)), SEED
    for i in range(n - 1, 0, -1):
        state = (A * state + C) & 0xFFFFFFFF
        j = int(state / 2**32 * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    return sorted(idx[:N_REPORT])


def check(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return ok


combats = pd.read_csv(sys.argv[1])
train = pd.read_csv(DATA / "training_set.csv")
report = pd.read_csv(DATA / "reporting_set.csv")
cols = ["First_pokemon", "Second_pokemon", "Winner"]

rep_idx = reporting_indices(len(combats))
train_idx = train["source_row"].tolist()

results = [
    check("combats.csv has 50,000 rows", len(combats) == 50_000),
    check("training set has 40,000 rows, reporting set has 10,000",
          len(train) == 40_000 and len(report) == 10_000),
    check("re-running the documented shuffle reproduces reporting_set.csv exactly",
          (combats.iloc[rep_idx][cols].to_numpy() == report[cols].to_numpy()).all()),
    check("training source_row values are unique", train["source_row"].is_unique),
    check("ZERO overlap: no training source_row is a reporting-set row",
          len(set(train_idx) & set(rep_idx)) == 0),
    check("training + reporting rows cover all 50,000 battles exactly once",
          sorted(train_idx + rep_idx) == list(range(len(combats)))),
    check("every training row matches combats.csv at its source_row",
          (combats.iloc[train_idx][cols].to_numpy() == train[cols].to_numpy()).all()),
]

# Not leakage (these are different battles), but worth knowing: some battles in the two
# sets have identical contents because the same pair fought more than once.
same_content = train.merge(report.drop_duplicates(), on=cols).shape[0]
print(f"\nInfo: {same_content} training battles have the same (pokemon 1, pokemon 2, winner) "
      f"as some reporting-set battle. They are separate rows of combats.csv, not copies.")

sha = hashlib.sha256((DATA / "training_set.csv").read_bytes()).hexdigest()
print(f"Info: SHA-256 of training_set.csv = {sha}")
print("\nALL CHECKS PASSED" if all(results) else "\nSOME CHECKS FAILED")
sys.exit(0 if all(results) else 1)
