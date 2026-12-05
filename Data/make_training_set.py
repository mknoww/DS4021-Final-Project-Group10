"""Rebuild Data/training_set.csv: the 40,000 combat rows NOT in the reporting set.

Reproduces the holdout split documented in the group README:
Fisher-Yates shuffle of the 50,000 row indices driven by a 32-bit linear
congruential generator (Numerical Recipes constants a=1664525, c=1013904223)
seeded with 4021; the first 10,000 shuffled indices form the reporting set.
Everything else is the training set.

Usage:  python make_training_set.py path/to/combats.csv Data/training_set.csv
combats.csv source: https://github.com/dannypadilla/pokemon-battle-predictor
"""
import sys
import pandas as pd

SEED, A, C, N_REPORT = 4021, 1664525, 1013904223, 10_000


def reporting_indices(n):
    idx, state = list(range(n)), SEED
    for i in range(n - 1, 0, -1):
        state = (A * state + C) & 0xFFFFFFFF
        j = int(state / 2**32 * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    return set(idx[:N_REPORT])


if __name__ == "__main__":
    combats = pd.read_csv(sys.argv[1])
    held_out = reporting_indices(len(combats))
    keep = [i for i in range(len(combats)) if i not in held_out]
    train = combats.iloc[keep].copy()
    train.insert(0, "source_row", keep)  # original 0-based row index in combats.csv
    train.to_csv(sys.argv[2], index=False)
    print(f"Wrote {len(train)} training rows (held out {len(held_out)}).")
