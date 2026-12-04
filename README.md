# **DS 4021: Pokémon Battle Outcome Prediction (Group 10)**

## Research question

How accurately can machine learning models predict simulated Pokémon battle outcomes using base stats and type matchups, and which characteristics contribute most to prediction accuracy?

## Model assignments

Group of three. Each member completes a different modeling assignment, as required by the project rubric.

| Student | Name | Assigned models | Notebook |
|---|---|---|---|
| Student 1 | Rudra Dave | Penalized logistic regression (Ridge, Lasso and ElasticNet compared; Lasso selected) and a Support Vector Machine | `NOTEBOOKS/student1_penalized_logreg_svm_pokemon.ipynb` |
| Student 2 | Ngan Huynh | Bagging-type model (e.g., Random Forest) and boosting-type model (e.g., Gradient Boosting) | `NOTEBOOKS/student2_ensemble_rf_gb_pokemon_nganhuynh.ipynb` |
| Student 3 | Michael Know | One neural network implemented and trained in PyTorch | `NOTEBOOKS/student3_neural_network_pokemon_michaelknow.ipynb` |

## Data

- `Data/pokemon.csv`: 800 Pokémon entries with attributes (types, HP, Attack, Defense, Sp. Atk, Sp. Def, Speed, Generation, Legendary).
- `Data/training_set.csv`: the 40,000 battles used for training, cross-validation and model selection. `source_row` is each battle's original 0-based row index in `combats.csv`. All group members use this file for training.
- `Data/reporting_set.csv`: 10,000 held-out battles (20% of the 50,000-row original dataset). Do not use, modify, inspect for model development, or tune against this set until final reporting.
- `Data/make_training_set.py`: rebuilds `training_set.csv` from the original `combats.csv` by reproducing the holdout split below.
- `Data/verify_no_overlap.py`: a standalone check that the training and reporting sets share no battles. It is the only code that opens the reporting set before final reporting, and only to compare row indices.
- Original source: Pokémon Combat Dataset (Kaggle). The `pokemon.csv` and `combats.csv` copies used here are hosted at `dannypadilla/pokemon-battle-predictor`.

## How features and target are constructed

The battle records identify `First_pokemon`, `Second_pokemon` and `Winner`. Both Pokémon ID columns refer to the `#` column in `pokemon.csv` (dataset entry IDs, not necessarily National Pokédex numbers).

For each battle, join the attributes table twice:

- `First_pokemon` → `pokemon.csv` `#` for Pokémon 1's attributes.
- `Second_pokemon` → `pokemon.csv` `#` for Pokémon 2's attributes.

Input features include both Pokémon's base stats and type information, with optional engineered features such as stat differences and type matchups. The binary target is `pokemon_1_wins = 1` if `Winner == First_pokemon`, otherwise 0. Do not include `Winner` or any target-derived column as a model input. The Pokémon ID columns are join keys, not predictive features.

## Holdout methodology

The 10,000 reporting records were sampled from the original 50,000 battles using a deterministic Fisher-Yates shuffle with a 32-bit linear congruential generator (a = 1664525, c = 1013904223) initialized at seed 4021. The first 10,000 shuffled zero-based indices were selected, and their rows were saved in original source order. The holdout was committed before model development.

The remaining 40,000 rows are saved as `Data/training_set.csv`. `verify_no_overlap.py` confirms that re-running the shuffle reproduces `reporting_set.csv` exactly, that no training row is a reporting row, and that the two sets together cover all 50,000 battles exactly once.

## Evaluation

Models are tuned with cross-validation on the training set only. The main metric is accuracy (the classes are close to balanced, about 47% / 53%), supported by F1, ROC AUC and the confusion matrix. Each final model is scored once on the reporting set for the group report.

## Repository structure

- `Data/`: datasets and data-preparation scripts
- `NOTEBOOKS/`: one notebook per group member (same version as submitted to Canvas)
- `README.md`

## Limitation

The battles are simulated, not observed competitive matches. Findings describe patterns in this simulated dataset and may not generalize to full game mechanics or player-driven battles.
