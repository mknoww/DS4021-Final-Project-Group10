# **DS 4021: Pokémon Battle Outcome Prediction (Group 10)**

## Research question

How accurately can machine learning models predict simulated Pokémon battle outcomes using base stats and type matchups, and which characteristics contribute most to prediction accuracy?

## Contents of this repository

This repository holds everything for our final project: the data, the descriptive analysis, each member's modeling notebook, the final reporting-set evaluation, saved figures and tables, and the final report (`final_report.pdf`).

### Section 1: Software and platform

- **Python:** 3.13
- **Notebooks:** Jupyter notebooks (`.ipynb`), run on Google Colab
- **Packages:** pandas, numpy, scikit-learn, matplotlib, seaborn (Student 1 notebook), PyTorch (Student 3 notebook). The exact versions used are printed at the top of each notebook.
- **Operating system:** Google Colab (Ubuntu Linux). The notebooks don't depend on the operating system and also run locally on Windows or macOS with the packages above installed.
- **How to run:** open a notebook from the `NOTEBOOKS/` folder and run all cells. Each notebook reads the data from `Data/` and, if it can't find it locally, downloads it from this repository on GitHub.

### Section 2: Map of the documentation

```
.
├── README.md
├── final_report.pdf                               final 1–2 page report
├── Data/
│   ├── pokemon.csv                                attributes of the 800 Pokémon
│   ├── training_set.csv                           40,000 battles for training, CV and model selection
│   ├── reporting_set.csv                          10,000 held-out battles (used only in the final evaluation)
│   ├── make_training_set.py                       rebuilds training_set.csv from the original combats.csv
│   └── verify_no_overlap.py                       checks that the training and reporting sets don't overlap
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb                 exploratory plots and summary statistics (training set)
│   ├── student1_penalized_logreg_svm_pokemon.ipynb       Student 1 models
│   ├── student2_ensemble_rf_gb_pokemon_nganhuynh.ipynb   Student 2 models
│   ├── student3_neural_network_pokemon_michaelknow.ipynb Student 3 model
│   └── final_reporting_set_evaluation.ipynb       model comparison, selection and reporting-set evaluation
└── OUTPUT/
    ├── descriptive/                               figures (.png) and tables (.csv) from the descriptive analysis
    │   ├── 01_class_balance.png
    │   ├── 02_stat_distributions.png
    │   ├── 03_stat_correlation.png
    │   ├── 04_types_generations_legendary.png
    │   ├── 05_pokemon_win_rates.png
    │   ├── 06_stat_difference_correlations.png
    │   ├── 07_win_rate_vs_differences.png
    │   ├── 08_type_matchup_by_speed.png
    │   ├── pokemon_stat_summary.csv
    │   ├── stat_difference_by_outcome.csv
    │   ├── win_rate_by_speed_relation.csv
    │   └── win_rate_by_type_matchup_and_speed.csv
    └── final_evaluation/                          figures and tables from the final evaluation
        ├── 01_cv_accuracy_comparison.png
        ├── 02_reporting_set_confusion_roc.png
        ├── cv_comparison_all_models.csv
        ├── reporting_set_accuracy_by_speed.csv
        └── reporting_set_metrics.csv
```

### Section 3: Group member responsibilities

Group of three. Each member completed a different modeling assignment, following the Individual Component rubric for groups of three.

| Student | Name | Assigned modeling task | Notebook |
|---|---|---|---|
| Student 1 | Rudra Dave | Penalized logistic regression (Ridge, Lasso and ElasticNet compared; Lasso selected) and a Support Vector Machine | `NOTEBOOKS/student1_penalized_logreg_svm_pokemon.ipynb` |
| Student 2 | Ngan Huynh | Two ensemble methods: a bagging model (Random Forest) and a boosting model (Gradient Boosting) | `NOTEBOOKS/student2_ensemble_rf_gb_pokemon_nganhuynh.ipynb` |
| Student 3 | Michael Know | One neural network implemented and trained in PyTorch | `NOTEBOOKS/student3_neural_network_pokemon_michaelknow.ipynb` |

## Data

- **Source:** Pokémon Combat Dataset (Kaggle). The `pokemon.csv` and `combats.csv` copies used here are hosted at `dannypadilla/pokemon-battle-predictor`.
- **Features and target:** each battle lists `First_pokemon`, `Second_pokemon` and `Winner`. Both ID columns are joined to the `#` column of `pokemon.csv` to get each Pokémon's stats and types. The target is `pokemon_1_wins = 1` if `Winner == First_pokemon`, otherwise 0. `Winner` is never used as an input, and the ID columns are only join keys.
- **Holdout split:** the 10,000 reporting battles were chosen from the original 50,000 with a deterministic Fisher-Yates shuffle (32-bit linear congruential generator, a = 1664525, c = 1013904223, seed 4021). They were committed before any modeling. The other 40,000 battles form `training_set.csv`. `source_row` is each battle's original row index, and `verify_no_overlap.py` confirms the two sets share no battles.

## Evaluation

All models were tuned with stratified 5-fold cross-validation (seed 4021) on the training set only. The main metric is accuracy (the classes are close to balanced, about 47% / 53%), supported by F1, ROC AUC and the confusion matrix. The model with the best CV accuracy (Gradient Boosting) was refit on the full training set and scored once on the reporting set in `final_reporting_set_evaluation.ipynb`.

## Limitation

The battles are simulated, not observed competitive matches. Findings describe patterns in this simulated dataset and may not generalize to full game mechanics or player-driven battles.
