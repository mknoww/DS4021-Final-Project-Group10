# **DS 4021: Pokémon Battle Outcome Prediction (Group 10)**

## Contents of this repository

This repository contains our final project for DS 4021. We asked how accurately machine learning models can predict simulated Pokémon battle outcomes from base stats and type matchups, and which characteristics matter most. It holds the data, a descriptive analysis notebook, one modeling notebook per group member, a final reporting-set evaluation notebook, saved figures and tables, and a 1 to 2 page report (`final_report.pdf`).

**Main result:** Gradient Boosting had the highest cross-validated accuracy (96.80%) and was selected as the final model. After retraining on all 40,000 training battles, it reached 97.06% accuracy on the 10,000-battle reporting set, compared with 94.25% for a "faster Pokémon wins" baseline. Speed was the most important feature in every model.

## 1. Software and platform

- **Platform:** Google Colab (Linux, Ubuntu-based virtual machine)
- **Environment:** Jupyter notebooks (`.ipynb`)
- **Python:** 3.13.18
- **Packages:** pandas, numpy, scikit-learn, matplotlib, seaborn, PyTorch (2.14.1, CPU build; neural network only)
- **Random seed:** 4021 in every notebook

## 2. Documentation map

```
.
├── README.md
├── final_report.pdf                          2-page summary of the project and results
├── Data/
│   ├── pokemon.csv                           800 Pokémon with types and base stats
│   ├── training_set.csv                      40,000 battles for training and cross-validation
│   ├── reporting_set.csv                     10,000 held-out battles, used once for final reporting
│   ├── make_training_set.py                  rebuilds training_set.csv from the original combats.csv
│   └── verify_no_overlap.py                  checks that the training and reporting sets share no battles
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb            exploratory plots and summary statistics
│   ├── student1_penalized_logreg_svm_pokemon.ipynb
│   ├── student2_ensemble_rf_gb_pokemon_nganhuynh.ipynb
│   ├── student3_neural_network_pokemon_michaelknow.ipynb
│   └── final_reporting_set_evaluation.ipynb  final model evaluated on the reporting set
└── OUTPUT/
    ├── descriptive/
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
    └── final_evaluation/
        ├── 01_cv_accuracy_comparison.png
        ├── 02_reporting_set_confusion_roc.png
        ├── cv_comparison_all_models.csv
        ├── reporting_set_accuracy_by_speed.csv
        └── reporting_set_metrics.csv
```

## 3. Group member responsibilities

| Student | Name | Modeling task (individual notebook) | Group component |
|---|---|---|---|
| Student 1 | Rudra Dave | Penalized logistic regression (Ridge, Lasso and ElasticNet compared; Lasso selected) and a Support Vector Machine: `student1_penalized_logreg_svm_pokemon.ipynb` | Report introduction and discussion, README |
| Student 2 | Ngan Huynh | Random Forest (bagging) and Gradient Boosting (boosting): `student2_ensemble_rf_gb_pokemon_nganhuynh.ipynb` | Final reporting-set evaluation notebook, report results |
| Student 3 | Michael Know | One neural network in PyTorch: `student3_neural_network_pokemon_michaelknow.ipynb` | Descriptive analysis notebook, report methods, repository setup |

## Data and evaluation notes

The 10,000-battle reporting set (20% of the original 50,000 battles) was set aside before modeling with a deterministic shuffle (seed 4021). Models were tuned with stratified 5-fold cross-validation on the training set only, and only the final selected model was scored on the reporting set, once. The battles are simulated, so findings may not generalize to the full game or to player-driven battles.
