# Housing Price Category Classification with ID3 (Entropy-Based Decision Tree)

Predicting the price segment (**Low / Medium / High**) of residential
real-estate listings using an ID3-style decision tree classifier — my
individual contribution to a university Data Mining team project.

![Confusion Matrix](reports/figures/confusion_matrix_test.png)

## Overview

The broader team project explored a Turkish real-estate dataset via both
regression (exact price: K-NN, CART, CatBoost) and classification (price
*category*: ID3, Logistic Regression, Naive Bayes). **This repo isolates my
part: the ID3 classification track**, implemented with `scikit-learn`'s
`DecisionTreeClassifier(criterion="entropy")`.

📄 Full theory, preprocessing details, and complete results tables:
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)

## Dataset

1,161 residential listings (mostly Sakarya, Turkey), 15 raw features:
location tiers, room counts, floor type, area (net/gross sqm), heating,
usage status, and legal registration state. `Price` is binned into 3
quantile-based classes (`Low`/`Medium`/`High`) as the classification target.

## Results

Final model (feature engineering + `RandomizedSearchCV`,
`max_depth=4, min_samples_leaf=3, min_samples_split=2`):

| Metric | Score |
|---|---|
| Test Accuracy | **0.66** |
| Test Macro F1 | **0.67** |

`NetSqm` and `NetToGrossRatio` are by far the strongest predictors — see
[`reports/figures/feature_importance.png`](reports/figures/feature_importance.png)
and [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the full breakdown
across all 4 tuning stages and how ID3 compares to the team's other
classification models.

## Installation

```bash
git clone https://github.com/khaled-t7s/housing-price-classification-id3.git
cd housing-price-classification-id3
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Full training + tuning + evaluation + figures
python src/train_id3.py --data data/Final-Dataset1.csv

# Predict a single property's price category
python src/predict.py

# Explore interactively
jupyter notebook notebooks/ID3_Decision_Tree_Classification.ipynb
```

## Technologies

Python · pandas · scikit-learn · scipy · matplotlib · seaborn · Jupyter

## Future Improvements

- From-scratch ID3 (true multi-way splits) vs. scikit-learn's binary-split version
- Ordinal classification to reduce Low/Medium/High boundary confusion
- Target/frequency encoding instead of one-hot for high-cardinality columns
- Ensemble comparison (Random Forest, Gradient Boosting)

## References

Quinlan, J. R. (1986). *Induction of Decision Trees*. Machine Learning, 1(1), 81–106. · [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

## Author

**Khaled Mahyoub** — [github.com/khaled-t7s](https://github.com/khaled-t7s)

---

## Team Project

This project was developed by a team of 10 students as part of a university
Data Mining course.

### My Contribution
- Implemented the ID3 Decision Tree algorithm.
- Performed data preprocessing and feature preparation.
- Evaluated classification performance.
- Participated in documentation and presentation.

Other algorithms shown for comparison in `docs/METHODOLOGY.md` (K-NN, CART,
CatBoost, Logistic Regression, Naive Bayes) were built by other team members
and are referenced only for context.
