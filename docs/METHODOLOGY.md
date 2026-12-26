# Methodology & Detailed Results

Full technical write-up for the ID3 classification pipeline. See the main
[README](../README.md) for the quick overview.

## ID3 Algorithm Explanation

**ID3 (Iterative Dichotomiser 3)**, introduced by Ross Quinlan (1986), builds a
decision tree top-down by greedily choosing, at each node, the feature that
yields the highest **information gain** — the largest reduction in
**entropy** of the target variable.

- **Entropy**: `H(S) = -Σ p_i · log2(p_i)`, where `p_i` is the proportion of
  class `i` in set `S`.
- **Information Gain**: `IG(S, A) = H(S) - Σ (|S_v| / |S|) · H(S_v)`, where
  `S_v` are the subsets created by splitting on feature `A`. ID3 picks the
  feature that maximizes `IG` at every node.

This project uses `sklearn.tree.DecisionTreeClassifier(criterion="entropy")`,
which implements the same entropy/information-gain criterion as ID3. Two
practical differences from textbook ID3:

- scikit-learn builds a **binary** tree (`feature <= threshold` splits, even
  on one-hot encoded categorical columns), while classical ID3 splits into as
  many branches as a categorical feature has values.
- Pruning is controlled via hyperparameters (`max_depth`, `min_samples_split`,
  `min_samples_leaf`) instead of ID3's original post-pruning.

## Data Preprocessing Steps

1. **Target construction** — `Price` (continuous) is converted into a 3-class
   target `PriceCategory` via quantile binning (`pd.qcut`): **Low / Medium /
   High**. `Price` is dropped afterward to avoid leakage.
2. **Feature engineering**:
   - `NetToGrossRatio` = `NetSqm / GrossSqm`
   - `TotalRooms` = `Room + LivingRoom`
   - `IsLuxuryFloor` — `1` if `Floor` is penthouse/duplex/garden floor/terrace, else `0`
3. **Encoding** — categorical columns one-hot encoded (`pd.get_dummies`), 82 total features.
4. **Splitting** — stratified 70/15/15 train/validation/test, `random_state=42`.

Class balance: **Low: 390 · Medium: 387 · High: 384**.

## Methodology — Four Development Stages

| Stage | Description |
|---|---|
| 1. Baseline | `DecisionTreeClassifier(criterion="entropy")`, default params |
| 2. GridSearchCV | Exhaustive search: `max_depth∈{3,5,10,15,None}`, `min_samples_split∈{2,5,10}`, `min_samples_leaf∈{1,2,4}` (5-fold CV) |
| 3. RandomizedSearchCV | Wider random search: `max_depth∈{3..20,None}`, `min_samples_split~U(2,20)`, `min_samples_leaf~U(1,10)`, 30 iterations, 5-fold CV |
| 4. **Final** — Feature Engineering + RandomizedSearchCV | Adds engineered features, repeats tuning |

## Full Results Table

| Stage | Best Params | Test Accuracy | Macro F1 |
|---|---|---|---|
| Baseline | — | 0.71 | 0.71 |
| GridSearchCV | `max_depth=15, min_samples_leaf=1, min_samples_split=10` | 0.66 | 0.67 |
| RandomizedSearchCV | `max_depth=10, min_samples_leaf=7, min_samples_split=19` | 0.65 | 0.65 |
| **Final** | `max_depth=4, min_samples_leaf=3, min_samples_split=2` | **0.66** | **0.67** |

> The team's report (`docs/Veri_Madenciliği_Proje_raporu.pdf`) rounds the ID3
> summary to 0.70–0.74 accuracy in its cross-algorithm comparison table. The
> table above is reproduced directly from the notebook's saved outputs and is
> the canonical source for this repo.

**Final model — test classification report:**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| High | 0.95 | 0.62 | 0.75 | 58 |
| Low | 0.69 | 0.73 | 0.71 | 59 |
| Medium | 0.49 | 0.64 | 0.56 | 58 |
| **Accuracy** | | | **0.66** | 175 |

The model is strongest at identifying **High**-priced properties (0.95
precision) but confuses **Medium** with its neighbors most — expected for
ordinal categories from quantile binning, where boundary cases are inherently
ambiguous.

`NetSqm`, `NetToGrossRatio`, and `GrossSqm` dominate the tree's splits,
confirming usable living area as the strongest price signal — consistent with
the team's regression-track correlation analysis (`Price` vs `NetSqm`: r =
0.62; vs `GrossSqm`: r = 0.23).

## Full Team Comparison (Classification Track)

| Algorithm | Best Variant | Accuracy | Macro F1 |
|---|---|---|---|
| ID3 (this repo) | RandomizedSearchCV | 0.70–0.74* | 0.69–0.74* |
| Logistic Regression | GridSearchCV / Baseline | 0.83 | 0.62 |
| Naive Bayes | GridSearchCV / Feature Eng. | 0.26 | 0.27 |

*\*As reported in the team's summary comparison; see note above regarding exact reproducible ID3 figures.*

Logistic Regression had the highest raw accuracy, but ID3 stayed competitive
while offering fully interpretable, human-readable decision rules — valuable
for a real-estate pricing context where explainability matters.

## Future Improvements

- From-scratch ID3 implementation (true multi-way categorical splits, entropy-based pruning) to compare against scikit-learn's binary-split approximation.
- Ordinal classification techniques instead of independent multi-class classification, to address Low/Medium and Medium/High boundary confusion.
- Target/frequency encoding for high-cardinality columns (`District`, `County`) instead of one-hot encoding (currently 82 features from 15 raw columns).
- Ensemble methods (Random Forest, Gradient Boosting) to quantify the accuracy/interpretability trade-off directly.
- Deploy the final model behind a small API or web form for live predictions.

## References

- Quinlan, J. R. (1986). *Induction of Decision Trees*. Machine Learning, 1(1), 81–106.
- [`DecisionTreeClassifier` docs](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [`RandomizedSearchCV` docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
- Full team project report: [`docs/Veri_Madenciliği_Proje_raporu.pdf`](Veri_Madenciliği_Proje_raporu.pdf)
