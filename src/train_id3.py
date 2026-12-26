"""
train_id3.py
------------
Trains and evaluates an ID3-style Decision Tree Classifier
(sklearn's DecisionTreeClassifier with criterion="entropy") to predict
a 3-class housing price category (Low / Medium / High) from
structural and locational real-estate features.

Pipeline:
    1. Load data and bin Price into PriceCategory (qcut, 3 classes)
    2. Feature engineering (NetToGrossRatio, TotalRooms, IsLuxuryFloor)
    3. One-hot encode categorical columns
    4. Stratified 70/15/15 train/validation/test split
    5. RandomizedSearchCV hyperparameter tuning (5-fold CV, 30 iterations)
    6. Fit final model with best parameters, evaluate on val + test
    7. Save evaluation figures to reports/figures/

Usage:
    python src/train_id3.py --data data/Final-Dataset1.csv
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import randint
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

from preprocessing import add_price_category, encode_features, engineer_features, load_raw_data

RANDOM_STATE = 42
CLASS_LABELS = ["Low", "Medium", "High"]


def split_data(X: pd.DataFrame, y: pd.Series):
    """Stratified 70/15/15 train/validation/test split."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def tune_hyperparameters(X_train, y_train):
    """RandomizedSearchCV over max_depth / min_samples_split / min_samples_leaf."""
    param_dist = {
        "max_depth": [None] + list(range(3, 21)),
        "min_samples_split": randint(2, 20),
        "min_samples_leaf": randint(1, 10),
    }
    clf = DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        clf,
        param_distributions=param_dist,
        n_iter=30,
        scoring="accuracy",
        cv=5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search.fit(X_train, y_train)
    return search


def save_figures(model, X_train, y_test, y_pred_test, df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Class distribution
    plt.figure(figsize=(6, 4))
    df["PriceCategory"].value_counts().reindex(CLASS_LABELS).plot(
        kind="bar", color=["#4C72B0", "#DD8452", "#55A868"]
    )
    plt.title("Price Category Distribution")
    plt.ylabel("Count")
    plt.xlabel("Price Category")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "price_category_distribution.png"), dpi=150)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_test, labels=CLASS_LABELS)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    plt.title("Confusion Matrix — ID3 (Entropy) Final Model, Test Set")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_test.png"), dpi=150)
    plt.close()

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    top_imp = importances.sort_values(ascending=False).head(15)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=top_imp.values, y=top_imp.index, hue=top_imp.index, palette="viridis", legend=False)
    plt.title("Top 15 Feature Importances — ID3 Decision Tree")
    plt.xlabel("Importance (Entropy-based)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=150)
    plt.close()

    # Decision tree (depth-limited for readability)
    plt.figure(figsize=(20, 10))
    plot_tree(
        model,
        max_depth=3,
        feature_names=X_train.columns,
        class_names=model.classes_,
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.title("ID3 (Entropy) Decision Tree — Top 3 Levels")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "decision_tree_visualization.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train the ID3 decision tree classifier.")
    parser.add_argument("--data", default="data/Final-Dataset1.csv", help="Path to the input CSV.")
    parser.add_argument("--figures-dir", default="reports/figures", help="Where to save output figures.")
    args = parser.parse_args()

    df_raw = load_raw_data(args.data)
    df = add_price_category(df_raw)
    df = engineer_features(df)
    X, y = encode_features(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Train/Val/Test sizes: {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}")

    search = tune_hyperparameters(X_train, y_train)
    print("Best CV accuracy:", search.best_score_)
    print("Best hyperparameters:", search.best_params_)

    final_model = DecisionTreeClassifier(
        criterion="entropy", random_state=RANDOM_STATE, **search.best_params_
    )
    final_model.fit(X_train, y_train)

    y_pred_val = final_model.predict(X_val)
    y_pred_test = final_model.predict(X_test)

    print("\n=== Validation Report ===")
    print(confusion_matrix(y_val, y_pred_val, labels=CLASS_LABELS))
    print(classification_report(y_val, y_pred_val))

    print("\n=== Test Report ===")
    print(confusion_matrix(y_test, y_pred_test, labels=CLASS_LABELS))
    print(classification_report(y_test, y_pred_test))

    save_figures(final_model, X_train, y_test, y_pred_test, df, args.figures_dir)
    print(f"\nFigures saved to: {args.figures_dir}")


if __name__ == "__main__":
    main()
