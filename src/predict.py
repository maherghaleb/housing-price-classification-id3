"""
predict.py
----------
Load a trained ID3 model (or retrain it) and predict a price category
for a single manually-specified property.

Usage example:
    python src/predict.py
"""

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import randint

from preprocessing import LUXURY_FLOORS, add_price_category, encode_features, engineer_features, load_raw_data
from train_id3 import RANDOM_STATE, split_data, tune_hyperparameters


def predict_price_category(model, X_reference: pd.DataFrame, **kwargs) -> str:
    """
    Predict the price category for a single property given as keyword
    arguments matching the raw dataset's columns, e.g.:

        predict_price_category(
            model=final_model,
            X_reference=X_train,
            District="Yeni", DistrictTier=2, County="Karasu", CountyTier=2,
            Room=2, LivingRoom=1, Bathroom=1, NetSqm=85, GrossSqm=95,
            Floor="2. Kat", SubCategory="Yazlık", Heating="Kombi",
            Usage="Boş", RegisterState="Kat Mülkiyeti",
        )
    """
    input_df = pd.DataFrame([kwargs])

    # Reproduce the same feature engineering used at training time
    input_df["NetToGrossRatio"] = input_df["NetSqm"] / input_df["GrossSqm"]
    input_df["TotalRooms"] = input_df["Room"] + input_df["LivingRoom"]
    input_df["IsLuxuryFloor"] = input_df["Floor"].apply(
        lambda x: 1 if str(x) in LUXURY_FLOORS else 0
    )

    input_encoded = pd.get_dummies(input_df)
    input_encoded = input_encoded.reindex(columns=X_reference.columns, fill_value=0)

    return model.predict(input_encoded)[0]


if __name__ == "__main__":
    df = load_raw_data("data/Final-Dataset1.csv")
    df = add_price_category(df)
    df = engineer_features(df)
    X, y = encode_features(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    search = tune_hyperparameters(X_train, y_train)
    final_model = DecisionTreeClassifier(
        criterion="entropy", random_state=RANDOM_STATE, **search.best_params_
    )
    final_model.fit(X_train, y_train)

    result = predict_price_category(
        model=final_model,
        X_reference=X_train,
        District="Yeni", DistrictTier=2, County="Karasu", CountyTier=2,
        Room=2, LivingRoom=1, Bathroom=1, NetSqm=85, GrossSqm=95,
        Floor="2. Kat", SubCategory="Yazlık", Heating="Kombi",
        Usage="Boş", RegisterState="Kat Mülkiyeti",
    )
    print("Predicted Price Category:", result)
