"""
house_price_predictor.py  (compatibility-friendly)

Usage:
    python house_price_predictor.py --data houses_sample.csv
Required columns in CSV: price,sqft,bhk,city
"""

import argparse
import pathlib
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

def load_data(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {"price", "sqft", "bhk", "city"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")
    return df

def make_onehot_encoder_compat(**kwargs):
    """
    Create OneHotEncoder in a way compatible with older and newer sklearn:
    - new versions use `sparse_output=False`
    - older versions use `sparse=False`
    """
    try:
        # Try new parameter name first
        return OneHotEncoder(**{**kwargs, "sparse_output": kwargs.pop("sparse", False)})
    except TypeError:
        # Fallback to older parameter name
        return OneHotEncoder(**{**kwargs, "sparse": kwargs.pop("sparse", False)})

def preprocess_and_train(df: pd.DataFrame, random_state=42):
    X = df.drop(columns=["price"])
    y = df["price"].values

    X = X.dropna(how="all")

    numeric_features = ["sqft", "bhk"]
    categorical_features = ["city"]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Build OneHotEncoder compatibly
    # We want the encoder to return dense array for ColumnTransformer compatibility.
    try:
        # preferred/newer API
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # older sklearn
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", encoder),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    lr_pipeline = Pipeline([
        ("pre", preprocessor),
        ("lr", LinearRegression())
    ])

    rf_pipeline = Pipeline([
        ("pre", preprocessor),
        ("rf", RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    # Fit Linear Regression
    lr_pipeline.fit(X_train, y_train)
    y_pred_lr = lr_pipeline.predict(X_test)
    # Version-compatible RMSE: compute MSE then sqrt
    rmse_lr = float(np.sqrt(mean_squared_error(y_test, y_pred_lr)))

    # Fit Random Forest
    rf_pipeline.fit(X_train, y_train)
    y_pred_rf = rf_pipeline.predict(X_test)
    rmse_rf = float(np.sqrt(mean_squared_error(y_test, y_pred_rf)))

    results = {
        "lr": {"pipeline": lr_pipeline, "rmse": rmse_lr},
        "rf": {"pipeline": rf_pipeline, "rmse": rmse_rf},
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_lr": y_pred_lr,
        "y_pred_rf": y_pred_rf,
    }
    return results

def save_model(model_pipeline, path: pathlib.Path):
    joblib.dump(model_pipeline, path)
    print(f"Saved model to: {path}")

def main():
    parser = argparse.ArgumentParser(description="House Price Predictor")
    parser.add_argument("--data", type=str, default="houses.csv",
                        help="Path to CSV file with columns price,sqft,bhk,city")
    parser.add_argument("--out", type=str, default="best_model.joblib",
                        help="Filename to save best model")
    args = parser.parse_args()

    data_path = pathlib.Path(args.data)
    if not data_path.exists():
        print(f"Data file not found: {data_path}")
        print("You can create a small sample file named 'houses.csv' with columns: price,sqft,bhk,city")
        sample = pd.DataFrame([
            {"price": 450000, "sqft": 1200, "bhk": 3, "city": "San Francisco"},
            {"price": 350000, "sqft": 900,  "bhk": 2, "city": "San Francisco"},
            {"price": 250000, "sqft": 850,  "bhk": 2, "city": "Oakland"},
            {"price": 150000, "sqft": 600,  "bhk": 1, "city": "Sacramento"},
            {"price": 600000, "sqft": 1500, "bhk": 4, "city": "San Francisco"},
            {"price": 200000, "sqft": 700,  "bhk": 1, "city": "Oakland"},
            {"price": 300000, "sqft": 1000, "bhk": 3, "city": "Sacramento"},
            {"price": 275000, "sqft": 950,  "bhk": 2, "city": "Oakland"},
            {"price": 420000, "sqft": 1100, "bhk": 3, "city": "San Francisco"},
            {"price": 180000, "sqft": 650,  "bhk": 1, "city": "Sacramento"},
        ])
        sample.to_csv("houses_sample.csv", index=False)
        print("Sample `houses_sample.csv` created — edit it and re-run with `--data houses_sample.csv`")
        return

    df = load_data(data_path)
    results = preprocess_and_train(df)

    rmse_lr = results["lr"]["rmse"]
    rmse_rf = results["rf"]["rmse"]
    print(f"LinearRegression RMSE: {rmse_lr:.2f}")
    print(f"RandomForest RMSE:     {rmse_rf:.2f}")

    if rmse_rf < rmse_lr:
        best = results["rf"]["pipeline"]
        print("Selected model: RandomForestRegressor")
    else:
        best = results["lr"]["pipeline"]
        print("Selected model: LinearRegression")

    save_model(best, pathlib.Path(args.out))

    sample_X = results["X_test"].reset_index(drop=True)
    actual = results["y_test"]
    pred = results["y_pred_rf"] if rmse_rf < rmse_lr else results["y_pred_lr"]
    comparison = sample_X.copy()
    comparison["actual_price"] = actual
    comparison["pred_price"] = pred
    print("\nSample predictions (first 8 rows):")
    print(comparison.head(8).to_string(index=False))

if __name__ == "__main__":
    main()

