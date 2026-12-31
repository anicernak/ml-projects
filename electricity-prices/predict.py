"""Predict Swiss electricity prices from other countries' prices with a Gaussian process.

Compares two ways of filling in missing values, using 10-fold cross-validation.

Usage: python predict.py path/to/train.csv
"""
import sys

import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "price_CHF"


def load_data(path):
    data = pd.read_csv(path).dropna(subset=[TARGET])  # rows without a target can't be used
    X = pd.get_dummies(data.drop(columns=[TARGET]), columns=["season"], dtype=float)
    return X, data[TARGET]


def build_model(imputer):
    # Matern: smooth but not perfectly smooth functions. WhiteKernel: noise in the prices.
    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1)
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
    return make_pipeline(imputer, StandardScaler(), gp)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    X, y = load_data(sys.argv[1])
    print(f"{len(X)} rows, {X.isna().to_numpy().mean():.0%} of the inputs missing, target std {y.std():.2f}")

    folds = KFold(n_splits=10, shuffle=True, random_state=42)
    imputers = {"median": SimpleImputer(strategy="median"), "5 nearest neighbors": KNNImputer(n_neighbors=5)}
    for name, imputer in imputers.items():
        scores = cross_validate(build_model(imputer), X, y, cv=folds, n_jobs=-1,
                                scoring=("r2", "neg_root_mean_squared_error"))
        r2, rmse = scores["test_r2"], -scores["test_neg_root_mean_squared_error"]
        print(f"{name:20s} R2 {r2.mean():.3f} +/- {r2.std():.3f}   RMSE {rmse.mean():.3f}")


if __name__ == "__main__":
    main()
