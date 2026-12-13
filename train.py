from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


FILE_NAMES = {
    "train": ("train-test.csv", "train_test.csv"),
    "final": ("validation.csv",),
    "template": ("validation-predictions-template.csv", "validation_predictions_template.csv"),
    "december": ("december-chart-inputs.csv", "december_chart_inputs.csv"),
}
TARGET = "posted_rate"
CATEGORIES = ["pickup", "delivery", "equipment", "lane", "weekday"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
DISTANCE_BINS = [0, 150, 300, 500, 750, 1_000, 1_500, 2_250, np.inf]
SEED = 42
SELECTION_MONTHS = ("2025-08", "2025-09")
TEST_MONTH = "2025-10"
DATA_COLUMNS = {"load_id", "pickup", "delivery", "distance", "equipment", "weight", "date"}


def read_input(data_dir: Path, key: str) -> pd.DataFrame:
    for name in FILE_NAMES[key]:
        path = data_dir / name
        if path.is_file():
            return pd.read_csv(path, parse_dates=["date"] if key != "template" else None)
    raise FileNotFoundError(f"Missing {key} input in {data_dir}. Expected one of {FILE_NAMES[key]}.")


def validate_inputs(train: pd.DataFrame, final: pd.DataFrame, template: pd.DataFrame) -> None:
    for name, rows in (("labeled", train), ("prediction", final)):
        missing = DATA_COLUMNS - set(rows.columns)
        if missing:
            raise ValueError(f"Missing {name} fields: {sorted(missing)}")
        if rows.load_id.isna().any() or rows.load_id.duplicated().any():
            raise ValueError(f"Expected unique, non-missing {name} load IDs.")
        if rows.date.isna().any() or not np.isfinite(rows.distance).all() or rows.distance.le(0).any():
            raise ValueError(f"Expected dates and finite positive distances in {name} input.")
    if train.date.max() >= final.date.min():
        raise ValueError("Prediction dates must strictly follow the labeled dates.")
    if set(train.load_id) & set(final.load_id):
        raise ValueError("Labeled and prediction load IDs must be disjoint.")
    if not np.isfinite(train[TARGET]).all() or train[TARGET].le(0).any():
        raise ValueError("Expected finite positive rates in the labeled input.")
    if (
        list(template.columns) != ["load_id", "predicted_rate"]
        or len(template) != 12_000
        or template.load_id.duplicated().any()
        or set(template.load_id) != set(final.load_id)
    ):
        raise ValueError("The prediction template must match all 12,000 unique prediction IDs.")


def distance_bins(rows: pd.DataFrame) -> pd.Series:
    return pd.cut(rows.distance, DISTANCE_BINS)


class RateBaseline:
    def fit(self, rows: pd.DataFrame) -> RateBaseline:
        per_mile = rows[TARGET] / rows.distance
        self.equipment = per_mile.groupby(rows.equipment).median()
        self.equipment_distance = per_mile.groupby(
            [rows.equipment, distance_bins(rows)], observed=True,
        ).median()
        self.global_median = per_mile.median()
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([rows.equipment, distance_bins(rows)])
        values = self.equipment_distance.reindex(keys).to_numpy()
        fallback = rows.equipment.map(self.equipment).fillna(self.global_median).to_numpy()
        return np.where(np.isfinite(values), values, fallback) * rows.distance.to_numpy()


def city_coordinates(train: pd.DataFrame) -> pd.DataFrame:
    endpoints = [
        train[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for side in ("pickup", "delivery")
    ]
    return pd.concat(endpoints).groupby("city")[["lat", "lon"]].median()


def features(
    rows: pd.DataFrame, coordinates: pd.DataFrame, *, market: bool, annual: bool,
) -> pd.DataFrame:
    cols = pd.DataFrame(index=rows.index)
    for category in ("pickup", "delivery", "equipment"):
        cols[category] = rows[category].fillna("(unknown)").astype(str).str.strip()
    cols["lane"] = cols.pickup + " → " + cols.delivery
    cols["weekday"] = rows.date.dt.dayofweek.astype(str)
    cols["log_distance"] = np.log(rows.distance)
    cols["weight"] = rows.weight.where(rows.weight.gt(0))
    for coordinate in COORDS:
        side, axis = coordinate.split("_")
        from_city = cols[side].map(coordinates[axis])
        cols[coordinate] = rows[coordinate].fillna(from_city) if coordinate in rows else from_city
    cols["delta_lat"] = cols.delivery_lat - cols.pickup_lat
    cols["delta_lon"] = cols.delivery_lon - cols.pickup_lon
    if market:
        cols["market_index"] = rows.market_index.where(rows.market_index.gt(0))
    if annual:
        angle = (rows.date.dt.dayofyear - 1) * (2 * np.pi / 365.25)
        cols["year_sin"] = np.sin(angle)
        cols["year_cos"] = np.cos(angle)
    return cols


class LearnedRate:
    def __init__(self, kind: str, *, market: bool, annual: bool) -> None:
        self.kind = kind
        self.market = market
        self.annual = annual

    def fit(self, rows: pd.DataFrame) -> LearnedRate:
        self.coordinates = city_coordinates(rows)
        frame = features(rows, self.coordinates, market=self.market, annual=self.annual)
        target = np.log(rows[TARGET] / rows.distance)
        if self.kind == "additive":
            lo, hi = target.quantile([0.01, 0.99])
            target = target.clip(lo, hi)
            curved = ["log_distance", "weight"]
            numeric = [column for column in frame if column not in CATEGORIES + curved]
            encoder = ColumnTransformer([
                ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORIES),
                (
                    "curves",
                    make_pipeline(
                        SimpleImputer(strategy="median", add_indicator=False),
                        SplineTransformer(n_knots=5, degree=3, include_bias=False),
                    ),
                    curved,
                ),
                ("numeric", make_pipeline(SimpleImputer(), StandardScaler()), numeric),
            ])
            self.estimator = make_pipeline(encoder, Ridge(alpha=10.0))
        else:
            self.estimator = CatBoostRegressor(
                iterations=450,
                depth=6,
                learning_rate=0.065,
                loss_function="MAE",
                cat_features=CATEGORIES,
                random_seed=SEED,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
            )
        self.estimator.fit(frame, target)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        frame = features(rows, self.coordinates, market=self.market, annual=self.annual)
        return np.exp(self.estimator.predict(frame)) * rows.distance.to_numpy()


MODELS = {
    "baseline": RateBaseline,
    "additive_core": lambda: LearnedRate("additive", market=False, annual=False),
    "additive_season": lambda: LearnedRate("additive", market=False, annual=True),
    "additive_market": lambda: LearnedRate("additive", market=True, annual=True),
    "boosted_core": lambda: LearnedRate("boosted", market=False, annual=False),
    "boosted_season": lambda: LearnedRate("boosted", market=False, annual=True),
    "boosted_market": lambda: LearnedRate("boosted", market=True, annual=True),
}
CHART_MODELS = ("additive_core", "additive_season", "boosted_core", "boosted_season")


def errors(actual: pd.Series, fitted: np.ndarray) -> dict[str, float | int]:
    target = actual.to_numpy()
    residual = fitted - target
    return {
        "rows": len(target),
        "mae_usd": float(np.abs(residual).mean()),
        "rmse_usd": float(np.sqrt(np.square(residual).mean())),
        "median_ape_pct": float(100 * np.median(np.abs(residual) / target)),
        "wape_pct": float(100 * np.abs(residual).sum() / target.sum()),
        "mean_error_usd": float(residual.mean()),
    }


def temporal_fold(
    train: pd.DataFrame, month: str, model_names: tuple[str, ...],
) -> dict[str, dict[str, float | int]]:
    start = pd.Timestamp(month)
    end = start + pd.offsets.MonthBegin(1)
    history = train.loc[train.date.lt(start)]
    future = train.loc[train.date.ge(start) & train.date.lt(end)]
    if history.empty or future.empty:
        raise ValueError(f"Empty forward-validation fold: {month}.")
    metrics = {}
    for name in model_names:
        model = MODELS[name]().fit(history)
        receipt = errors(future[TARGET], model.predict(future))
        metrics[name] = receipt
        print(f"{month:<8} {name:<17} MAE ${receipt['mae_usd']:7.2f}", flush=True)
    return metrics


def select_model(metrics: dict, names: tuple[str, ...]) -> str:
    return min(names, key=lambda name: np.mean([m[name]["mae_usd"] for m in metrics.values()]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and validate a freight rate estimator.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    train, final, template, december = (
        read_input(args.data_dir, key) for key in ("train", "final", "template", "december")
    )
    validate_inputs(train, final, template)
    train = train.sort_values("date", kind="stable")

    selection = {
        month: temporal_fold(train, month, tuple(MODELS)) for month in SELECTION_MONTHS
    }
    primary = select_model(selection, tuple(name for name in MODELS if name != "baseline"))
    chart = select_model(selection, CHART_MODELS)
    test = temporal_fold(train, TEST_MONTH, tuple(dict.fromkeys(("baseline", primary, chart))))
    print(f"Selected primary: {primary}; chart: {chart}", flush=True)

    primary_fit = MODELS[primary]().fit(train)
    predictions = pd.Series(primary_fit.predict(final), index=final.load_id)
    result = template.assign(predicted_rate=template.load_id.map(predictions))
    chart_fit = primary_fit if primary == chart else MODELS[chart]().fit(train)
    december = december.assign(predicted_rate=chart_fit.predict(december))
    for frame in (result, december):
        if not np.isfinite(frame.predicted_rate).all() or frame.predicted_rate.le(0).any():
            raise ValueError("Prediction files require all rates to be finite and positive.")

    known = set(train.pickup) | set(train.delivery)
    unseen = ~final.pickup.isin(known) | ~final.delivery.isin(known)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "validation_predictions.csv", index=False, float_format="%.2f")
    december.to_csv(output / "december_predictions.csv", index=False, float_format="%.2f")
    receipt = {
        "train_rows": len(train),
        "final_rows": len(result),
        "final_rows_with_unseen_city": int(unseen.sum()),
        "selection_folds": selection,
        "october_test": test,
        "primary_model": primary,
        "chart_model": chart,
        "validation_prediction_quantiles_usd": {
            str(q): float(result.predicted_rate.quantile(q)) for q in (0, 0.01, 0.5, 0.99, 1)
        },
        "december_min_usd": float(december.predicted_rate.min()),
        "december_max_usd": float(december.predicted_rate.max()),
    }
    (output / "metrics.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
