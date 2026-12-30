"""Compare candidate models on time-ordered folds. Writes results/*.csv."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from freight.data import TRAIN_PATH, clean, load
from freight.models import GradientBoosting, HybridModel, MedianBaseline, StructuredRateModel

RESULTS = Path(__file__).resolve().parent / "results"

# Each fold trains on everything before `start` and tests on the next two months,
# the same horizon as the real task (train to October, predict November-December).
FOLDS = {
    "May-Jun": ("2025-05-01", "2025-07-01"),
    "Jul-Aug": ("2025-07-01", "2025-09-01"),
    "Sep-Oct": ("2025-09-01", "2025-11-01"),
}
MODELS = {
    "Median baseline": MedianBaseline,
    "LightGBM + quote_signal": lambda: GradientBoosting(use_quote_signal=True),
    "LightGBM": GradientBoosting,
    "Structured": StructuredRateModel,
    "Structured + LightGBM": HybridModel,
    "Structured, no ramp": lambda: StructuredRateModel(use_ramp=False),
    "Structured, no trend": lambda: StructuredRateModel(use_trend=False),
    "Structured, no lanes": lambda: StructuredRateModel(use_lanes=False),
}
N_UNSEEN_CITIES = 8  # as many as are new in validation.csv


def score(actual, predicted) -> dict[str, float]:
    error = np.abs(actual - predicted)
    relative = error / actual
    return {
        "MAE": error.mean(),
        "RMSE": np.sqrt((error**2).mean()),
        "MAPE_%": 100 * relative.mean(),
        "MedAPE_%": 100 * np.median(relative),
        "bias_%": 100 * np.median(predicted / actual - 1),
    }


def prepare(train_raw, test_raw):
    """Clean both parts using statistics from the training part only."""
    weight = train_raw["weight"].abs().median()
    return clean(train_raw, weight), clean(test_raw, weight)


def run(model_name, fold, train_raw, test_raw):
    train, test = prepare(train_raw, test_raw)
    predicted = MODELS[model_name]().fit(train).predict(test)
    return {"model": model_name, "fold": fold, **score(test["posted_rate"].to_numpy(), predicted)}


def run_unseen_cities(seed, geography, frame):
    """Sep-Oct fold with 8 random cities removed from training; score only their loads."""
    start, end = FOLDS["Sep-Oct"]
    cities = np.random.default_rng(seed).choice(sorted(frame["pickup"].unique()), N_UNSEEN_CITIES, False)
    touches = frame["pickup"].isin(cities) | frame["delivery"].isin(cities)
    train, test = prepare(frame[(frame["date"] < start) & ~touches],
                          frame[(frame["date"] >= start) & (frame["date"] < end) & touches])
    predicted = StructuredRateModel(use_geography=geography).fit(train).predict(test)
    return {"city_effect": "from nearby cities" if geography else "average city", "seed": seed,
            **score(test["posted_rate"].to_numpy(), predicted)}


def main() -> None:
    frame = load(TRAIN_PATH)
    jobs = []
    for fold, (start, end) in FOLDS.items():
        train = frame[frame["date"] < start]
        test = frame[(frame["date"] >= start) & (frame["date"] < end)]
        jobs += [delayed(run)(name, fold, train, test) for name in MODELS]
    # A random split, shown only to demonstrate how misleading it is here.
    held_out = np.random.default_rng(0).random(len(frame)) < 0.2
    jobs += [delayed(run)(name, "Random 20%", frame[~held_out], frame[held_out])
             for name in ("LightGBM + quote_signal", "LightGBM", "Structured")]
    unseen = [delayed(run_unseen_cities)(seed, geography, frame)
              for seed in range(5) for geography in (True, False)]

    with Parallel(n_jobs=4) as pool:
        folds = pd.DataFrame(pool(jobs))
        cities = pd.DataFrame(pool(unseen))

    RESULTS.mkdir(exist_ok=True)
    folds.to_csv(RESULTS / "fold_scores.csv", index=False, float_format="%.4f")
    cities.to_csv(RESULTS / "unseen_city_scores.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(folds.round(2).to_string(index=False))
    timed = folds[folds["fold"] != "Random 20%"]
    print("\nAverage over the three time folds")
    print(timed.drop(columns="fold").groupby("model").mean().sort_values("MAE").round(2).to_string())
    print("\nLoads touching cities never seen in training (5 draws)")
    print(cities.drop(columns="seed").groupby("city_effect").mean().round(2).to_string())


if __name__ == "__main__":
    main()
