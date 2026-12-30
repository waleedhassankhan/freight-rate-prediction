"""Loading and cleaning. Every rule here uses load features only, never the target."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def clean(frame: pd.DataFrame, default_weight: float) -> pd.DataFrame:
    """Return a cleaned copy, keeping every row and its order.

    * Negative weights are sign errors: their magnitudes are ordinary weights.
    * Missing weights take the median weight of the training data.
    * Missing market_index takes that day's average, because the index varies
      far more between days than within one.
    """
    out = frame.copy()
    out["weight"] = out["weight"].abs().fillna(default_weight)
    daily_mean = out.groupby("date")["market_index"].transform("mean")
    out["market_index"] = out["market_index"].fillna(daily_mean)
    if out["market_index"].isna().any():
        raise ValueError("market_index is missing for an entire day")
    return out


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) row per city, collected from pickup and delivery columns."""
    parts = [
        frame[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for frame in frames
        for side in ("pickup", "delivery")
    ]
    return pd.concat(parts).drop_duplicates("city").set_index("city").sort_index()


def complete_december(december: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the December chart file lacks.

    The market index is the average index of that day's loads in validation.csv.
    """
    out = december.copy()
    coordinates = city_coordinates(validation)
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = out[side].map(coordinates["lat"])
        out[f"{side}_lon"] = out[side].map(coordinates["lon"])
    out["market_index"] = out["date"].map(validation.groupby("date")["market_index"].mean())
    return out


def rate_per_mile(frame: pd.DataFrame) -> np.ndarray:
    return (frame["posted_rate"] / frame["distance"]).to_numpy()
