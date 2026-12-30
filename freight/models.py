"""Models. All predict log(rate per mile) internally and return dollars."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

from freight.data import city_coordinates, rate_per_mile

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
TREND_ORIGIN = pd.Timestamp("2025-01-01")
RAMP_DAYS = 30


def quarter_end_ramp(dates: pd.Series) -> np.ndarray:
    """0 until 30 days before quarter end, rising linearly to 1 on the last day."""
    dates = pd.DatetimeIndex(dates)
    days_left = (dates + pd.offsets.QuarterEnd(0) - dates).days.to_numpy()
    return np.clip(1 - days_left / RAMP_DAYS, 0, 1)


class MedianBaseline:
    """Median rate per mile by equipment and distance band."""

    BANDS = [0, 100, 250, 500, 1000, 1500, 2000, np.inf]

    def _key(self, frame):
        band = pd.cut(frame["distance"], self.BANDS, labels=False)
        return frame["equipment"] + "|" + band.astype(str)

    def fit(self, frame):
        self.table_ = pd.Series(rate_per_mile(frame)).groupby(self._key(frame).to_numpy()).median()
        return self

    def predict(self, frame):
        return self._key(frame).map(self.table_).to_numpy() * frame["distance"].to_numpy()


class GradientBoosting:
    """LightGBM with an absolute-error loss, optionally given quote_signal."""

    def __init__(self, use_quote_signal=False, use_ramp=True, threads=3):
        self.use_quote_signal = use_quote_signal
        self.use_ramp = use_ramp
        self.threads = threads

    def _features(self, frame):
        columns = ["distance", "weight", "market_index", "pickup_lat", "pickup_lon",
                   "delivery_lat", "delivery_lon"]
        x = frame[columns].copy()
        x["equipment"] = frame["equipment"].map(EQUIPMENT.index)
        x["day_of_week"] = frame["date"].dt.dayofweek
        x["day_of_year"] = frame["date"].dt.dayofyear
        if self.use_ramp:
            x["ramp"] = quarter_end_ramp(frame["date"])
        if self.use_quote_signal:
            x["quote_signal"] = frame["quote_signal"]
        return x

    def fit(self, frame):
        self.model_ = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=600, learning_rate=0.05, num_leaves=31,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=0, n_jobs=self.threads, verbose=-1,
        ).fit(self._features(frame), np.log(rate_per_mile(frame)))
        return self

    def predict(self, frame):
        return np.exp(self.model_.predict(self._features(frame))) * frame["distance"].to_numpy()


class StructuredRateModel:
    """Additive model of log(rate per mile), i.e. a multiplicative price formula.

    smooth(distance) + smooth(weight) + equipment + day of week + market index
    + trend + quarter-end ramp per equipment + city effects + lane effect

    * Robust: rows whose rate is off by more than `trim` (log scale) are dropped
      and the model is refitted, so corrupted rates do not steer it.
    * Cities absent from training get an effect estimated from nearby cities.
    * Lane effects are shrunk towards zero according to how many loads support them.
    """

    def __init__(self, use_ramp=True, use_trend=True, use_lanes=True, use_geography=True,
                 lane_shrinkage=4.0, trim=0.2, alpha=0.01):
        self.use_ramp = use_ramp
        self.use_trend = use_trend
        self.use_lanes = use_lanes
        self.use_geography = use_geography
        self.lane_shrinkage = lane_shrinkage
        self.trim = trim
        self.alpha = alpha

    def _load_matrix(self, frame):
        equipment = np.column_stack([frame["equipment"].eq(name) for name in EQUIPMENT]).astype(float)
        day_of_week = np.eye(7)[frame["date"].dt.dayofweek]
        parts = [
            self.distance_spline_.transform(np.log(frame[["distance"]].to_numpy())),
            self.weight_spline_.transform(frame[["weight"]].to_numpy()),
            equipment, day_of_week, frame[["market_index"]].to_numpy(),
        ]
        if self.use_trend:
            years = (frame["date"] - TREND_ORIGIN).dt.days.to_numpy() / 365
            parts.append(years[:, None])
        if self.use_ramp:
            parts.append(equipment * quarter_end_ramp(frame["date"])[:, None])
        return np.hstack(parts)

    def _city_matrix(self, frame):
        """Pickup and delivery share one effect per city."""
        return sum(
            (frame[side].to_numpy()[:, None] == self.cities_[None, :]).astype(float)
            for side in ("pickup", "delivery")
        )

    @staticmethod
    def _lane(frame):
        return frame["pickup"] + ">" + frame["delivery"]

    def fit(self, frame):
        target = np.log(rate_per_mile(frame))
        self.distance_spline_ = SplineTransformer(8).fit(np.log(frame[["distance"]].to_numpy()))
        self.weight_spline_ = SplineTransformer(8).fit(frame[["weight"]].to_numpy())
        coordinates = city_coordinates(frame)
        self.cities_ = coordinates.index.to_numpy()

        x = np.hstack([self._load_matrix(frame), self._city_matrix(frame)])
        keep = np.ones(len(frame), dtype=bool)
        for _ in range(4):
            ridge = Ridge(alpha=self.alpha).fit(x[keep], target[keep])
            residual = target - ridge.predict(x)
            keep = np.abs(residual) < self.trim
        self.kept_ = keep

        n_cities = len(self.cities_)
        self.coef_ = ridge.coef_[:-n_cities]
        self.intercept_ = ridge.intercept_
        self.city_effect_ = pd.Series(ridge.coef_[-n_cities:], index=self.cities_)
        kernel = ConstantKernel(1.0) * RBF([5.0, 10.0], (1.0, 100.0)) + WhiteKernel(0.1)
        self.geography_ = GaussianProcessRegressor(
            kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0
        ).fit(coordinates[["lat", "lon"]].to_numpy(), self.city_effect_.to_numpy())

        lanes = pd.Series(residual[keep]).groupby(self._lane(frame)[keep].to_numpy())
        self.lane_effect_ = lanes.sum() / (lanes.count() + self.lane_shrinkage)
        return self

    def _city_effects(self, frame):
        total = np.zeros(len(frame))
        for side in ("pickup", "delivery"):
            effect = frame[side].map(self.city_effect_).to_numpy(dtype=float)
            unseen = np.isnan(effect)
            if unseen.any():
                effect[unseen] = self.city_effect_.mean()
                if self.use_geography:
                    where = frame.loc[unseen, [f"{side}_lat", f"{side}_lon"]].to_numpy()
                    effect[unseen] = self.geography_.predict(where)
            total += effect
        return total

    def predict_log_rpm(self, frame):
        out = self._load_matrix(frame) @ self.coef_ + self.intercept_ + self._city_effects(frame)
        if self.use_lanes:
            out += self._lane(frame).map(self.lane_effect_).fillna(0).to_numpy()
        return out

    def predict(self, frame):
        return np.exp(self.predict_log_rpm(frame)) * frame["distance"].to_numpy()


class HybridModel:
    """Structured model plus a small LightGBM correction fitted to its residuals."""

    FEATURES = ["distance", "weight", "market_index", "pickup_lat", "pickup_lon",
                "delivery_lat", "delivery_lon"]

    def __init__(self, threads=3):
        self.threads = threads

    def _features(self, frame):
        return frame[self.FEATURES].assign(
            equipment=frame["equipment"].map(EQUIPMENT.index), ramp=quarter_end_ramp(frame["date"]))

    def fit(self, frame):
        self.base_ = StructuredRateModel().fit(frame)
        residual = np.log(rate_per_mile(frame)) - self.base_.predict_log_rpm(frame)
        self.correction_ = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=200, learning_rate=0.03, num_leaves=15,
            min_child_samples=200, random_state=0, n_jobs=self.threads, verbose=-1,
        ).fit(self._features(frame), residual)
        return self

    def predict(self, frame):
        return self.base_.predict(frame) * np.exp(self.correction_.predict(self._features(frame)))
