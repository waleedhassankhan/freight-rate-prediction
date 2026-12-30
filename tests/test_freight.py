import numpy as np
import pandas as pd
import pytest

from freight.data import TRAIN_PATH, VALIDATION_PATH, clean, load
from freight.models import StructuredRateModel, quarter_end_ramp


@pytest.fixture(scope="module")
def data():
    train, validation = load(TRAIN_PATH), load(VALIDATION_PATH)
    return clean(train, 31000.0), clean(validation, 31000.0)


@pytest.fixture(scope="module")
def model(data):
    return StructuredRateModel().fit(data[0])


def test_clean_fixes_values_and_keeps_rows():
    raw = load(VALIDATION_PATH)
    out = clean(raw, 31000.0)
    assert out["load_id"].tolist() == raw["load_id"].tolist()
    assert (out["weight"] > 0).all()
    assert out["market_index"].notna().all()
    assert (raw["weight"] < 0).any(), "clean() must not modify its input"


def test_ramp_peaks_at_quarter_end_then_resets():
    dates = pd.Series(pd.to_datetime(["2025-11-15", "2025-12-16", "2025-12-31", "2025-10-01"]))
    assert quarter_end_ramp(dates) == pytest.approx([0, 0.5, 1, 0])


def test_predictions_are_positive_for_unseen_cities_too(data, model):
    train, validation = data
    unseen = ~validation["pickup"].isin(train["pickup"])
    assert unseen.any()
    predicted = model.predict(validation)
    assert np.isfinite(predicted).all() and (predicted > 0).all()


def test_quote_signal_is_not_used(data, model):
    sample = data[1].head(200)
    changed = sample.assign(quote_signal=99.0)
    assert np.array_equal(model.predict(sample), model.predict(changed))


def test_recovers_known_price_differences(data, model):
    load_ = data[1].head(1)
    price = {name: model.predict(load_.assign(equipment=name))[0] for name in ("Dry Van", "Flatbed", "Reefer")}
    assert price["Dry Van"] < price["Flatbed"] < price["Reefer"]
