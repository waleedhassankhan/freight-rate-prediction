"""Train on all labeled data and write both prediction files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from freight.data import (DECEMBER_PATH, TEMPLATE_PATH, TRAIN_PATH, VALIDATION_PATH, clean,
                          complete_december, load)
from freight.models import StructuredRateModel

ROOT = Path(__file__).resolve().parent


def main() -> None:
    train_raw, validation_raw = load(TRAIN_PATH), load(VALIDATION_PATH)
    weight = train_raw["weight"].abs().median()
    train, validation = clean(train_raw, weight), clean(validation_raw, weight)

    model = StructuredRateModel().fit(train)
    print(f"Trained on {model.kept_.sum():,} of {len(train):,} loads "
          f"({(~model.kept_).sum()} corrupted rates ignored)")

    predictions = pd.Series(model.predict(validation), index=validation["load_id"])
    template = pd.read_csv(TEMPLATE_PATH)
    template["predicted_rate"] = template["load_id"].map(predictions).round(2)
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    december = pd.read_csv(DECEMBER_PATH)
    inputs = complete_december(load(DECEMBER_PATH), validation)
    december["predicted_rate"] = model.predict(inputs).round(2)
    december.to_csv(DECEMBER_PATH, index=False)
    print(f"Wrote {len(template):,} validation and {len(december)} December predictions")


if __name__ == "__main__":
    main()
