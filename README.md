# Freight Rate Prediction

Predicts `posted_rate` for 12,000 loads from November and December 2025, using 48,000 labeled loads from January to October. The original brief is in [Freight_Rate_ML_Assessment.pdf](Freight_Rate_ML_Assessment.pdf).

**Result:** 1.2% median error and $88 mean absolute error, averaged over three tests on future months. See [report.docx](report.docx) for the full validation write-up.

**Video:** [2-minute captioned walkthrough](video/walkthrough.mp4) of the findings, validation, results and key code (no audio).

## Run it

Developed with Python 3.12.

```bash
python -m pip install -r requirements.txt

python evaluate.py      # compare models on time-ordered folds -> results/
python predict.py       # train on all data, write both prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python make_report.py   # rebuild report.docx
python -m pytest        # tests
```

`predict.py` writes `validation_predictions.csv` and fills the `predicted_rate` column of `data/december_chart_inputs.csv`. `score.py` checks both and creates `scorer_results/candidate_december.png`.

## Approach

- **Split by time.** Each fold trains on earlier months and tests on the next two, like the real task.
- **Exclude `quote_signal`.** It matches rate per mile in some months, is inverted in others, and appears to be noise in the months to predict.
- **Model the price formula.** A robust regression on log rate per mile, with smooth distance and weight curves plus equipment, weekday, market index, trend, city and lane effects.
- **Include the quarter-end ramp.** Prices climb for about 30 days before each quarter ends, then reset.
- **Handle new cities.** Eight validation cities are absent from training, so their effect is estimated from nearby cities.

## Files

| Path | Purpose |
|---|---|
| `freight/data.py` | Loading and cleaning |
| `freight/models.py` | Final model and the alternatives it was compared with |
| `evaluate.py` | Time-ordered validation |
| `predict.py` | Final training and predictions |
| `make_report.py` | Report and its figures |
| `score.py` | Provided scorer, unchanged |
| `video/walkthrough.mp4` | Captioned walkthrough |
