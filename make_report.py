"""Build report.docx from the evaluation results and the scorer's December chart.

Run evaluate.py, predict.py and score.py first.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

from freight.data import TRAIN_PATH, clean, load, rate_per_mile
from freight.models import EQUIPMENT, StructuredRateModel, quarter_end_ramp

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DECEMBER_CHART = ROOT / "scorer_results" / "candidate_december.png"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"


def new_axis(title):
    figure, axis = plt.subplots(figsize=(7, 2.7), dpi=200)
    axis.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    return figure, axis


def save(figure, name):
    path = RESULTS / name
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


def signal_chart(train):
    data = train.assign(rpm=rate_per_mile(train), month=train["date"].dt.month)
    correlation = data.groupby("month")[["quote_signal", "rpm"]].apply(
        lambda part: part["quote_signal"].corr(part["rpm"], method="spearman"))
    figure, axis = new_axis("quote_signal flips meaning from month to month")
    axis.bar(range(len(correlation)), correlation, width=0.45, color=BLUE)
    axis.axhline(0, color=MUTED, linewidth=0.8)
    axis.set_xticks(range(len(correlation)), pd.to_datetime(correlation.index, format="%m").strftime("%b"))
    axis.set_yticks([-1, -0.5, 0, 0.5, 1])
    axis.set_ylabel("Rank correlation with\nrate per mile", fontsize=8, color=MUTED)
    return save(figure, "quote_signal.png")


def ramp_chart(train, model):
    """Daily price level with every modeled effect except the quarter-end ramp removed."""
    equipment = np.column_stack([train["equipment"].eq(name) for name in EQUIPMENT])
    ramp = (equipment * quarter_end_ramp(train["date"])[:, None]) @ model.coef_[-len(EQUIPMENT):]
    residual = np.log(rate_per_mile(train)) - model.predict_log_rpm(train)
    daily = 100 * np.expm1(pd.Series(residual + ramp).groupby(train["date"].to_numpy()).median())
    figure, axis = new_axis("Prices climb through the last month of each quarter, then reset")
    axis.plot(daily.index, daily, color=BLUE, linewidth=2, solid_capstyle="round")
    for day in ("2025-03-31", "2025-06-30", "2025-09-30"):
        day = pd.Timestamp(day)
        axis.annotate(day.strftime("%b %d"), (day, daily[day]), xytext=(6, 0),
                      textcoords="offset points", ha="left", fontsize=8, color=INK)
    axis.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    axis.set_ylim(top=daily.max() + 1)
    axis.set_ylabel("Unexplained price\nlevel (%)", fontsize=8, color=MUTED)
    return save(figure, "quarter_end.png")


def add_table(document, header, rows, widths=None):
    table = document.add_table(rows=1, cols=len(header), style="Light List Accent 1")
    for cell, text in zip(table.rows[0].cells, header):
        cell.text = text
    for row in rows:
        for cell, text in zip(table.add_row().cells, row):
            cell.text = str(text)
    if widths:
        table.autofit = False
        for column, width in zip(table.columns, widths):
            for cell in column.cells:
                cell.width = Inches(width)
    document.add_paragraph()


def main() -> None:
    train_raw = load(TRAIN_PATH)
    train = clean(train_raw, train_raw["weight"].abs().median())
    model = StructuredRateModel().fit(train)
    scores = pd.read_csv(RESULTS / "fold_scores.csv")
    unseen = pd.read_csv(RESULTS / "unseen_city_scores.csv").groupby("city_effect").mean(numeric_only=True)
    random = scores[scores["fold"] == "Random 20%"].set_index("model")
    timed = scores[scores["fold"] != "Random 20%"]
    mean = timed.groupby("model").mean(numeric_only=True)
    final = timed[timed["model"] == "Structured"].set_index("fold")
    leak = "LightGBM + quote_signal"

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(0.9)
        section.top_margin = section.bottom_margin = Inches(0.8)
    paragraph = doc.add_paragraph
    bullet = lambda text: doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("Freight Rate Prediction: Validation Report", 0)
    paragraph(
        f"The final model predicts rate per mile from load features, market index and calendar effects. "
        f"Tested on months it had not seen, its median error was {mean.loc['Structured', 'MedAPE_%']:.1f}% "
        f"and its mean absolute error ${mean.loc['Structured', 'MAE']:.0f} per load. "
        f"It deliberately ignores quote_signal, whose relationship to price is not stable over time.")

    doc.add_heading("1. How the data was split", 1)
    paragraph(
        "The labeled loads run from January to October 2025 and the loads to predict are from November and "
        "December. A random split would let a model learn from the same days it is tested on, which is not "
        "possible in the real task. I used three time-ordered folds with the same two-month horizon instead:")
    add_table(doc, ["Fold", "Train on", "Test on"], [
        ["1", "January-April", "May-June"], ["2", "January-June", "July-August"],
        ["3", "January-August", "September-October"]])
    paragraph("Fill values and all model parameters were computed from each fold's training part only. "
              "The final model was then refitted on all ten months.")
    paragraph(
        f"The choice of split changes the conclusion. On a random 20% split, LightGBM with quote_signal has the "
        f"lowest error (MAE ${random.loc[leak, 'MAE']:.0f}, against ${random.loc['Structured', 'MAE']:.0f} for "
        f"the final model). On future months it is much worse (${mean.loc[leak, 'MAE']:.0f} against "
        f"${mean.loc['Structured', 'MAE']:.0f}).")

    doc.add_heading("2. Findings that shaped the model", 1)
    paragraph(
        "quote_signal is unsafe. It nearly equals rate per mile in January-March, June and September, is "
        "inverted in April, May, July and October, and is unrelated in August. In November and December it is "
        "also unrelated to distance and equipment, which it tracks closely in every month where it carries "
        "information. I therefore excluded it.")
    doc.add_picture(str(signal_chart(train)), width=Inches(6.2))
    paragraph(
        "Prices rise at quarter end. After accounting for the load, market index, trend and weekday, prices "
        "climb for about 30 days before the end of each quarter and reset the next day. The pattern appears in "
        "all three complete quarters and is strongest for flatbed. December closes a quarter, so the model "
        "includes this ramp.")
    doc.add_picture(str(ramp_chart(train, model)), width=Inches(6.2))

    doc.add_heading("3. Data quality", 1)
    add_table(doc, ["Issue", "Training", "Validation", "Treatment"], [
        ["Negative weight", "292", "145", "Absolute value (sign error)"],
        ["Missing weight", "300", "165", "Training median"],
        ["Missing market_index", "374", "249", "Average of that day's loads"],
        ["Rate roughly 2-5x too high or low", f"{(~model.kept_).sum()}", "Unknown",
         "Ignored in fitting, kept in test scores"],
        ["Implausible coordinates", "Some cities", "Some cities", "Rely on the given distance; coordinates only place new cities"],
        ["Cities not in training", "-", "8 cities, 1,447 loads", "Estimate from nearby cities"],
    ], [2.0, 0.9, 1.5, 2.3])

    doc.add_heading("4. Model choice and results", 1)
    paragraph(
        "The final model is a regularized regression on the logarithm of rate per mile. It combines smooth "
        "curves for distance and weight with effects for equipment, weekday, market index, trend, quarter end, "
        "city and lane. Lane effects are shrunk when few loads support them. Rows whose rate is more than "
        "about 20% away from the fit are dropped and the model is refitted.")
    names = {"Structured + LightGBM": "Final model + LightGBM correction", "Structured": "Final model",
             "LightGBM": "LightGBM", leak: "LightGBM with quote_signal",
             "Structured, no trend": "Final model without trend",
             "Structured, no ramp": "Final model without quarter-end ramp",
             "Structured, no lanes": "Final model without lane effects",
             "Median baseline": "Median by equipment and distance"}
    paragraph("Average over the three time folds:")
    add_table(doc, ["Model", "MAE", "RMSE", "MAPE", "Median error"], [
        [names[name], f"${row['MAE']:.1f}", f"${row['RMSE']:.0f}", f"{row['MAPE_%']:.2f}%", f"{row['MedAPE_%']:.2f}%"]
        for name, row in mean.sort_values("MAE").iterrows()], [3.1, 0.8, 0.8, 0.8, 1.2])
    paragraph("Final model by fold:")
    add_table(doc, ["Test months", "MAE", "RMSE", "MAPE", "Median error", "Median bias"], [
        [fold, f"${row['MAE']:.1f}", f"${row['RMSE']:.0f}", f"{row['MAPE_%']:.2f}%",
         f"{row['MedAPE_%']:.2f}%", f"{row['bias_%']:+.2f}%"] for fold, row in final.iterrows()])
    paragraph(
        "Adding a LightGBM correction improved MAE by less than 1% and not in every fold, so I kept the simpler "
        "model. MAE, MAPE and especially RMSE are inflated by the roughly 1.4% of test loads with corrupted "
        "rates, which no model here can predict. Median error better reflects a typical load.")
    paragraph(
        f"To test new cities, I removed eight random cities from training and scored only the loads that touch "
        f"them, five times. Estimating their effect from nearby cities gave a median error of "
        f"{unseen.loc['from nearby cities', 'MedAPE_%']:.1f}%, against "
        f"{unseen.loc['average city', 'MedAPE_%']:.1f}% when treating them as average cities.")

    doc.add_heading("5. December prediction chart", 1)
    paragraph("Produced by the provided score.py for the fixed Lexington to Fort Wayne load:")
    doc.add_picture(str(DECEMBER_CHART), width=Inches(6.4))
    paragraph(
        "The weekly wave is the weekday effect, which peaks on Thursday. The upward drift is mostly the "
        "quarter-end ramp. The December file has no market index, so I used the average index of each day's "
        "loads in validation.csv.")

    doc.add_heading("6. Limitations", 1)
    bullet("The upward trend is assumed to continue through December. With ten months of data it cannot be "
           "separated from yearly seasonality.")
    bullet("No Thanksgiving or Christmas effect is modeled. The data contains neither, and the holidays it does "
           "contain show no visible effect.")
    bullet("I found the quarter-end pattern while exploring all ten months, so the fold scores are slightly "
           "optimistic. Each fold still estimated the size of the effect from its own training months.")
    doc.save(ROOT / "report.docx")
    print("Wrote report.docx")


if __name__ == "__main__":
    main()
