# Rapido: Intelligent Mobility Insights

A beginner-friendly end-to-end mobility analytics project using the supplied Rapido-style dataset. It includes data cleaning, EDA, SQLite, three classification tasks, fare regression, and a Streamlit dashboard.

## 1. Business objectives

- Understand ride volume and cancellation patterns.
- Predict booking outcome: Completed, Cancelled, or Incomplete.
- Estimate booking value from pre-trip signals.
- Estimate customer cancellation risk.
- Predict driver delay risk and compare driver reliability.
- Provide operational insights for driver allocation.

## 2. Dataset

Place the five CSV files in `data/raw/`:

- `bookings.csv` (100,000 rows in the supplied archive)
- `customers.csv`
- `drivers.csv`
- `location_demand.csv`
- `time_features.csv`

The supplied archive also contains duplicate XLSX versions of time features and customers. The project uses the CSV versions to keep the pipeline consistent.

## 3. Requirements

- Python 3.10+
- `uv`
- VS Code (recommended)

Install uv if needed:

- Windows PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

## 4. Setup with uv

Open the project folder in VS Code terminal:

```bash
uv sync
```

This creates `.venv` and installs dependencies from `pyproject.toml`.

## 5. Run the pipeline

```bash
uv run python -m src.prepare_data
uv run python -m src.train_models
uv run streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## 6. Project structure

```text
rapido_intelligent_mobility/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/                 # supplied CSVs
│   └── processed/           # generated cleaned CSVs
├── models/                  # generated joblib models
├── reports/
│   └── metrics.json         # generated evaluation report
├── src/
│   ├── config.py
│   ├── prepare_data.py
│   └── train_models.py
├── pyproject.toml
├── rapido.db                # generated SQLite database
└── README.md
```

## 7. Models

| Model                 | Type                      | Target                 |
| --------------------- | ------------------------- | ---------------------- |
| Ride outcome          | Multiclass classification | `booking_status`       |
| Customer cancellation | Binary classification     | `customer_cancel_flag` |
| Driver delay          | Binary classification     | `driver_delay_flag`    |
| Fare prediction       | Regression                | `booking_value`        |

The pipeline uses an 80/20 train-test split and Random Forest models. The training script supports optional GridSearchCV through the `do_grid` parameter in `fit_classifier`; it is off by default to keep the first run manageable. Enable it for the ride outcome model by changing its call to `fit_classifier(..., do_grid=True)`.

## 8. Important data limitations

- The provided bookings table has no payment-method column; payment-method analysis cannot be produced without another source.
- No explicit pickup/drop latitude/longitude columns are supplied, so a geographic map/heatmap cannot be honestly generated. The dashboard uses city and location-level tabular summaries instead.
- No booking-level customer/driver cancellation reason fields are supplied except `incomplete_ride_reason`; do not interpret this as a complete customer-vs-driver reason dataset.
- Customer and driver tables contain aggregate historical features. Their risk models predict the supplied historical flags, not verified future outcomes.
- `booking_value` is used as the fare target. The dataset does not document whether it is a final paid amount or a pre-trip quote.
- The project excludes actual ride duration and booking outcome from fare model features to avoid obvious post-trip leakage.

## 9. Demo walkthrough

1. Run data preparation and model training.
2. Open the Streamlit app.
3. In **Overview & EDA**, show booking volume, cancellation rates, distance/fare relationship, and traffic/weather patterns.
4. In **Risk predictions**, select a customer and explain the estimated cancellation probability. Review the driver reliability table.
5. In **Fare estimator**, enter trip details and show the predicted booking value.
6. In **Model performance**, explain accuracy, weighted F1, AUC (binary models), confusion matrices, RMSE, MAE, and R².

## 10. Business interpretation

Use high-risk customer predictions to trigger a confirmation message or offer clearer fare information. Use driver delay risk and reliability alongside location demand to allocate reliable drivers to high-demand zones. Monitor cancellation rate by hour/city and compare it week over week.

The stated industry targets (85–90% classification accuracy and fare RMSE within 10%) are goals, not guaranteed outcomes. Report actual held-out test results. Do not claim the targets were achieved unless metrics demonstrate it.

## 11. Reproducibility and responsible use

The dataset appears synthetic or anonymized and is not evidence of actual Rapido operational performance. Treat model outputs as decision support, not automated punitive decisions about customers or drivers. Retrain and validate on temporally separated, production-quality data before real deployment.
