"""
CodeAlpha Data Science - Task 4: Sales Prediction using Python
--------------------------------------------------------------
Goal: Predict product sales from advertising spend on TV, Radio, and
Newspaper, and explain which channels drive sales.

Dataset: data/Advertising.csv - the exact Kaggle dataset linked in the
CodeAlpha task document
(https://www.kaggle.com/datasets/bumba5341/advertisingcsv).

Workflow:
1. Load and clean the Advertising dataset.
2. Explore relationships between ad spend and sales.
3. Compare regression models (Linear, Ridge, Random Forest,
   Gradient Boosting) with cross-validation.
4. Evaluate the best model on held-out test data (R2, MAE, RMSE).
5. Save charts, metrics, coefficients, and predictions.

Run:  python sales_prediction.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "Advertising.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    # Normalise column names: drop any index column, use title case.
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.columns = [c.strip().title() for c in df.columns]
    df = df.rename(columns={"Tv": "TV"})
    expected = ["TV", "Radio", "Newspaper", "Sales"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}; found {list(df.columns)}")
    df = df[expected].apply(pd.to_numeric, errors="coerce")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    return df


def explore(df: pd.DataFrame) -> None:
    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:\n", df.head())
    print("\nMissing values:\n", df.isna().sum())
    print("\nSummary statistics:\n", df.describe().round(2))
    print("\nCorrelation with Sales:\n", df.corr()["Sales"].sort_values(ascending=False).round(3))

    plt.figure(figsize=(7, 6))
    sns.heatmap(df.corr(), annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title("Correlation between advertising spend and sales")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.svg")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, channel in zip(axes, ["TV", "Radio", "Newspaper"]):
        sns.regplot(data=df, x=channel, y="Sales", ax=ax, scatter_kws={"s": 25})
        ax.set_title(f"{channel} spend vs Sales")
    fig.suptitle("Advertising spend vs sales by channel")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "spend_vs_sales.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "spend_vs_sales.svg")
    plt.close()


def main() -> None:
    df = load_data()
    explore(df)

    X = df[["TV", "Radio", "Newspaper"]]
    y = df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"\nTraining rows: {len(X_train)} | Test rows: {len(X_test)}")

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    cv_results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        cv_results[name] = round(float(scores.mean()), 4)
        print(f"{name:22s} CV R2: {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_results, key=cv_results.get)
    best_model = models[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    print(f"\nBest model: {best_name}")
    print(f"Test R2: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}")

    # Interpretable channel effects from a plain linear model fitted on all data.
    linear = LinearRegression().fit(X, y)
    coefficients = {
        channel: round(float(coef), 4)
        for channel, coef in zip(X.columns, linear.coef_)
    }
    print("\nLinear model coefficients (extra sales per extra $1k spend):")
    for channel, coef in coefficients.items():
        print(f"  {channel:10s} {coef:+.4f}")
    print(f"  Intercept  {linear.intercept_:.4f}")

    # Actual vs predicted chart.
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, s=55, alpha=0.8)
    limits = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(limits, limits, "r--", label="Perfect prediction")
    plt.xlabel("Actual sales (thousands of units)")
    plt.ylabel("Predicted sales (thousands of units)")
    plt.title(f"Actual vs predicted sales - {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.svg")
    plt.close()

    # What-if example: a planned campaign.
    example = pd.DataFrame(
        [{"TV": 150.0, "Radio": 25.0, "Newspaper": 20.0}]
    )
    example_prediction = float(best_model.predict(example)[0])
    print(
        "\nExample forecast: TV=150, Radio=25, Newspaper=20 ($ thousands)"
        f" -> predicted sales {example_prediction:.2f} thousand units"
    )

    predictions = X_test.copy()
    predictions["actual_sales"] = y_test.values
    predictions["predicted_sales"] = np.round(y_pred, 3)
    predictions["error"] = predictions["actual_sales"] - predictions["predicted_sales"]
    predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    summary = {
        "task": "Sales Prediction using Python",
        "dataset_rows": int(len(df)),
        "features": list(X.columns),
        "target": "Sales (thousands of units)",
        "correlation_with_sales": {
            k: round(float(v), 4) for k, v in df.corr()["Sales"].items()
        },
        "cross_validation_r2": cv_results,
        "best_model": best_name,
        "test_r2": round(float(r2), 4),
        "test_mae": round(float(mae), 4),
        "test_rmse": round(float(rmse), 4),
        "linear_coefficients_per_1000_dollars": coefficients,
        "example_forecast_tv150_radio25_newspaper20": round(example_prediction, 3),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))

    # Build a website-style output page and open it in the browser.
    import webbrowser
    charts = "".join(
        f'<figure><img src="{p.name}" alt="{p.stem}"><figcaption>{p.stem.replace("_", " ").title()}</figcaption></figure>'
        for p in sorted(OUTPUT_DIR.glob("*.png"))
    )
    rows = "".join(
        f"<tr><td>{k.replace('_', ' ').title()}</td><td>{v}</td></tr>"
        for k, v in summary.items() if not isinstance(v, (dict, list))
    )
    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
    <title>{summary['task']}</title>
    <style>body{{font-family:-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7fb;color:#1c1e26}}
    header{{background:linear-gradient(135deg,#4f46e5,#9333ea);color:#fff;padding:36px 24px}}
    main{{max-width:1000px;margin:auto;padding:24px}} .card{{background:#fff;border-radius:16px;padding:20px;margin-bottom:20px;box-shadow:0 2px 12px rgba(0,0,0,.06)}}
    table{{width:100%;border-collapse:collapse}} td{{padding:8px;border-bottom:1px solid #eee}}
    figure{{margin:0 0 20px}} img{{width:100%;border-radius:12px}} figcaption{{text-align:center;color:#666;margin-top:6px}}</style></head>
    <body><header><h1>{summary['task']}</h1><p>CodeAlpha Data Science Internship · Ruthika Jagan</p></header>
    <main><section class='card'><h2>Results</h2><table>{rows}</table></section>
    <section class='card'><h2>Charts</h2>{charts}</section></main></body></html>"""
    dashboard = OUTPUT_DIR / "dashboard.html"
    dashboard.write_text(html)
    print(f"\nOpening website output: {dashboard}")
    webbrowser.open(dashboard.resolve().as_uri())


if __name__ == "__main__":
    main()
