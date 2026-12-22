# Task 4: Sales Prediction using Python

**CodeAlpha Data Science Internship**

## Objective
Predict product sales from advertising spend on TV, Radio, and Newspaper, analyse how each channel affects sales, and give actionable marketing insights.

## Dataset
- File: `data/Advertising.csv` — the exact Kaggle dataset linked in the CodeAlpha task document: https://www.kaggle.com/datasets/bumba5341/advertisingcsv
- 200 markets; advertising budgets in thousands of dollars, sales in thousands of units
- Columns: `TV`, `Radio`, `Newspaper`, `Sales` (the unnamed index column in the file is dropped during cleaning)
- No missing values

## Approach
1. **Cleaning:** dropped the index column, standardised column names, checked for missing values and duplicates.
2. **Exploration:** correlation heatmap and spend-vs-sales plots for each channel. TV spend correlated most strongly with sales (0.782), followed by Radio (0.576); Newspaper was weakest (0.228).
3. **Model comparison:** Linear Regression, Ridge Regression, Random Forest, and Gradient Boosting, compared with 5-fold cross-validation on 160 training rows.
4. **Evaluation:** R², MAE, and RMSE on 40 held-out test rows.
5. **Interpretation:** fitted a plain linear model on all data to estimate each channel's marginal effect, and produced an example forecast for a planned campaign.

## Results
- Best model by cross-validation: **Random Forest** (CV R² = 0.9701)
- **Test R² = 0.9826** — the model explains about 98% of sales variation
- **MAE = 0.61** and **RMSE = 0.74** thousand units on test markets
- Linear-model channel effects (extra sales, in thousands of units, per extra $1,000 spent, holding other channels fixed):
  - Radio: **+0.189** — strongest return per dollar
  - TV: **+0.046**
  - Newspaper: **−0.001** — effectively no effect once TV and Radio are accounted for
- Example forecast: TV $150k + Radio $25k + Newspaper $20k → predicted sales of **15.18 thousand units**

## Marketing insights
- Prioritise Radio for efficiency: it gives roughly four times the sales lift per dollar of TV in the linear model.
- TV still matters at scale because budgets and reach are larger, and tree models capture its interaction with Radio.
- Newspaper spend shows no measurable return in this data; shifting that budget to Radio/TV is the first experiment to run.

## Files
- `sales_prediction.py` — complete, runnable code
- `data/Advertising.csv` — dataset (as downloaded from Kaggle)
- `outputs/correlation_heatmap.svg` (also saved as `.png` when the code is run), `outputs/spend_vs_sales.svg` (also saved as `.png` when the code is run), `outputs/actual_vs_predicted.svg` (also saved as `.png` when the code is run) — charts
- `outputs/metrics.json`, `outputs/test_predictions.csv` — results

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python sales_prediction.py
```

## Key learnings
- Correlation alone can mislead: Newspaper looks positive alone but adds nothing once TV and Radio are in the model.
- Tree models (Random Forest, Gradient Boosting) beat linear models here because the TV–Radio interaction is non-linear.
- A simple linear model is still valuable for explaining *how much* each channel contributes, even when a tree model predicts best.
