"""Data loading, filtering, aggregations, and model evaluation."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = Path(__file__).resolve().parent.parent / "Data" / "processed"
ALL = "All Provinces"
START_YEAR, END_YEAR = 2015, 2025
OVERVIEW_PROVINCES = [
    "Newfoundland and Labrador", "Prince Edward Island", "Ontario", "Manitoba"
]


def load_data():
    national = pd.read_csv(DATA / "canadian_economic_data_simple.csv", parse_dates=["Date"])
    provincial = pd.read_csv(DATA / "unemployment_simple.csv", parse_dates=["Date"])
    provincial["Province"] = provincial["Province"].str.strip()
    provincial = provincial[provincial["Province"].ne("Canada")].copy()
    for frame in (national, provincial):
        frame["Year"] = frame["Date"].dt.year
    return national.sort_values("Date"), provincial.sort_values(["Date", "Province"])


def annual_rates(frame):
    return frame.groupby("Year", as_index=False)["Unemployment_Rate"].mean()


def filtered_data(national, provincial, years, province):
    start, end = years
    n = national[national["Year"].between(start, end)].copy()
    p = provincial[provincial["Year"].between(start, end)].copy()
    selected = n if province == ALL else p[p["Province"].eq(province)]
    return n, p, selected


def province_ranking(frame):
    return (frame.groupby("Province", as_index=False)["Unemployment_Rate"].mean()
            .sort_values("Unemployment_Rate", ascending=False, ignore_index=True))


def train_models(national):
    """Reproduce the original notebook's lag-one, chronological 80/20 split."""
    data = national[["Date", "Unemployment_Rate"]].sort_values("Date").copy()
    data["Previous_Month_Rate"] = data["Unemployment_Rate"].shift(1)
    data = data.dropna()
    split = int(len(data) * 0.8)
    X = data[["Previous_Month_Rate"]]
    y = data["Unemployment_Rate"]
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
    }
    result = pd.DataFrame({"Date": data["Date"].iloc[split:].to_numpy(),
                           "Actual": y_test.to_numpy()})
    scores = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        result[name] = predicted
        scores.append({"Model": name,
                       "MAE": mean_absolute_error(y_test, predicted),
                       "RMSE": np.sqrt(mean_squared_error(y_test, predicted))})
    forecast_input = pd.DataFrame({"Previous_Month_Rate": [national["Unemployment_Rate"].iloc[-1]]})
    forecast = float(models["Linear Regression"].predict(forecast_input)[0])
    return pd.DataFrame(scores), result, forecast


def export_csv(national, provincial, province):
    if province == ALL:
        # Join the two levels by stacking. National-only indicators remain blank on regional rows.
        data = pd.concat([national.assign(Province="Canada"), provincial], ignore_index=True)
        columns = ["Date", "Province", "Unemployment_Rate", "CPI", "Inflation_Rate", "Interest_Rate"]
        data = data[columns]
    else:
        data = provincial.loc[provincial["Province"].eq(province),
                              ["Date", "Province", "Unemployment_Rate"]]
    return data.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
