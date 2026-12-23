
# Canadian Unemployment Analysis (2015–2025)

An end-to-end business intelligence project analyzing Canadian 
unemployment trends, provincial differences, inflation, and interest 
rates using Python, machine learning, and an interactive dashboard.

## Dashboard Preview

![Canada Economic Insights Dashboard](DashBoard/dashboard-preview.png)

## Project Objectives

- Analyze Canadian unemployment trends from 2015 to 2025.
- Compare unemployment rates across provinces.
- Examine the impact of COVID-19 on unemployment.
- Explore relationships between economic indicators.
- Compare machine learning models for unemployment prediction.

## Technology Stack

- Python
- Pandas and NumPy
- Plotly
- Streamlit
- Scikit-learn
- Jupyter Notebook
- CSS
- Git and GitHub

## Data Sources

- Statistics Canada – Labour Force Survey
- Statistics Canada – Consumer Price Index (CPI)
- Bank of Canada – Interest Rates

## Project Workflow

1. Data collection
2. Data cleaning and transformation
3. Exploratory data analysis
4. Economic trend and correlation analysis
5. Machine learning model development
6. Interactive dashboard development

## Dashboard Features

- Interactive year range and province filters
- Dynamic KPI cards
- Provincial unemployment comparisons
- COVID-19 impact analysis
- Inflation and interest rate analysis
- Linear Regression and Random Forest model comparison
- Downloadable CSV data

## Key Findings

- Canada's unemployment rate was 6.80% in December 2025.
- Annual unemployment peaked at 9.74% in 2020.
- Annual unemployment declined to 5.25% in 2022.
- Unemployment rates vary significantly across provinces.

## Machine Learning Model Performance

| Model | MAE | RMSE |
|---|---:|---:|
| Linear Regression | 0.129 | 0.157 |
| Random Forest | 0.241 | 0.316 |

Linear Regression achieved lower prediction errors on the 
selected historical test dataset.

## Run the Dashboard

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit run DashBoard/app.py
```

## Project Limitations

- The analysis covers historical data from 2015 to 2025.
- Inflation and interest rate indicators are national-level data.
- Correlation does not imply causation.
- Predictions are estimates, not official economic forecasts.
- Processed datasets are included in the repository. Original raw 
  datasets must be downloaded separately to reproduce data cleaning.

## Future Improvements

- Deploy the dashboard online.
- Automate data collection and updates.
- Add additional economic indicators.
- Explore advanced time-series forecasting models.
