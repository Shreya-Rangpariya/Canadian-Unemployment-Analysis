# Canadian Unemployment Rate and Economic Factors Analysis

**Python · Business Intelligence · Economic Analytics · Machine Learning**

An independent student portfolio project by Shreya Rangpariya, Business Intelligence Systems Infrastructure, Algonquin College. This project examines Canadian labour market trends and relationships with inflation and interest rates from January 2015 to December 2025 using public economic data.

## Interactive dashboard

[View dashboard source / HTML](DashBoard/index.html). To interact locally, download the HTML and open it in a browser. The dashboard is self-contained and requires no Python server. A public GitHub Pages link can be added after deployment.

Five pages cover Overview, Provincial Analysis, Economic Factors, Machine Learning and Data Explorer. Features include region and year filters, clickable provincial charts, KPI cards, correlation analysis and CSV export. Inflation and interest rates are national indicators; model evaluation uses the full national historical dataset regardless of dashboard filters.

## Data sources

| Dataset | Provider | Reference |
|---|---|---|
| Monthly unemployment | Statistics Canada | [14-10-0287-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1410028701) |
| Consumer Price Index | Statistics Canada | [18-10-0004-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000401) |
| Overnight interest rate | Bank of Canada | [V39079](https://www.bankofcanada.ca/valet/observations/V39079) |

The supplied processed datasets contain 132 national monthly observations and 1,452 unemployment observations across Canada and ten provinces. All four processed CSV files have no missing values. Raw source files are excluded from this repository; consult provider terms and attribution requirements before redistribution.

## Methodology

1. Load, filter and standardize source CSV files; check missing values and duplicates.
2. Integrate national economic indicators by date and save cleaned datasets.
3. Explore annual and monthly trends, provincial differences, pandemic-period changes and Pearson correlations.
4. Train Linear Regression and Random Forest models using the previous month's unemployment rate as the predictor; compare with a persistence baseline using a chronological 80/20 split after lag creation.
5. Generate a standalone interactive dashboard with Python, Plotly, HTML, CSS and JavaScript.

## Key findings

- National annual average unemployment increased from 5.68% in 2019 to 9.74% in 2020, fell to 5.25% in 2022 and rose to 6.86% in 2025.
- Annual average inflation reached 6.80% in 2022 and declined to 2.07% in 2025.
- Unemployment had Pearson correlations of -0.56 with inflation and -0.44 with interest rates. These are associations, not causal evidence.

## Model evaluation

| Model | MAE (percentage points) | RMSE (percentage points) |
|---|---:|---:|
| Persistence baseline | 0.137 | 0.169 |
| Linear Regression | **0.129** | **0.157** |
| Random Forest | 0.241 | 0.316 |

Linear Regression had the lowest test errors. These results describe historical one-step-ahead evaluation using observed previous-month rates, not a live or multi-month forecast. Inflation and interest rates are explored in EDA but are not predictors in these models.

## Repository structure

```text
Data/processed/       Cleaned CSV datasets
Notebooks/            Original cleaning, EDA and modeling notebooks
DashBoard/
  build_dashboard.py  Dashboard generator
  index.html          Standalone interactive dashboard
requirements.txt      Python dependencies
.gitignore            Excluded local and raw files
```

## Run locally

From the repository root, using an approved Python environment:

```bash
python -m pip install -r requirements.txt
python DashBoard/build_dashboard.py
```

Open `DashBoard/index.html` in your browser. To explore notebooks, launch Jupyter from the `Notebooks` directory so relative paths resolve. The cleaning notebook requires the original raw files in `Data/raw/`; the analysis and dashboard use the supplied processed files. The notebooks are retained as submitted and have not been fully rerun in this package.

## Skills demonstrated

Data cleaning and integration, exploratory data analysis, economic indicator analysis, data visualization, KPI reporting, regression modeling, chronological validation and interactive dashboard development.

## Limitations

Historical data ends in December 2025. The project covers ten provinces, not territories. Correlations do not establish causation, and model results are limited to the chosen historical split and lag feature. This is a student research portfolio, not an official government publication.

**Author:** Shreya Rangpariya
