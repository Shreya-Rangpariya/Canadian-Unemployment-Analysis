
# Canadian Unemployment Rate and Economic Factors Analysis

**Python · Business Intelligence · Economic Analytics · Machine Learning**

An independent data analytics portfolio project developed by Shreya Rangpariya, a Business Intelligence Systems Infrastructure student at Algonquin College.

This project examines Canadian labour market trends, provincial unemployment patterns, inflation, and interest rates from January 2015 to December 2025 using publicly available economic data from Statistics Canada and the Bank of Canada.

---

## Live Interactive Dashboard

[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Now-0284C7?style=for-the-badge)](https://shreya-rangpariya.github.io/Canadian-Unemployment-Analysis/DashBoard/index.html)

Explore Canadian economic trends through an interactive business intelligence dashboard.

The dashboard is publicly accessible through GitHub Pages. No installation, Python server, or additional software is required.

### Dashboard Features

- Interactive KPI cards
- Dynamic province and year filters
- National and provincial unemployment trends
- Provincial unemployment rankings
- Provincial unemployment heatmap
- Inflation and interest rate analysis
- Economic correlation analysis
- Machine learning model comparison
- Actual vs predicted unemployment visualization
- Interactive data explorer
- CSV data export
- Responsive dashboard design

### Dashboard Pages

| Page | Description |
|---|---|
| Overview | Key economic indicators and historical unemployment trends |
| Provincial Analysis | Provincial comparisons and unemployment patterns |
| Economic Factors | Inflation, interest rates, and correlation analysis |
| Machine Learning | Model predictions and performance evaluation |
| Data Explorer | Interactive access to processed economic datasets |

Inflation and interest rates are national indicators. Machine learning evaluation uses the full national historical dataset regardless of dashboard filters.

[View Dashboard Source Code](DashBoard/build_dashboard.py)

---

## Technologies Used

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![GitHub Pages](https://img.shields.io/badge/GitHub_Pages-222222?style=flat-square&logo=github&logoColor=white)

---

## Project Objectives

- Analyze historical unemployment trends across Canada.
- Compare unemployment rates across Canadian provinces.
- Examine relationships between unemployment, inflation, and interest rates.
- Identify significant economic changes and labour market patterns.
- Evaluate machine learning models for one-step-ahead unemployment prediction.
- Transform economic data into meaningful and accessible business intelligence insights.
- Develop an interactive dashboard for data exploration and reporting.

---

## Data Sources

This project uses publicly available Canadian economic datasets.

| Dataset | Provider | Reference |
|---|---|---|
| Monthly Unemployment | Statistics Canada | [14-10-0287-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1410028701) |
| Consumer Price Index | Statistics Canada | [18-10-0004-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000401) |
| Overnight Interest Rate | Bank of Canada | [V39079](https://www.bankofcanada.ca/valet/observations/V39079) |

### Dataset Summary

| Attribute | Details |
|---|---|
| Historical Period | January 2015 – December 2025 |
| Years Covered | 11 |
| National Monthly Observations | 132 |
| Regional Unemployment Observations | 1,452 |
| Geographic Coverage | Canada and 10 provinces |
| Processed CSV Files | 4 |
| Missing Values in Processed Data | 0 |

Raw source datasets are excluded from this repository. Refer to the original data providers for source files, licensing, and attribution requirements.

---

## Project Methodology

### 1. Data Collection

Collected publicly available economic datasets from Statistics Canada and the Bank of Canada.

The selected economic indicators include:

- Unemployment rate
- Inflation rate
- Overnight interest rate

### 2. Data Cleaning and Transformation

- Filtered datasets to the selected historical period.
- Standardized column names and date formats.
- Checked missing values and duplicate records.
- Organized national and provincial unemployment data.
- Integrated national economic indicators using monthly dates.
- Exported cleaned datasets into CSV files.

### 3. Exploratory Data Analysis

Performed exploratory analysis to understand economic trends and relationships.

The analysis includes:

- Monthly unemployment trends
- Annual average unemployment rates
- Provincial unemployment comparisons
- Pandemic-period labour market changes
- Inflation and interest rate trends
- Pearson correlation analysis

### 4. Machine Learning

Developed and evaluated regression models using historical national unemployment data.

Models:

- Persistence Baseline
- Linear Regression
- Random Forest Regressor

The previous month's unemployment rate was used as the predictor.

A chronological 80/20 training and testing split was applied after creating the lag feature to preserve the time-series order.

### 5. Interactive Dashboard Development

Developed a standalone dashboard using:

- Python for data processing and model evaluation
- Plotly for interactive visualizations
- HTML for dashboard structure
- CSS for responsive design and styling
- JavaScript for dynamic filters and user interactions

The dashboard is deployed publicly using GitHub Pages.

---

## Key Findings

### Canadian Unemployment Trends

| Year | Average Unemployment Rate |
|---|---:|
| 2019 | 5.68% |
| 2020 | 9.74% |
| 2022 | 5.25% |
| 2025 | 6.86% |

- Canadian unemployment increased significantly in 2020 during the COVID-19 pandemic.
- The labour market experienced a recovery, with annual average unemployment declining to 5.25% in 2022.
- Unemployment increased again after 2022, reaching an annual average of 6.86% in 2025.

### Inflation Trends

- Annual average inflation reached 6.80% in 2022.
- Annual average inflation declined to 2.07% in 2025.

### Economic Correlation Analysis

| Economic Indicators | Pearson Correlation |
|---|---:|
| Unemployment and Inflation | -0.56 |
| Unemployment and Interest Rates | -0.44 |

The results indicate negative historical associations between unemployment and the selected economic indicators.

Correlation does not establish causation.

---

## Machine Learning Model Evaluation

The models were evaluated using the following performance metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

Lower values indicate better predictive performance.

| Model | MAE | RMSE |
|---|---:|---:|
| Persistence Baseline | 0.137 | 0.169 |
| Linear Regression | **0.129** | **0.157** |
| Random Forest | 0.241 | 0.316 |

Both error metrics are measured in percentage points.

### Best Performing Model

**Linear Regression** achieved the lowest MAE and RMSE on the historical test dataset.

The results represent historical one-step-ahead evaluation using observed previous-month unemployment rates.

They do not represent a live or multi-month economic forecast.

Inflation and interest rates were analyzed during exploratory data analysis but were not used as predictors in these models.

---

## Repository Structure

```text
Canadian-Unemployment-Analysis/
│
├── Data/
│   └── processed/
│       ├── canadian_economic_data_simple.csv
│       ├── inflation_simple.csv
│       ├── interest_rates_simple.csv
│       └── unemployment_simple.csv
│
├── Notebooks/
│   ├── Data Cleaning Notebook
│   ├── Exploratory Data Analysis Notebook
│   └── Machine Learning Notebook
│
├── DashBoard/
│   ├── build_dashboard.py
│   └── index.html
│
├── requirements.txt
├── .gitignore
└── README.md
```

The notebook names above describe their purpose. The original notebook filenames are preserved in the repository.

---

## Installation and Local Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Shreya-Rangpariya/Canadian-Unemployment-Analysis.git
```

### Step 2: Open the Project Folder

```bash
cd Canadian-Unemployment-Analysis
```

### Step 3: Install Dependencies

Using an approved Python environment:

```bash
python -m pip install -r requirements.txt
```

### Step 4: Generate the Dashboard

```bash
python DashBoard/build_dashboard.py
```

### Step 5: Open the Dashboard

Open the following file in your web browser:

```text
DashBoard/index.html
```

The generated HTML dashboard is self-contained and does not require a Python server.

Alternatively, access the publicly deployed dashboard:

[Launch Live Dashboard](https://shreya-rangpariya.github.io/Canadian-Unemployment-Analysis/DashBoard/index.html)

### Jupyter Notebooks

Launch Jupyter Notebook from the `Notebooks` directory so relative dataset paths resolve correctly.

The data cleaning notebook requires the original raw datasets in `Data/raw/`.

The analysis and dashboard use the supplied processed datasets.

The original notebooks are preserved as submitted and have not been fully rerun in this portfolio package.

---

## Skills Demonstrated

### Data Analytics

- Data cleaning and preprocessing
- Data transformation
- Dataset integration
- Exploratory data analysis
- Statistical analysis
- Economic trend analysis
- Correlation analysis

### Business Intelligence

- Interactive dashboard development
- KPI reporting
- Data visualization
- Dynamic filtering
- Data storytelling
- Analytical reporting
- Data-driven decision support

### Machine Learning

- Feature engineering
- Lag feature creation
- Linear Regression
- Random Forest Regression
- Baseline model comparison
- Chronological model validation
- Model performance evaluation

### Technical Development

- Python programming
- Pandas and NumPy
- Scikit-learn
- Plotly
- HTML, CSS, and JavaScript
- Git version control
- GitHub Pages deployment

---

## Business Value

This project demonstrates how publicly available economic data can be transformed into accessible and meaningful insights.

Potential applications include:

- Labour market research
- Economic trend monitoring
- Public-sector analytics
- Business intelligence reporting
- Regional economic comparisons
- Evidence-based decision support

---

## Project Limitations

- Historical data ends in December 2025.
- Geographic coverage includes ten provinces but excludes Canadian territories.
- Inflation and interest rates are national indicators.
- Correlation analysis does not establish causal relationships.
- Machine learning results depend on the selected lag feature and historical training/testing split.
- Model evaluation does not represent a live economic forecast.

This project is an independent student research and professional portfolio project, not an official government publication.

---

## Future Enhancements

- Incorporate additional economic indicators.
- Explore employment and labour force participation rates.
- Add additional time-series forecasting models.
- Implement automated economic data updates.
- Explore province-specific economic indicators.
- Expand model evaluation using time-series cross-validation.

---

## Author

**Shreya Rangpariya**

Business Intelligence Systems Infrastructure  
Algonquin College | Ottawa, Ontario, Canada

Areas of Interest:

- Data Analytics
- Business Intelligence
- Machine Learning
- Public-Sector Analytics
- Data Visualization

[GitHub Profile](https://github.com/Shreya-Rangpariya)

---

## Acknowledgements

- Statistics Canada
- Bank of Canada
- Algonquin College

This project was developed for educational, analytical, and professional portfolio purposes.

---

**Turning Canadian economic data into meaningful insights through analytics, machine learning, and business intelligence.**
