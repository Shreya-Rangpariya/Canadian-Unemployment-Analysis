
# ============================================================
# CANADIAN UNEMPLOYMENT RATE AND ECONOMIC FACTORS ANALYSIS
# Developed by Shreya Rangpariya
# ============================================================

from pathlib import Path
import json
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from plotly.offline import get_plotlyjs


# ============================================================
# 1. PROJECT PATHS
# ============================================================

DASHBOARD_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    DASHBOARD_DIR.parent
    if DASHBOARD_DIR.name.lower() == "dashboard"
    else DASHBOARD_DIR
)

DATA_DIR = PROJECT_DIR / "Data" / "processed"

OUTPUT_FILE = DASHBOARD_DIR / "index.html"

print("Project folder:", PROJECT_DIR)
print("Data folder:", DATA_DIR)


# ============================================================
# 2. LOAD DATA
# ============================================================

national_file = DATA_DIR / "canadian_economic_data_simple.csv"
provincial_file = DATA_DIR / "unemployment_simple.csv"

for file in [national_file, provincial_file]:
    if not file.exists():
        raise FileNotFoundError(f"Dataset not found: {file}")

national = pd.read_csv(national_file)
provincial = pd.read_csv(provincial_file)

national["Date"] = pd.to_datetime(national["Date"])
provincial["Date"] = pd.to_datetime(provincial["Date"])

national = national.sort_values("Date")
provincial = provincial.sort_values("Date")

national["Date"] = national["Date"].dt.strftime("%Y-%m-%d")
provincial["Date"] = provincial["Date"].dt.strftime("%Y-%m-%d")

print("National records:", len(national))
print("Provincial records:", len(provincial))


# ============================================================
# 3. MACHINE LEARNING
# ============================================================

ml_data = national.copy()

ml_data["Lag_Unemployment"] = (
    ml_data["Unemployment_Rate"].shift(1)
)

ml_data = ml_data.dropna()

X = ml_data[["Lag_Unemployment"]]
y = ml_data["Unemployment_Rate"]

split = int(len(ml_data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

models = {
    "Persistence baseline": None,
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

model_results = []

for name, model in models.items():

    if model is None:
        predictions = X_test["Lag_Unemployment"].to_numpy()

    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    model_results.append({
        "name": name,
        "mae": float(mae),
        "rmse": float(rmse),
        "predictions": predictions.tolist()
    })

    print(
        name,
        "MAE:", round(mae, 3),
        "RMSE:", round(rmse, 3)
    )


# ============================================================
# 4. PREPARE DASHBOARD DATA
# ============================================================

dashboard_data = {
    "national": national.to_dict("records"),
    "provincial": provincial.to_dict("records"),
    "models": model_results,
    "test_dates": ml_data["Date"].iloc[split:].tolist(),
    "actual": y_test.tolist()
}

data_json = json.dumps(dashboard_data, allow_nan=False)


# ============================================================
# 5. HTML, CSS AND JAVASCRIPT DASHBOARD
# ============================================================

html = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>Canada | Economic Analytics</title>

<style>

/* =========================================================
   DASHBOARD COLOUR THEME
   ========================================================= */

:root {

    --background: #07111E;
    --sidebar: #0B1728;
    --card: #102338;

    --blue: #38BDF8;
    --cyan: #22D3EE;
    --violet: #818CF8;

    --text: #F1F5F9;
    --muted: #94A3B8;

    --border: rgba(148, 163, 184, 0.16);

}

* {
    box-sizing: border-box;
}

body {

    margin: 0;

    font-family: "Segoe UI", Arial, sans-serif;

    background:
        radial-gradient(
            ellipse at 85% 5%,
            rgba(34, 211, 238, 0.12),
            transparent 45%
        ),
        radial-gradient(
            ellipse at 35% 80%,
            rgba(129, 140, 248, 0.12),
            transparent 50%
        ),
        var(--background);

    color: var(--text);

    min-height: 100vh;

}


/* =========================================================
   SIDEBAR
   ========================================================= */

.sidebar {

    position: fixed;

    top: 0;
    bottom: 0;
    left: 0;

    width: 240px;

    padding: 28px 18px;

    background: rgba(11, 23, 40, 0.96);

    border-right: 1px solid var(--border);

    display: flex;
    flex-direction: column;

    z-index: 100;

}

.brand {

    display: flex;
    align-items: center;
    gap: 12px;

    margin-bottom: 48px;

}

.logo {

    font-size: 34px;

    color: var(--cyan);

    text-shadow: 0 0 24px var(--cyan);

}

.brand-title {

    font-size: 20px;
    font-weight: 750;

    letter-spacing: 3px;

}

.brand-subtitle {

    color: var(--muted);

    font-size: 10px;

    letter-spacing: 1.5px;

    margin-top: 5px;

}

.nav-button {

    width: 100%;

    padding: 15px 14px;

    margin-bottom: 8px;

    border: none;

    border-radius: 10px;

    background: transparent;

    color: var(--muted);

    text-align: left;

    font-size: 14px;

    cursor: pointer;

    transition: 0.25s;

}

.nav-button:hover,
.nav-button.active {

    background: linear-gradient(
        90deg,
        rgba(56, 189, 248, 0.20),
        rgba(129, 140, 248, 0.10)
    );

    color: var(--blue);

    box-shadow: inset 3px 0 var(--blue);

}

.profile {

    margin-top: auto;

    padding-top: 22px;

    border-top: 1px solid var(--border);

    display: flex;
    align-items: center;
    gap: 12px;

}

.avatar {

    width: 42px;
    height: 42px;

    display: grid;
    place-items: center;

    border-radius: 50%;

    background: linear-gradient(
        135deg,
        #164E63,
        #312E81
    );

    color: var(--cyan);

    font-weight: bold;

}

.profile-name {
    font-size: 13px;
    font-weight: 600;
}

.profile-role {

    font-size: 11px;

    color: var(--muted);

    margin-top: 5px;

}


/* =========================================================
   MAIN CONTENT
   ========================================================= */

.main {

    margin-left: 240px;

    padding: 28px 32px;

}

.topbar {

    display: flex;

    justify-content: space-between;

    align-items: center;

    padding-bottom: 20px;

    border-bottom: 1px solid var(--border);

    font-size: 11px;

    color: var(--muted);

    letter-spacing: 1.5px;

}

.status {
    color: var(--cyan);
}

.hero {
    margin: 30px 0;
}

.eyebrow {

    color: var(--cyan);

    font-size: 11px;

    letter-spacing: 2px;

    font-weight: 600;

}

h1 {

    font-size: clamp(28px, 3vw, 42px);

    line-height: 1.2;

    max-width: 1000px;

    margin: 12px 0;

    background: linear-gradient(
        90deg,
        #FFFFFF,
        #7DD3FC,
        #A5B4FC
    );

    -webkit-background-clip: text;

    background-clip: text;

    color: transparent;

}

.description {

    color: var(--muted);

    line-height: 1.7;

    font-size: 14px;

}


/* =========================================================
   FILTERS
   ========================================================= */

.filters {

    display: flex;

    flex-wrap: wrap;

    align-items: end;

    gap: 12px;

    margin-bottom: 22px;

}

.filter-group {

    display: flex;

    flex-direction: column;

    gap: 8px;

}

label {

    font-size: 11px;

    color: var(--muted);

    letter-spacing: 0.5px;

}

select,
.action-button {

    background: #102338;

    color: var(--text);

    border: 1px solid var(--border);

    padding: 11px 15px;

    border-radius: 9px;

    font-size: 13px;

    outline: none;

}

select:focus,
.action-button:focus-visible {

    outline: 2px solid var(--blue);

}

.action-button {

    cursor: pointer;

    transition: 0.2s;

}

.action-button:hover {

    border-color: var(--cyan);

    color: var(--cyan);

}

.export-button {

    background: linear-gradient(
        135deg,
        #0369A1,
        #4338CA
    );

}


/* =========================================================
   GLASS CARDS
   ========================================================= */

.grid {

    display: grid;

    grid-template-columns: repeat(12, minmax(0, 1fr));

    gap: 18px;

}

.card {

    background: linear-gradient(
        145deg,
        rgba(30, 58, 90, 0.60),
        rgba(10, 25, 43, 0.90)
    );

    border: 1px solid var(--border);

    border-radius: 16px;

    padding: 20px;

    box-shadow:
        0 10px 35px rgba(0, 0, 0, 0.20),
        inset 0 1px rgba(255, 255, 255, 0.05);

    min-width: 0;

    transition: 0.25s;

}

.card:hover {

    border-color: rgba(56, 189, 248, 0.40);

    box-shadow: 0 8px 30px rgba(56, 189, 248, 0.07);

}

.metric {

    grid-column: span 3;

    padding-bottom: 6px;

}

.metric-label {

    font-size: 12px;

    color: var(--muted);

}

.metric-value {

    font-size: 34px;

    font-weight: 700;

    margin: 12px 0 8px;

}

.metric-detail {

    color: var(--cyan);

    font-size: 11px;

}

.metric-icon {

    float: right;

    color: var(--blue);

    font-size: 20px;

}

.sparkline {
    height: 65px;
}

.half {
    grid-column: span 6;
}

.wide {
    grid-column: span 8;
}

.narrow {
    grid-column: span 4;
}

.full {
    grid-column: span 12;
}

.card-title {

    font-size: 16px;

    font-weight: 600;

    margin: 0 0 7px;

}

.card-subtitle {

    color: var(--muted);

    font-size: 12px;

    margin-bottom: 12px;

    line-height: 1.5;

}

.chart {
    height: 320px;
}

.chart-tall {
    height: 420px;
}

.insight {

    margin-bottom: 20px;

    background: rgba(34, 211, 238, 0.06);

    border-left: 3px solid var(--cyan);

    border-radius: 8px;

    padding: 16px;

    color: #BAE6FD;

    font-size: 13px;

    line-height: 1.7;

}


/* =========================================================
   PAGES AND TABLES
   ========================================================= */

.page {
    display: none;
}

.page.active {
    display: block;
}

.table-wrapper {

    overflow: auto;

    max-height: 500px;

}

table {

    border-collapse: collapse;

    width: 100%;

    font-size: 13px;

}

th {

    color: var(--cyan);

    background: #102338;

    position: sticky;

    top: 0;

}

td,
th {

    padding: 14px 12px;

    text-align: left;

    border-bottom: 1px solid var(--border);

}

tr:hover td {

    background: rgba(56, 189, 248, 0.04);

}

a {
    color: var(--blue);
}

footer {

    margin-top: 30px;

    padding: 22px 0;

    border-top: 1px solid var(--border);

    color: var(--muted);

    font-size: 11px;

    line-height: 1.9;

}


/* =========================================================
   RESPONSIVE DESIGN
   ========================================================= */

@media (max-width: 1200px) {

    .sidebar {
        width: 200px;
    }

    .main {
        margin-left: 200px;
        padding: 22px;
    }

    .wide,
    .narrow {
        grid-column: span 12;
    }

}

@media (max-width: 850px) {

    .sidebar {

        position: relative;

        width: 100%;

        padding: 15px;

    }

    .brand {
        margin-bottom: 15px;
    }

    .navigation {

        display: flex;

        overflow-x: auto;

        gap: 8px;

    }

    .nav-button {
        white-space: nowrap;
    }

    .profile {
        display: none;
    }

    .main {
        margin-left: 0;
    }

    .metric {
        grid-column: span 6;
    }

    .half {
        grid-column: span 12;
    }

}

@media (max-width: 480px) {

    .metric {
        grid-column: span 12;
    }

    .main {
        padding: 15px;
    }

    .topbar {
        font-size: 9px;
    }

}

</style>

</head>

<body>


<!-- =====================================================
     SIDEBAR
     ===================================================== -->

<aside class="sidebar">

    <div class="brand">

        <div class="logo">◈</div>

        <div>

            <div class="brand-title">CANADA</div>

            <div class="brand-subtitle">
                ECONOMIC ANALYTICS
            </div>

        </div>

    </div>

    <nav class="navigation">

        <button class="nav-button active"
                data-page="overview">
            ▦ &nbsp; Overview
        </button>

        <button class="nav-button"
                data-page="regional">
            ◉ &nbsp; Provincial Analysis
        </button>

        <button class="nav-button"
                data-page="economic">
            ↗ &nbsp; Economic Factors
        </button>

        <button class="nav-button"
                data-page="machine">
            ◈ &nbsp; Machine Learning
        </button>

        <button class="nav-button"
                data-page="explorer">
            ▤ &nbsp; Data Explorer
        </button>

    </nav>

    <div class="profile">

        <div class="avatar">SR</div>

        <div>

            <div class="profile-name">
                Shreya Rangpariya
            </div>

            <div class="profile-role">
                Data Analytics & BI
            </div>

        </div>

    </div>

</aside>


<!-- =====================================================
     MAIN DASHBOARD
     ===================================================== -->

<main class="main">

    <div class="topbar">

        <span>CANADA / ECONOMIC INTELLIGENCE</span>

        <span class="status">
            ● HISTORICAL DATA
        </span>

    </div>

    <header class="hero">

        <div class="eyebrow">
            LABOUR MARKET OBSERVATORY
        </div>

        <h1>
            Canadian Unemployment Rate
            and Economic Factors Analysis
        </h1>

        <p class="description">
            Explore Canada's labour market, provincial
            unemployment patterns, economic indicators
            and machine learning insights.
        </p>

    </header>


    <!-- FILTERS -->

    <div class="filters">

        <div class="filter-group">

            <label for="region">REGION</label>

            <select id="region"></select>

        </div>

        <div class="filter-group">

            <label for="startYear">FROM YEAR</label>

            <select id="startYear"></select>

        </div>

        <div class="filter-group">

            <label for="endYear">TO YEAR</label>

            <select id="endYear"></select>

        </div>

        <button class="action-button" id="reset">
            ↻ Reset Filters
        </button>

        <button class="action-button export-button"
                id="export">
            ↓ Export CSV
        </button>

    </div>

    <div class="insight" id="insight"></div>


    <!-- =================================================
         PAGE 1: OVERVIEW
         ================================================= -->

    <section class="page active" id="overview">

        <div class="grid" id="metrics"></div>

        <div class="grid" style="margin-top:18px">

            <article class="card wide">

                <h2 class="card-title">
                    Labour Market Trajectory
                </h2>

                <div class="card-subtitle">
                    Monthly unemployment trends
                </div>

                <div id="unemploymentChart"
                     class="chart"></div>

            </article>

            <article class="card narrow">

                <h2 class="card-title">
                    Provincial Ranking
                </h2>

                <div class="card-subtitle">
                    Average unemployment rate.
                    Click a province to explore.
                </div>

                <div id="provinceChart"
                     class="chart-tall"></div>

            </article>

            <article class="card half">

                <h2 class="card-title">
                    Economic Indicators
                </h2>

                <div class="card-subtitle"
                     title="Inflation and interest rates are national indicators.">

                    National unemployment, inflation
                    and interest rates ⓘ

                </div>

                <div id="economicChart"
                     class="chart"></div>

            </article>

            <article class="card half">

                <h2 class="card-title">
                    Annual Unemployment Trends
                </h2>

                <div class="card-subtitle">
                    Average unemployment by year
                </div>

                <div id="annualChart"
                     class="chart"></div>

            </article>

        </div>

    </section>


    <!-- =================================================
         PAGE 2: PROVINCIAL ANALYSIS
         ================================================= -->

    <section class="page" id="regional">

        <div class="grid">

            <article class="card full">

                <h2 class="card-title">
                    Provincial Unemployment Heatmap
                </h2>

                <div class="card-subtitle">
                    Annual average unemployment by province
                </div>

                <div id="heatmapChart"
                     class="chart-tall"></div>

            </article>

            <article class="card full">

                <h2 class="card-title">
                    Provincial Comparison with Canada
                </h2>

                <div id="comparisonChart"
                     class="chart"></div>

            </article>

        </div>

    </section>


    <!-- =================================================
         PAGE 3: ECONOMIC FACTORS
         ================================================= -->

    <section class="page" id="economic">

        <div class="grid">

            <article class="card half">

                <h2 class="card-title">
                    Inflation vs Unemployment
                </h2>

                <div class="card-subtitle">
                    Relationship between national indicators
                </div>

                <div id="scatterChart"
                     class="chart"></div>

            </article>

            <article class="card half">

                <h2 class="card-title">
                    Correlation Analysis
                </h2>

                <div class="card-subtitle">
                    Pearson correlation coefficients
                </div>

                <div id="correlationChart"
                     class="chart"></div>

            </article>

            <article class="card full">

                <h2 class="card-title">
                    Inflation and Interest Rate Trends
                </h2>

                <div id="macroChart"
                     class="chart"></div>

            </article>

        </div>

    </section>


    <!-- =================================================
         PAGE 4: MACHINE LEARNING
         ================================================= -->

    <section class="page" id="machine">

        <div class="insight">

            Models use the previous month's unemployment
            rate to predict the next month's rate.

            Evaluation uses a chronological 80/20 split
            of national historical data.

            This is historical evaluation, not a live forecast.
            Region and year filters do not affect model results.

        </div>

        <div class="grid">

            <article class="card full">

                <h2 class="card-title">
                    Actual vs Predicted Unemployment
                </h2>

                <div class="card-subtitle">
                    Held-out test dataset
                </div>

                <div id="predictionChart"
                     class="chart-tall"></div>

            </article>

            <article class="card half">

                <h2 class="card-title">
                    Model Error Comparison
                </h2>

                <div class="card-subtitle">
                    MAE and RMSE — lower is better
                </div>

                <div id="errorChart"
                     class="chart"></div>

            </article>

            <article class="card half">

                <h2 class="card-title">
                    Model Evaluation Summary
                </h2>

                <div id="modelTable"></div>

                <div class="insight"
                     id="bestModel"
                     style="margin-top:20px">
                </div>

            </article>

        </div>

    </section>


    <!-- =================================================
         PAGE 5: DATA EXPLORER
         ================================================= -->

    <section class="page" id="explorer">

        <div class="grid">

            <article class="card full">

                <h2 class="card-title">
                    Data Sources
                </h2>

                <p class="description">

                    Historical economic data from
                    Statistics Canada and the Bank of Canada.

                </p>

                <p>

                    <a href="https://www150.statcan.gc.ca/"
                       target="_blank" rel="noopener">
                        Statistics Canada
                    </a>

                    &nbsp; | &nbsp;

                    <a href="https://www.bankofcanada.ca/"
                       target="_blank" rel="noopener">
                        Bank of Canada
                    </a>

                </p>

                <p class="description" id="dataSummary"></p>

            </article>

            <article class="card full">

                <h2 class="card-title">
                    Selected Dataset
                </h2>

                <div class="table-wrapper"
                     id="dataTable"></div>

            </article>

        </div>

    </section>


    <!-- FOOTER -->

    <footer>

        Designed & Developed by Shreya Rangpariya |
        Data Analytics & Business Intelligence

        <br>

        Data Sources: Statistics Canada · Bank of Canada

    </footer>

</main>


<!-- =====================================================
     PLOTLY LIBRARY
     ===================================================== -->

<script>
__PLOTLY_LIBRARY__
</script>


<!-- =====================================================
     JAVASCRIPT
     ===================================================== -->

<script>

const DATA = __DASHBOARD_DATA__;

const $ = id => document.getElementById(id);

const COLORS = [

    "#38BDF8",
    "#22D3EE",
    "#818CF8",
    "#FBBF24",
    "#F472B6"

];

const RATE = "Unemployment_Rate";

let currentPage = "overview";

let selectedData = [];

const provinces = [

    ...new Set(
        DATA.provincial.map(row => row.Province)
    )

].filter(name => name !== "Canada").sort();

const years = [

    ...new Set(
        DATA.national.map(row =>
            Number(row.Date.slice(0, 4))
        )
    )

].sort((a, b) => a - b);

const average = values =>

    values.length

    ? values.reduce((sum, value) => sum + value, 0)
      / values.length

    : null;

const percent = value =>

    value == null ? "N/A" : Number(value).toFixed(2) + "%";


// ========================================================
// FILTER OPTIONS
// ========================================================

["Canada", ...provinces].forEach(region => {

    $("region").add(new Option(region, region));

});

years.forEach(year => {

    $("startYear").add(new Option(year, year));

    $("endYear").add(new Option(year, year));

});

$("startYear").value = years[0];

$("endYear").value = years.at(-1);


// ========================================================
// PLOTLY THEME
// ========================================================

const baseLayout = {

    paper_bgcolor: "rgba(0,0,0,0)",

    plot_bgcolor: "rgba(0,0,0,0)",

    font: {

        family: "Segoe UI, Arial",

        color: "#94A3B8",

        size: 11

    },

    margin: {

        l: 55,
        r: 25,
        t: 20,
        b: 55

    },

    xaxis: {

        gridcolor: "rgba(148,163,184,0.08)",

        zeroline: false

    },

    yaxis: {

        gridcolor: "rgba(148,163,184,0.12)",

        ticksuffix: "%",

        zeroline: false

    },

    legend: {

        orientation: "h",

        y: -0.23

    },

    hoverlabel: {

        bgcolor: "#102338",

        font: {
            color: "#FFFFFF"
        }

    }

};

const config = {

    responsive: true,

    displaylogo: false

};

function plot(id, traces, layout = {}) {

    return Plotly.react(

        id,

        traces,

        {
            ...baseLayout,
            ...layout
        },

        config

    );

}


// ========================================================
// LINE CHART FUNCTION
// ========================================================

function lineChart(rows, column, name, color, fill = false) {

    return {

        x: rows.map(row => row.Date),

        y: rows.map(row => row[column]),

        name: name,

        type: "scatter",

        mode: "lines",

        line: {

            color: color,

            width: 2.5

        },

        fill: fill ? "tozeroy" : "none",

        fillcolor: "rgba(56,189,248,0.12)",

        hovertemplate:

            "%{x|%b %Y}<br>" +
            "%{y:.2f}%<extra>" +
            name +
            "</extra>"

    };

}


// ========================================================
// KPI CARDS
// ========================================================

function renderMetrics(national, regional) {

    const latest = regional.at(-1);

    const latestNational = national.at(-1);

    const cards = [

        {

            label: "Unemployment Rate",

            value: latest[RATE],

            rows: regional,

            column: RATE,

            icon: "↗"

        },

        {

            label: "National Inflation",

            value: latestNational.Inflation_Rate,

            rows: national,

            column: "Inflation_Rate",

            icon: "◈"

        },

        {

            label: "National Interest Rate",

            value: latestNational.Interest_Rate,

            rows: national,

            column: "Interest_Rate",

            icon: "◎"

        },

        {

            label: "Average Unemployment",

            value: average(
                regional.map(row => row[RATE])
            ),

            rows: regional,

            column: RATE,

            icon: "▥"

        }

    ];

    $("metrics").innerHTML = cards.map((card, i) => {

        const last = card.rows.at(-1);

        const previous = card.rows.at(-2);

        const change = previous

            ? last[card.column] - previous[card.column]

            : null;

        const detail = i === 3

            ? "Selected period average"

            : change == null

                ? "Latest observation"

                : `${change >= 0 ? "+" : ""}
                   ${change.toFixed(2)} pp vs previous month`;

        return `

            <article class="card metric">

                <span class="metric-icon">
                    ${card.icon}
                </span>

                <div class="metric-label">
                    ${card.label}
                </div>

                <div class="metric-value"
                     style="color:${COLORS[i]}">

                    ${percent(card.value)}

                </div>

                <div class="metric-detail">
                    ${detail}
                </div>

                <div class="sparkline"
                     id="spark${i}">
                </div>

            </article>

        `;

    }).join("");

    cards.forEach((card, i) => {

        plot(

            "spark" + i,

            [

                lineChart(
                    card.rows.slice(-12),
                    card.column,
                    card.label,
                    COLORS[i],
                    true
                )

            ],

            {

                margin: {
                    l: 0, r: 0, t: 5, b: 0
                },

                xaxis: {
                    visible: false
                },

                yaxis: {
                    visible: false
                },

                showlegend: false

            }

        );

    });

}


// ========================================================
// OVERVIEW PAGE
// ========================================================

function renderOverview(national, regional, provincial, region) {

    renderMetrics(national, regional);

    plot(

        "unemploymentChart",

        [

            lineChart(
                regional,
                RATE,
                region,
                COLORS[0],
                true
            )

        ],

        {
            showlegend: false
        }

    );

    const ranking = provinces.map(name => ({

        name: name,

        value: average(

            provincial
                .filter(row => row.Province === name)
                .map(row => row[RATE])

        )

    })).filter(row => row.value !== null)

       .sort((a, b) => a.value - b.value);

    plot(

        "provinceChart",

        [{

            type: "bar",

            orientation: "h",

            x: ranking.map(row => row.value),

            y: ranking.map(row => row.name),

            text: ranking.map(row => percent(row.value)),

            textposition: "outside",

            cliponaxis: false,

            textfont: {
                color: "#FFFFFF",
                size: 11
            },

            marker: {

                color: ranking.map(row =>

                    row.name === region
                        ? COLORS[1]
                        : COLORS[0]

                )

            },

            hovertemplate:
                "%{y}: %{x:.2f}%<extra></extra>"

        }],

        {

            margin: {
                l: 135, r: 55, t: 10, b: 40
            },

            xaxis: {

                ticksuffix: "%",

                range: [
                    0,
                    Math.max(
                        ...ranking.map(row => row.value)
                    ) * 1.25
                ]

            },

            yaxis: {
                type: "category",
                automargin: true
            }

        }

    ).then(() => {

        $("provinceChart").removeAllListeners("plotly_click");

        $("provinceChart").on("plotly_click", event => {

            $("region").value = event.points[0].y;

            render();

        });

    });

    plot(

        "economicChart",

        [

            lineChart(
                national,
                RATE,
                "Unemployment",
                COLORS[0]
            ),

            lineChart(
                national,
                "Inflation_Rate",
                "Inflation",
                COLORS[1]
            ),

            lineChart(
                national,
                "Interest_Rate",
                "Interest Rate",
                COLORS[2]
            )

        ]

    );

    const selectedYears = [

        ...new Set(
            regional.map(row => row.Date.slice(0, 4))
        )

    ];

    const annualValues = selectedYears.map(year =>

        average(

            regional
                .filter(row => row.Date.startsWith(year))
                .map(row => row[RATE])

        )

    );

    plot(

        "annualChart",

        [{

            type: "bar",

            x: selectedYears,

            y: annualValues,

            text: annualValues.map(percent),

            textposition: "outside",

            cliponaxis: false,

            marker: {

                color: selectedYears.map(year =>

                    year === "2020"
                        ? COLORS[2]
                        : COLORS[1]

                )

            }

        }],

        {

            xaxis: {
                type: "category"
            },

            yaxis: {

                ticksuffix: "%",

                range: [
                    0,
                    Math.max(...annualValues) * 1.2
                ]

            }

        }

    );

}


// ========================================================
// PROVINCIAL ANALYSIS PAGE
// ========================================================

function renderRegional(national, regional, provincial, region) {

    const selectedYears = [

        ...new Set(
            national.map(row => row.Date.slice(0, 4))
        )

    ];

    const matrix = provinces.map(province =>

        selectedYears.map(year =>

            average(

                provincial

                    .filter(row =>

                        row.Province === province &&

                        row.Date.startsWith(year)

                    )

                    .map(row => row[RATE])

            )

        )

    );

    plot(

        "heatmapChart",

        [{

            type: "heatmap",

            x: selectedYears,

            y: provinces,

            z: matrix,

            colorscale: [

                [0, "#102338"],

                [0.5, "#0369A1"],

                [1, "#22D3EE"]

            ],

            hovertemplate:

                "%{y}<br>%{x}<br>" +
                "%{z:.2f}%<extra></extra>"

        }],

        {

            margin: {
                l: 155, r: 30, t: 15, b: 45
            },

            xaxis: {
                type: "category"
            },

            yaxis: {
                automargin: true
            }

        }

    ).then(() => {

        $("heatmapChart").removeAllListeners("plotly_click");

        $("heatmapChart").on("plotly_click", event => {

            $("region").value = event.points[0].y;

            render();

        });

    });

    const traces = [

        lineChart(
            national,
            RATE,
            "Canada",
            COLORS[0]
        )

    ];

    if (region !== "Canada") {

        traces.push(

            lineChart(
                regional,
                RATE,
                region,
                COLORS[2]
            )

        );

    }

    plot("comparisonChart", traces);

}


// ========================================================
// ECONOMIC FACTORS PAGE
// ========================================================

function correlation(x, y) {

    const meanX = average(x);

    const meanY = average(y);

    let numerator = 0;

    let denominatorX = 0;

    let denominatorY = 0;

    for (let i = 0; i < x.length; i++) {

        const dx = x[i] - meanX;

        const dy = y[i] - meanY;

        numerator += dx * dy;

        denominatorX += dx * dx;

        denominatorY += dy * dy;

    }

    const denominator = Math.sqrt(

        denominatorX * denominatorY

    );

    return denominator

        ? numerator / denominator

        : null;

}

function renderEconomic(national) {

    plot(

        "scatterChart",

        [{

            type: "scatter",

            mode: "markers",

            x: national.map(row => row.Inflation_Rate),

            y: national.map(row => row[RATE]),

            text: national.map(row => row.Date),

            marker: {

                size: 9,

                opacity: 0.8,

                color: national.map(
                    row => row.Interest_Rate
                ),

                colorscale: "Teal",

                showscale: true,

                colorbar: {
                    title: "Interest %"
                }

            },

            hovertemplate:

                "%{text}<br>" +
                "Inflation: %{x:.2f}%<br>" +
                "Unemployment: %{y:.2f}%" +
                "<extra></extra>"

        }],

        {

            xaxis: {
                title: "Inflation (%)"
            },

            yaxis: {
                title: "Unemployment (%)"
            }

        }

    );

    const columns = [

        RATE,

        "Inflation_Rate",

        "Interest_Rate"

    ];

    const labels = [

        "Unemployment",

        "Inflation",

        "Interest"

    ];

    const matrix = columns.map(a =>

        columns.map(b =>

            correlation(

                national.map(row => row[a]),

                national.map(row => row[b])

            )

        )

    );

    plot(

        "correlationChart",

        [{

            type: "heatmap",

            x: labels,

            y: labels,

            z: matrix,

            zmin: -1,

            zmax: 1,

            colorscale: "RdBu",

            text: matrix.map(row =>

                row.map(value =>

                    value === null

                        ? "N/A"

                        : value.toFixed(2)

                )

            ),

            texttemplate: "%{text}",

            hovertemplate:

                "%{x} / %{y}: %{z:.3f}" +
                "<extra></extra>"

        }],

        {

            margin: {
                l: 110, r: 20, t: 15, b: 65
            },

            yaxis: {
                automargin: true
            }

        }

    );

    plot(

        "macroChart",

        [

            lineChart(
                national,
                "Inflation_Rate",
                "Inflation",
                COLORS[1]
            ),

            lineChart(
                national,
                "Interest_Rate",
                "Interest Rate",
                COLORS[2]
            )

        ]

    );

}


// ========================================================
// MACHINE LEARNING PAGE
// ========================================================

function renderMachineLearning() {

    const traces = [

        {

            x: DATA.test_dates,

            y: DATA.actual,

            name: "Actual",

            mode: "lines",

            line: {

                color: "#FFFFFF",

                width: 3

            }

        },

        ...DATA.models.map((model, i) => ({

            x: DATA.test_dates,

            y: model.predictions,

            name: model.name,

            mode: "lines",

            line: {

                color: COLORS[i],

                width: 2,

                dash: i === 0 ? "dot" : "solid"

            }

        }))

    ];

    plot("predictionChart", traces);

    const maxError = Math.max(

        ...DATA.models.flatMap(model => [

            model.mae,

            model.rmse

        ])

    );

    plot(

        "errorChart",

        [

            {

                type: "bar",

                name: "MAE",

                x: DATA.models.map(model => model.name),

                y: DATA.models.map(model => model.mae),

                text: DATA.models.map(model =>
                    model.mae.toFixed(3)
                ),

                textposition: "outside",

                cliponaxis: false,

                marker: {
                    color: COLORS[0]
                }

            },

            {

                type: "bar",

                name: "RMSE",

                x: DATA.models.map(model => model.name),

                y: DATA.models.map(model => model.rmse),

                text: DATA.models.map(model =>
                    model.rmse.toFixed(3)
                ),

                textposition: "outside",

                cliponaxis: false,

                marker: {
                    color: COLORS[2]
                }

            }

        ],

        {

            barmode: "group",

            xaxis: {

                type: "category",

                automargin: true,

                tickangle: 0

            },

            yaxis: {

                type: "linear",

                title: "Percentage points",

                range: [0, maxError * 1.3],

                gridcolor: "rgba(148,163,184,0.12)"

            },

            margin: {
                l: 60, r: 20, t: 25, b: 95
            },

            legend: {

                orientation: "h",

                y: -0.3

            }

        }

    );

    $("modelTable").innerHTML = `

        <table>

            <thead>

                <tr>

                    <th>Model</th>

                    <th>MAE</th>

                    <th>RMSE</th>

                </tr>

            </thead>

            <tbody>

                ${DATA.models.map(model => `

                    <tr>

                        <td>${model.name}</td>

                        <td>${model.mae.toFixed(3)}</td>

                        <td>${model.rmse.toFixed(3)}</td>

                    </tr>

                `).join("")}

            </tbody>

        </table>

    `;

    const best = [...DATA.models].sort(

        (a, b) => a.rmse - b.rmse

    )[0];

    $("bestModel").textContent =

        `Best model by RMSE: ${best.name}. ` +

        `RMSE: ${best.rmse.toFixed(3)} percentage points.`;

}


// ========================================================
// DATA EXPLORER PAGE
// ========================================================

function renderDataExplorer(rows) {

    $("dataSummary").textContent =

        `${DATA.national.length} national observations | ` +

        `${DATA.provincial.length} regional observations | ` +

        `${rows.length} selected observations`;

    if (!rows.length) {

        $("dataTable").textContent = "No records found.";

        return;

    }

    const columns = Object.keys(rows[0]);

    $("dataTable").innerHTML = `

        <table>

            <thead>

                <tr>

                    ${columns.map(column =>

                        `<th>${column}</th>`

                    ).join("")}

                </tr>

            </thead>

            <tbody>

                ${rows.map(row => `

                    <tr>

                        ${columns.map(column => `

                            <td>

                                ${typeof row[column] === "number"

                                    ? row[column].toFixed(2)

                                    : row[column]}

                            </td>

                        `).join("")}

                    </tr>

                `).join("")}

            </tbody>

        </table>

    `;

}


// ========================================================
// MAIN RENDER FUNCTION
// ========================================================

function render() {

    const region = $("region").value;

    const start = Number($("startYear").value);

    let end = Number($("endYear").value);

    if (start > end) {

        end = start;

        $("endYear").value = start;

    }

    function inPeriod(row) {

        const year = Number(row.Date.slice(0, 4));

        return year >= start && year <= end;

    }

    const national = DATA.national.filter(inPeriod);

    const provincial = DATA.provincial.filter(inPeriod);

    const regional = region === "Canada"

        ? national

        : provincial.filter(row => row.Province === region);

    selectedData = regional;

    if (!national.length || !regional.length) {

        $("insight").textContent =

            "No observations available for this selection.";

        return;

    }

    const latest = regional.at(-1);

    const meanRate = average(

        regional.map(row => row[RATE])

    );

    $("insight").textContent =

        currentPage === "machine"

        ? "Model results use the full national historical dataset."

        : currentPage === "economic"

        ? `National economic indicators for ${start}–${end}.`

        : `${region} averaged ${percent(meanRate)} ` +

          `unemployment during ${start}–${end}. ` +

          `The latest selected observation was ` +

          `${percent(latest[RATE])} in ` +

          `${latest.Date.slice(0, 7)}.`;

    if (currentPage === "overview") {

        renderOverview(
            national,
            regional,
            provincial,
            region
        );

    }

    if (currentPage === "regional") {

        renderRegional(
            national,
            regional,
            provincial,
            region
        );

    }

    if (currentPage === "economic") {

        renderEconomic(national);

    }

    if (currentPage === "machine") {

        renderMachineLearning();

    }

    if (currentPage === "explorer") {

        renderDataExplorer(regional);

    }

}


// ========================================================
// SIDEBAR NAVIGATION
// ========================================================

document.querySelectorAll(".nav-button").forEach(button => {

    button.addEventListener("click", () => {

        currentPage = button.dataset.page;

        document.querySelectorAll(".nav-button")

            .forEach(item =>

                item.classList.remove("active")

            );

        button.classList.add("active");

        document.querySelectorAll(".page")

            .forEach(page =>

                page.classList.toggle(

                    "active",

                    page.id === currentPage

                )

            );

        render();

    });

});


// ========================================================
// FILTER EVENTS
// ========================================================

["region", "startYear", "endYear"].forEach(id => {

    $(id).addEventListener("change", render);

});

$("reset").addEventListener("click", () => {

    $("region").value = "Canada";

    $("startYear").value = years[0];

    $("endYear").value = years.at(-1);

    render();

});


// ========================================================
// CSV EXPORT
// ========================================================

$("export").addEventListener("click", () => {

    if (!selectedData.length) return;

    const columns = Object.keys(selectedData[0]);

    function csvValue(value) {

        return '"' +

            String(value ?? "").replace(/"/g, '""') +

            '"';

    }

    const csv = [

        columns.map(csvValue).join(","),

        ...selectedData.map(row =>

            columns.map(column =>

                csvValue(row[column])

            ).join(",")

        )

    ].join("\n");

    const blob = new Blob(

        [csv],

        {type: "text/csv;charset=utf-8;"}

    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "Canadian_Economic_Data.csv";

    link.click();

    setTimeout(() => URL.revokeObjectURL(url), 1000);

});


// ========================================================
// INITIAL DASHBOARD
// ========================================================

render();

</script>

</body>

</html>

"""


# ============================================================
# 6. INSERT PLOTLY AND DATA INTO HTML
# ============================================================

html = html.replace(
    "__PLOTLY_LIBRARY__",
    get_plotlyjs()
)

html = html.replace(
    "__DASHBOARD_DATA__",
    data_json
)


# ============================================================
# 7. GENERATE DASHBOARD
# ============================================================

OUTPUT_FILE.write_text(
    html,
    encoding="utf-8"
)

print("\n" + "=" * 60)

print("DASHBOARD GENERATED SUCCESSFULLY")

print("=" * 60)

print("Dashboard location:", OUTPUT_FILE)

print("Open index.html in your browser.")

print("=" * 60)
