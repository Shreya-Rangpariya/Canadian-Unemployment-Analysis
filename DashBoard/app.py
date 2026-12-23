"""Canada Economic Insights — native Streamlit + Plotly dashboard."""
from pathlib import Path
import base64
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import (ALL, START_YEAR, END_YEAR, OVERVIEW_PROVINCES,
                       load_data, annual_rates, filtered_data, province_ranking,
                       train_models, export_csv)

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Canada Economic Insights", page_icon="🍁",
                   layout="wide",initial_sidebar_state="expanded")

# Only custom CSS is injected. Everything else is a native Streamlit widget.
reference = base64.b64encode((ROOT / "reference.webp").read_bytes()).decode("ascii")
css = (ROOT / "style.css").read_text(encoding="utf-8")
css = css.replace("REFERENCE_IMAGE", "data:image/webp;base64," + reference)
st.html("<style>" + css + "</style>")

TEAL, ORANGE, BLUE, PURPLE = "#00ded5", "#ffa56b", "#3baaf2", "#b28bf4"
TEXT, GRID, AXIS = "#e5eff8", "#35495d", "#8da2b3"
COLORS = [ORANGE, BLUE, TEAL, PURPLE, "#57cdb0", "#799de2", "#ffcb83",
          "#df9ec5", "#73bbca", "#a6bbdc"]
PAGES = {
    "Overview": "📊", "Provinces": "🗺️", "Economic Factors": "📈",
    "COVID-19 Impact": "✳️", "Prediction": "🤖",
    "Insights & Recommendations": "💡",
}


@st.cache_data(show_spinner=False)
def cached_data():
    return load_data()


@st.cache_data(show_spinner=False)
def cached_models(data):
    return train_models(data)


national, provincial = cached_data()
models, predictions, forecast = cached_models(national)
province_names = [ALL] + sorted(provincial["Province"].unique().tolist())
st.session_state.setdefault("active_page", "Overview")
st.session_state.setdefault("years", (START_YEAR, END_YEAR))
st.session_state.setdefault("province", ALL)


def go_to(page):
    st.session_state.active_page = page


def reset_filters():
    st.session_state.years = (START_YEAR, END_YEAR)
    st.session_state.province = ALL


with st.sidebar:
    with st.container(key="brand"):
        st.markdown("### 🍁 Canada\nEconomic Insights")
    st.divider()
    for i, (page, symbol) in enumerate(PAGES.items()):
        st.button(f"{symbol}  {page}", key=f"nav_{i}", width="stretch",
                  type="primary" if st.session_state.active_page == page else "secondary",
                  on_click=go_to, args=(page,))
    st.divider()
    st.markdown("#### ⛃ Filters")
    years = st.slider("Year Range", START_YEAR, END_YEAR, key="years")
    province = st.selectbox("Select Province", province_names, key="province")
    st.button("⟳  Reset Filters", on_click=reset_filters,
              key="reset_filters", width="stretch")
    n, p, selected = filtered_data(national, provincial, years, province)
    st.download_button("⬇  Download Data (CSV)", export_csv(n, p, province),
                       file_name=f"Canada_Economic_Data_{years[0]}-{years[1]}_{province.replace(' ', '_')}.csv",
                       mime="text/csv", key="download_data", width="stretch", on_click="ignore")

if selected.empty:
    st.warning("No records are available for these filters.")
    st.stop()

region = "Canada" if province == ALL else province
period = str(years[0]) if years[0] == years[1] else f"{years[0]}–{years[1]}"
yearly = annual_rates(selected)
ranking = province_ranking(p)
peak = yearly.loc[yearly["Unemployment_Rate"].idxmax()]
low = yearly.loc[yearly["Unemployment_Rate"].idxmin()]
latest = selected.iloc[-1]
latest_date = latest["Date"].strftime("%B %Y")
rate = lambda value: f"{value:.2f}%"
model_note = "National holdout errors · percentage points"


def metric(column, color, icon, label, value, note):
    with column:
        with st.container(key=f"kpi_{color}"):
            st.metric(f"{icon}  {label}", value)
            st.caption(note)


def title(text):
    st.markdown(f"#### {text}")


def chart_layout(figure, height=195, legend=False, left=52, right=20, top=12, bottom=33):
    figure.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", height=height,
        margin=dict(l=left, r=right, t=top, b=bottom),
        font=dict(family="Segoe UI, Arial, sans-serif", color=TEXT, size=11),
        hoverlabel=dict(bgcolor="#101e30", font_color="#ecf6ff", bordercolor="#608096"),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.27, xanchor="center",
                    x=.5, font=dict(size=10)),
        hovermode="closest",
    )
    figure.update_xaxes(showgrid=False, linecolor=AXIS, showline=True,
                        ticks="outside", tickfont=dict(size=10), zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor=GRID, linecolor=AXIS, showline=True,
                        ticks="outside", tickfont=dict(size=10), zeroline=False)
    return figure


PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def plot(figure, key, select=False):
    params = dict(width="stretch", config=PLOT_CONFIG, key=key, theme=None)
    if select:
        # Plotly point selection -> native Streamlit session state callback.
        def select_province():
            event = st.session_state.get(key, {})
            points = event.get("selection", {}).get("points", [])
            if points:
                value = points[-1].get("customdata")
                if isinstance(value, (list, tuple)):
                    value = value[0]
                if value in province_names:
                    st.session_state.province = value
        params.update(on_select=select_province, selection_mode="points")
    return st.plotly_chart(figure, **params)


def annual_chart(frame, height=192, labels=True):
    y = frame["Unemployment_Rate"]
    fig = go.Figure(go.Scatter(
        x=frame["Year"], y=y, mode="lines+markers+text" if labels else "lines+markers",
        line=dict(color=TEAL, width=2.7), marker=dict(size=10 if labels else 7, color=TEAL),
        fill="tozeroy", fillcolor="rgba(0,222,213,0.18)",
        text=[rate(v) for v in y] if labels else None,
        textposition="top center", textfont=dict(color=TEXT,size=13), cliponaxis=False,
        hovertemplate="%{x}<br>Unemployment: %{y:.2f}%<extra></extra>",
    ))
    chart_layout(fig, height=height, top=18 if labels else 8, bottom=37)
    ymin = max(0, math.floor(y.min()) - 1)
    ymax = math.ceil(y.max() + .6)
    fig.update_yaxes(title="Unemployment Rate (%)", ticksuffix="%", dtick=1,
                     range=[ymin, max(ymax, ymin+2)], title_font_size=11)
    fig.update_xaxes(title="Year", dtick=1, title_font_size=11,
                     range=[float(frame["Year"].min())-.25, float(frame["Year"].max())+.25])
    return fig


def provincial_chart(frame, height):
    # Use categorical axis labels to preserve the actual province names, and
    # customdata for the click-to-filter callback.
    names = frame["Province"].tolist()
    vals = frame["Unemployment_Rate"].tolist()
    short = [name.replace("Newfoundland and Labrador","Newfoundland<br>and Labrador")
                  .replace("Prince Edward Island","Prince Edward<br>Island") for name in names]
    fig = go.Figure(go.Bar(
        x=vals, y=short, orientation="h", customdata=names,
        marker_color=COLORS[:len(vals)],
        text=[rate(v) for v in vals], textposition="outside",
        textfont=dict(size=12, color=TEXT), cliponaxis=False,
        hovertemplate="%{customdata}<br>Average: %{x:.2f}%<extra></extra>",
    ))
    chart_layout(fig, height=height, left=112, right=40, top=5, bottom=38)
    upper = max(2, math.ceil(max(vals)/2)*2)
    fig.update_xaxes(range=[0, upper], title="Unemployment Rate (%)", dtick=2,
                     title_font_size=11)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=11),
                     ticks="", automargin=True)
    fig.update_layout(bargap=.30, clickmode="event+select", dragmode="select")
    return fig


INDICATORS = [("Unemployment_Rate", "Unemployment Rate", TEAL),
              ("Inflation_Rate", "Inflation Rate", ORANGE),
              ("Interest_Rate", "Interest Rate", PURPLE)]


def economic_chart(frame, height=152):
    a = frame.groupby("Year", as_index=False)[[key for key, _, _ in INDICATORS]].mean()
    fig = go.Figure()
    for key, name, color in INDICATORS:
        fig.add_trace(go.Scatter(x=a["Year"],y=a[key],name=name,mode="lines+markers",
                                 line=dict(color=color,width=2.2),marker=dict(size=6),
                                 hovertemplate="%{x}<br>"+name+": %{y:.2f}%<extra></extra>"))
    chart_layout(fig,height=height,legend=True,left=43, right=11, top=5,bottom=47)
    fig.update_yaxes(title="Rate (%)", ticksuffix="%", dtick=2,
                     range=[min(0,math.floor(a["Inflation_Rate"].min())),
                            max(10, math.ceil(a["Unemployment_Rate"].max()))],
                     title_font_size=10)
    fig.update_xaxes(dtick=1, tickfont=dict(size=9))
    return fig


def model_table():
    formatted = models.copy()
    styled = (formatted.style.format({"MAE":"{:.3f}", "RMSE":"{:.3f}"})
              .apply(lambda row: ["background-color: #075c60; color: #eaffff"]*len(row)
                     if row.name==formatted["MAE"].idxmin() else [""]*len(row),axis=1))
    st.dataframe(styled, hide_index=True, width="stretch", height=112,
                 column_config={"Model":st.column_config.TextColumn("Model"),
                                "MAE":st.column_config.NumberColumn("MAE ↓",format="%.3f"),
                                "RMSE":st.column_config.NumberColumn("RMSE",format="%.3f")})
    st.caption(model_note)


def insight_card(name, message, key="panel_insight"):
    with st.container(key=key):
        title("💡 "+name)
        st.write(message)


def section_intro(name, note):
    st.markdown("### "+name)
    st.caption(note)


def correlations(frame):
    corr = frame[["Unemployment_Rate","Inflation_Rate","Interest_Rate"]].corr()
    return corr


with st.container(key="hero"):
    st.title("🍁 Canada Economic Insights")
    st.markdown("### Canadian Unemployment Rate and Economic Factors Analysis")
    st.write("Explore Canada's unemployment trends, provincial differences, economic factors, and forecasts from 2015 to 2025.")


# ── Overview ───────────────────────────────────────────────────────────────
if st.session_state.active_page == "Overview":
    cols = st.columns(4, gap="small")
    metric(cols[0], "teal", "▣", "Latest Unemployment Rate", rate(latest["Unemployment_Rate"]), latest_date)
    peak_year = int(peak["Year"])
    metric(cols[1], "orange", "↗", "Peak Annual Unemployment", rate(peak["Unemployment_Rate"]),
           str(peak_year)+(" (COVID-19)" if peak_year == 2020 else ""))
    metric(cols[2], "blue", "↘", "Lowest Annual Unemployment",
           rate(low["Unemployment_Rate"]), str(int(low["Year"])))
    metric(cols[3], "purple", "◎", "Historical Forecast", rate(forecast), "January 2026 · Canada")

    # The supplied design focuses on 2019–2022 in the top-left chart.
    # Preserve that view, falling back to the selected years if they do not overlap.
    covid_years = yearly[yearly["Year"].between(2019, 2022)]
    overview_annual = covid_years if not covid_years.empty else yearly
    left, right = st.columns([1.15, 1], gap="small")
    with left:
        with st.container(key="panel_annual"):
            title(f"📊 Annual Unemployment Rate ({int(overview_annual['Year'].min())} – {int(overview_annual['Year'].max())})")
            plot(annual_chart(overview_annual, height=190), "overview_annual")
    with right:
        with st.container(key="panel_province"):
            title("📍 Provincial Unemployment Comparison")
            if province == ALL:
                compared = ranking.set_index("Province").loc[OVERVIEW_PROVINCES].reset_index()
                st.caption(f"Selected provinces · {period} average")
            else:
                compared = ranking[ranking["Province"].eq(province)]
                st.caption(f"{period} average")
            plot(provincial_chart(compared, 168), "overview_provinces", select=True)

    a, b, c = st.columns([1.48, 1.01, .91], gap="small")
    with a:
        with st.container(key="panel_economic"):
            title("🔷 Economic Factors Trend")
            st.caption("Canada · annual averages")
            plot(economic_chart(n, height=158), "overview_economic")
    with b:
        with st.container(key="panel_models"):
            title("🤖 Model Comparison")
            model_table()
    with c:
        corr = correlations(n)
        if years[0] <= 2020 and years[1] >= 2022 and province == ALL:
            summary = f"Unemployment peaked during the pandemic in 2020 ({rate(peak['Unemployment_Rate'])}), followed by recovery in 2022 ({rate(low['Unemployment_Rate'])})."
        else:
            summary = (f"{region}'s annual unemployment was highest in {peak_year} "
                       f"({rate(peak['Unemployment_Rate'])}) and lowest in {int(low['Year'])} "
                       f"({rate(low['Unemployment_Rate'])}).")
        insight_card("Key Insight", summary + " National monthly inflation and interest-rate "
                     f"correlations with unemployment: {corr.iloc[0,1]:.2f} and {corr.iloc[0,2]:.2f}. "
                     "Correlation is not causation.")

# ── Provinces ──────────────────────────────────────────────────────────────
elif st.session_state.active_page == "Provinces":
    section_intro("Provincial Unemployment Analysis",f"{region} · {period} · Click a bar to filter.")
    compared = ranking if province == ALL else ranking[ranking["Province"].eq(province)]
    cols = st.columns(3)
    if province == ALL:
        high, bottom = ranking.iloc[0], ranking.iloc[-1]
        metric(cols[0],"orange","↗","Highest Average",rate(high["Unemployment_Rate"]),high["Province"])
        metric(cols[1],"teal","↘","Lowest Average",rate(bottom["Unemployment_Rate"]),bottom["Province"])
        metric(cols[2],"blue","▥","Provinces Displayed",str(len(compared)),period)
    else:
        metric(cols[0],"teal","▣","Average Unemployment",rate(selected["Unemployment_Rate"].mean()),province)
        metric(cols[1],"blue","↘","Latest Unemployment",rate(latest["Unemployment_Rate"]),latest_date)
        metric(cols[2],"orange","↗","Peak Annual Rate",rate(peak["Unemployment_Rate"]),str(int(peak["Year"])))
    a, b = st.columns([1.05,1])
    with a:
        with st.container(key="panel_full_provinces"):
            title("📍 Average Unemployment by Province")
            plot(provincial_chart(compared,375), "all_provinces",select=True)
    with b:
        with st.container(key="panel_regional_trend"):
            title("📈 Annual Unemployment Trend")
            plot(annual_chart(yearly,375,len(yearly)<7),"regional_trend")
    with st.container(key="panel_province_summary"):
        title("Provincial Summary")
        st.dataframe(compared,hide_index=True,width="stretch",
                     column_config={"Unemployment_Rate":st.column_config.NumberColumn("Average Unemployment (%)",format="%.2f")})

# ── Economic Factors ───────────────────────────────────────────────────────
elif st.session_state.active_page == "Economic Factors":
    section_intro("National Economic Factors","National indicators for the selected year range. Province selection does not change these charts.")
    cols = st.columns(3)
    metric(cols[0],"teal","▣","Average Unemployment",rate(n["Unemployment_Rate"].mean()),"Canada")
    metric(cols[1],"orange","↗","Average Inflation",rate(n["Inflation_Rate"].mean()),"Canada")
    metric(cols[2],"purple","◎","Average Interest Rate",rate(n["Interest_Rate"].mean()),"Canada")
    with st.container(key="panel_factors"):
        title("🔷 Economic Indicators Over Time")
        plot(economic_chart(n,320),"economic_full")
    a,b=st.columns(2)
    for col, key, name, color in [(a,"Inflation_Rate","Inflation",ORANGE),(b,"Interest_Rate","Interest Rate",PURPLE)]:
        with col:
            with st.container(key=f"panel_scatter_{key}"):
                title(f"📈 {name} vs Unemployment")
                fig=go.Figure(go.Scatter(x=n[key],y=n["Unemployment_Rate"],
                                        mode="markers",marker=dict(color=color,size=8,opacity=.8),
                                        customdata=n["Date"].dt.strftime("%Y-%m"),
                                        hovertemplate="%{customdata}<br>Indicator: %{x:.2f}%<br>Unemployment: %{y:.2f}%<extra></extra>"))
                chart_layout(fig,height=275)
                fig.update_xaxes(title=f"{name} (%)",ticksuffix="%")
                fig.update_yaxes(title="Unemployment (%)",ticksuffix="%")
                plot(fig,f"scatter_{key}")
    a,b=st.columns(2)
    with a:
        with st.container(key="panel_heatmap"):
            title("Correlation Heatmap")
            corr=correlations(n)
            names=["Unemployment","Inflation","Interest Rate"]
            fig=go.Figure(go.Heatmap(z=corr.to_numpy(),x=names,y=names,zmin=-1,zmax=1,
                                    colorscale=[[0,"#c06360"],[.5,"#26384b"],[1,"#01a89e"]],
                                    text=corr.round(2).to_numpy(),texttemplate="%{text}",
                                    hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
            chart_layout(fig,height=260,left=90,bottom=50)
            plot(fig,"correlation_heatmap")
    with b:
        insight_card("Interpretation","Monthly national correlations describe linear associations, not causal effects.", "panel_insight_correlation")

# ── COVID-19 Impact ─────────────────────────────────────────────────────────
elif st.session_state.active_page == "COVID-19 Impact":
    section_intro("COVID-19 Impact Analysis",f"{region} · fixed comparison period 2019–2022; the year filter does not change this page.")
    source=national if province==ALL else provincial[provincial["Province"].eq(province)]
    covid=source[source["Year"].between(2019,2022)]
    annual=annual_rates(covid)
    cols=st.columns(3)
    vals=annual.set_index("Year")["Unemployment_Rate"]
    metric(cols[0],"blue","▣","Before COVID-19",rate(vals[2019]),"2019")
    metric(cols[1],"orange","↗","During COVID-19",rate(vals[2020]),"2020")
    metric(cols[2],"teal","↘","Recovery",rate(vals[2022]),"2022")
    with st.container(key="panel_covid_annual"):
        title("📊 Annual Unemployment During COVID-19")
        plot(annual_chart(annual,300),"covid_annual")
    with st.container(key="panel_covid_monthly"):
        title("✳️ Monthly Unemployment During COVID-19")
        fig=go.Figure(go.Scatter(x=covid["Date"],y=covid["Unemployment_Rate"],mode="lines+markers",
                                 line=dict(color=ORANGE,width=2.5),fill="tozeroy",
                                 fillcolor="rgba(255,165,107,.13)",marker=dict(size=5),
                                 hovertemplate="%{x|%B %Y}<br>%{y:.2f}%<extra></extra>"))
        chart_layout(fig,height=280)
        fig.update_yaxes(title="Unemployment (%)",ticksuffix="%")
        plot(fig,"covid_monthly")
    insight_card("Pandemic Impact",f"{region}'s annual unemployment rate was {rate(vals[2019])} in 2019, {rate(vals[2020])} in 2020, and {rate(vals[2022])} in 2022.","panel_insight_covid")

# ── Prediction ─────────────────────────────────────────────────────────────
elif st.session_state.active_page == "Prediction":
    section_intro("Machine Learning & Prediction","National models from the original project. Forecast and evaluation use the complete national dataset, not the dashboard filters.")
    cols=st.columns(3)
    best=models.loc[models["MAE"].idxmin()]
    metric(cols[0],"blue","▣","Actual Unemployment",rate(national["Unemployment_Rate"].iloc[-1]),"December 2025")
    metric(cols[1],"purple","◎","Historical Forecast",rate(forecast),"January 2026 · Linear Regression")
    metric(cols[2],"teal","🤖","Best Model MAE",f"{best['MAE']:.3f}",best["Model"]+" · percentage points")
    with st.container(key="panel_predictions"):
        title("📈 Actual vs Predicted Unemployment Rate")
        fig=go.Figure()
        for name,color in [("Actual",PURPLE),("Linear Regression",TEAL),("Random Forest",ORANGE)]:
            fig.add_trace(go.Scatter(x=predictions["Date"],y=predictions[name],name=name,
                                     line=dict(color=color,width=2.3),mode="lines+markers",marker=dict(size=5),
                                     hovertemplate="%{x|%b %Y}<br>"+name+": %{y:.2f}%<extra></extra>"))
        chart_layout(fig,height=330,legend=True,bottom=58)
        fig.update_yaxes(title="Unemployment (%)",ticksuffix="%")
        plot(fig,"model_predictions")
    a,b=st.columns(2)
    with a:
        with st.container(key="panel_models"):
            title("🤖 Model Comparison")
            model_table()
    with b:
        insight_card("Model Findings","Linear Regression and Random Forest use the previous month's actual unemployment rate. "
                     f"{best['Model']} has the lowest holdout MAE. January 2026 is a historical forecast, not an observed value.","panel_insight_model")

# ── Insights & Recommendations ─────────────────────────────────────────────
else:
    section_intro("Insights & Recommendations",f"{region} · {period}")
    a,b=st.columns(2)
    with a:
        insight_card("Labour Market Trend",f"Annual unemployment in {region} was highest in {int(peak['Year'])} "
                     f"({rate(peak['Unemployment_Rate'])}) and lowest in {int(low['Year'])} "
                     f"({rate(low['Unemployment_Rate'])}). Monitor monthly data alongside annual averages.","panel_insight_trend")
        corr=correlations(n)
        insight_card("Economic Relationships",f"Inflation and interest-rate monthly correlations with national unemployment are "
                     f"{corr.iloc[0,1]:.2f} and {corr.iloc[0,2]:.2f}. These associations do not establish causation.","panel_insight_relationship")
    with b:
        high, bottom=ranking.iloc[0],ranking.iloc[-1]
        insight_card("Regional Differences",f"{high['Province']} has the highest provincial average ({rate(high['Unemployment_Rate'])}), "
                     f"while {bottom['Province']} has the lowest ({rate(bottom['Unemployment_Rate'])}). Compare local labour markets.","panel_insight_regional")
        insight_card("Forecasting & Limitations","Update the official data and add more relevant predictors before future planning. "
                     "The January 2026 forecast is a historical estimate based on a lag-one model.","panel_insight_limitations")
    with st.container(key="panel_methodology"):
        title("Data Sources & Methodology")
        st.markdown("- Statistics Canada: Labour Force Survey (Table 14-10-0287-01); CPI (Table 18-10-0004-01).\n"
                    "- Bank of Canada: interest rate series V39079.\n"
                    "- Monthly records from January 2015 through December 2025. Annual rates are monthly means. "
                    "Models use the first 80% of lagged records for training and the latest 20% for testing.")


with st.container(key="footer"):
    a,b=st.columns([1,1])
    a.caption("▥ Data Sources: Statistics Canada · Bank of Canada")
    b.caption("Canadian Unemployment Rate and Economic Factors Analysis  |  2015–2025")
