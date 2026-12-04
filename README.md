# PhonePe Pulse Data Visualization & Exploration (Streamlit App)

An interactive, fintech-grade **Streamlit + Plotly** web application built on all six PhonePe Pulse datasets (`2018–2022`), featuring live India geo-spatial mapping, 12+ interactive dropdown filters, CAGR & YoY growth analytics, district drill-downs, smartphone OEM telemetry, and dynamically computed **Graph Insights** paired with **Business Recommendations** beneath every visualization.

## Project Structure

- `app.py` — Main Streamlit dashboard with 5 analytical tabs, 12 interactive dropdowns, 6 executive KPIs, and custom dark fintech UI.
- `src/data_loader.py` — Cached data loading, cleaning, state-to-GeoJSON mapping (all 36 States/UTs), cumulative vs. flow KPI engine, and CAGR/YoY computations.
- `src/charts.py` — Plotly Choropleth & Bubble Geo Maps, Treemap, Growth Trajectory combo chart, CAGR Quadrant Matrix, Seasonality Heatmap, Category Mix, District Leaderboards, and Device Brand charts.
- `src/insights_engine.py` — Dynamic, quantitative Insight & Business Recommendation generator for every chart.
- `data/` — All 6 PhonePe Pulse CSV files and `india_states.geojson`.

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```
