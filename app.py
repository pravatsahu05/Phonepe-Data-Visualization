"""
PhonePe Pulse Data Visualization & Exploration — Executive Fintech Dashboard
Built with Streamlit & Plotly across all 6 PhonePe Pulse datasets (2018–2022).
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src.charts import (
    build_brand_charts,
    build_cagr_quadrant_chart,
    build_category_mix_chart,
    build_district_scatter,
    build_growth_trajectory_chart,
    build_india_geo_map,
    build_regional_treemap,
    build_seasonality_heatmap,
    build_ticket_vs_volume_chart,
    build_top_districts_charts,
    build_top_states_bar,
)
from src.data_loader import (
    apply_filters,
    build_state_summary,
    compute_kpis,
    format_count,
    format_inr,
    load_all_datasets,
    load_geojson,
)
from src.insights_engine import (
    insight_brand_ecosystem,
    insight_category_mix,
    insight_district_penetration,
    insight_geo_and_top_states,
    insight_growth_trajectory,
    insight_quadrant_cagr,
    insight_regional_treemap,
    insight_seasonality_heatmap,
    insight_ticket_vs_volume,
    insight_top_districts,
)

st.set_page_config(
    page_title="PhonePe Pulse — Fintech Geo-Analytics",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1480px;
    }
    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(120deg, #1E0B3B 0%, #3B1278 48%, #0F294A 100%);
        border: 1px solid rgba(168, 85, 247, 0.38);
        border-radius: 16px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 12px 32px rgba(15, 10, 40, 0.45);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #F8FAFC 0%, #E9D5FF 55%, #67E8F9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.3rem 0;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.94rem;
        margin: 0;
        line-height: 1.45;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.8rem;
    }
    .filter-pill {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(139, 92, 246, 0.45);
        color: #E2E8F0;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
    }
    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(160deg, rgba(22, 27, 48, 0.92) 0%, rgba(13, 17, 33, 0.96) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid #8B5CF6;
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        height: 100%;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }
    .kpi-card.cyan { border-top-color: #06B6D4; }
    .kpi-card.emerald { border-top-color: #10B981; }
    .kpi-card.amber { border-top-color: #F59E0B; }
    .kpi-card.pink { border-top-color: #EC4899; }
    .kpi-card.indigo { border-top-color: #6366F1; }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.15;
        margin-bottom: 0.3rem;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #34D399;
        font-weight: 600;
    }
    .kpi-delta.neutral {
        color: #94A3B8;
    }
    /* Insight + Recommendation Dual Box */
    .ir-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.9rem;
        margin-top: 0.35rem;
        margin-bottom: 1.45rem;
    }
    @media (max-width: 900px) {
        .ir-grid { grid-template-columns: 1fr; }
    }
    .ir-card {
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        font-size: 0.89rem;
        line-height: 1.52;
        color: #E2E8F0;
    }
    .ir-insight {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.13) 0%, rgba(6, 182, 212, 0.10) 100%);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-left: 4px solid #06B6D4;
    }
    .ir-rec {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(245, 158, 11, 0.08) 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-left: 4px solid #10B981;
    }
    .ir-head {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        font-weight: 800;
        margin-bottom: 0.32rem;
    }
    .ir-insight .ir-head { color: #67E8F9; }
    .ir-rec .ir-head { color: #34D399; }
    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #0B0F1D;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background-color: rgba(17, 22, 41, 0.65);
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.45rem 0.95rem;
        font-weight: 600;
        color: #CBD5E1;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #6D28D9, #4F46E5) !important;
        color: #FFFFFF !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _md_bold_to_html(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)


def render_insight_and_recommendation(insight_md: str, rec_md: str) -> None:
    insight_html = _md_bold_to_html(insight_md)
    rec_html = _md_bold_to_html(rec_md)
    st.markdown(
        f"""
        <div class="ir-grid">
            <div class="ir-card ir-insight">
                <div class="ir-head">📊 Graph Insight</div>
                <div>{insight_html}</div>
            </div>
            <div class="ir-card ir-rec">
                <div class="ir-head">🎯 Business Recommendation</div>
                <div>{rec_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str, accent: str = "", neutral: bool = False) -> str:
    delta_cls = "kpi-delta neutral" if neutral else "kpi-delta"
    return (
        f'<div class="kpi-card {accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="{delta_cls}">{delta}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Load Data & GeoJSON
# ---------------------------------------------------------------------------
datasets = load_all_datasets()
geojson, centroids = load_geojson()

agg_txn = datasets["agg_txn"]
agg_usr = datasets["agg_usr"]
map_txn = datasets["map_txn"]
map_usr = datasets["map_usr"]
top_txn = datasets["top_txn"]
top_usr = datasets["top_usr"]

# ---------------------------------------------------------------------------
# Sidebar — 8 Core Interactive Dropdowns
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 💜 PhonePe Pulse Controls")
    st.caption("Interactive filters spanning all 6 PhonePe datasets (2018–2022)")

    # Dropdown 1: Year
    year_options = ["All Years (2018–2022)"] + [str(y) for y in sorted(agg_txn["year"].unique(), reverse=True)]
    sel_year = st.selectbox("1. Fiscal Year", year_options, index=0)
    years_filter = None if sel_year.startswith("All") else [int(sel_year)]

    # Dropdown 2: Quarter
    quarter_map = {
        "All Quarters (Q1–Q4)": None,
        "Q1 (Jan–Mar)": [1],
        "Q2 (Apr–Jun)": [2],
        "Q3 (Jul–Sep)": [3],
        "Q4 (Oct–Dec)": [4],
    }
    sel_quarter = st.selectbox("2. Quarter", list(quarter_map.keys()), index=0)
    quarters_filter = quarter_map[sel_quarter]

    # Dropdown 3: Region
    region_options = ["All Regions"] + sorted(agg_txn["region"].unique().tolist())
    sel_region = st.selectbox("3. Macro Region", region_options, index=0)
    regions_filter = None if sel_region == "All Regions" else [sel_region]

    # Dropdown 4: State (dynamically narrowed by Region)
    state_pool = agg_txn if not regions_filter else agg_txn[agg_txn["region"].isin(regions_filter)]
    state_options = ["All States / UTs"] + sorted(state_pool["state_name"].unique().tolist())
    sel_state = st.selectbox("4. State / Union Territory", state_options, index=0)
    states_filter = None if sel_state == "All States / UTs" else [sel_state]

    # Dropdown 5: District (dynamically narrowed by Region/State)
    dist_pool = map_txn.copy()
    if regions_filter:
        dist_pool = dist_pool[dist_pool["region"].isin(regions_filter)]
    if states_filter:
        dist_pool = dist_pool[dist_pool["state_name"].isin(states_filter)]
    district_options = ["All Districts"] + sorted(dist_pool["district_name"].unique().tolist())
    sel_district = st.selectbox("5. District Drill-Down", district_options, index=0)
    districts_filter = None if sel_district == "All Districts" else [sel_district]

    # Dropdown 6: Transaction Category
    cat_options = ["All Categories"] + sorted(agg_txn["trans_type"].unique().tolist())
    sel_category = st.selectbox("6. Transaction Category", cat_options, index=0)
    cats_filter = None if sel_category == "All Categories" else [sel_category]

    # Dropdown 7: Smartphone Brand
    brand_options = ["All Brands"] + sorted(agg_usr["brand"].unique().tolist())
    sel_brand = st.selectbox("7. Smartphone Brand (OEM)", brand_options, index=0)
    brands_filter = None if sel_brand == "All Brands" else [sel_brand]

    # Dropdown 8: Unit / Scale Format
    scale_options = [
        "Auto (Indian Units)",
        "Crores (₹ Cr)",
        "Lakhs (₹ L)",
        "Billions (₹ B)",
        "Trillions (₹ T)",
    ]
    sel_scale = st.selectbox("8. Display Unit Scale", scale_options, index=0)

    st.divider()
    st.caption(
        "📌 **Data Note:** Registered user counts are cumulative snapshots (evaluated at the latest quarter in the active filter). "
        "Smartphone brand telemetry spans 2018-Q1 to 2022-Q1."
    )

# ---------------------------------------------------------------------------
# Hero Header + 4 Analytical View Dropdowns (Total: 12+ Dropdowns!)
# ---------------------------------------------------------------------------
active_pills = [
    f"Year: {sel_year}",
    f"Quarter: {sel_quarter}",
    f"Region: {sel_region}",
    f"State: {sel_state}",
    f"District: {sel_district}",
    f"Category: {sel_category}",
    f"Brand: {sel_brand}",
]
pills_html = "".join(f'<span class="filter-pill">{p}</span>' for p in active_pills)

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">PhonePe Pulse — Fintech Geo-Visualization & Growth Command Center</div>
        <p class="hero-sub">
            Interactive multi-dimensional intelligence across India's 36 States/UTs, 723 Districts, 5 Payment Categories, and 20 Device OEMs (2018–2022).
            Every chart includes a dynamically computed <strong>Graph Insight</strong> and <strong>Business Recommendation</strong>.
        </p>
        <div class="pill-row">{pills_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Command Bar Dropdowns 9–12
cmd1, cmd2, cmd3, cmd4 = st.columns([1.3, 1.15, 1.0, 0.85])
METRIC_OPTIONS = {
    "Transaction Value (₹)": "amount",
    "Transaction Volume (Count)": "trans_counts",
    "Registered Users": "registered_users",
    "Avg Ticket Size (₹)": "avg_ticket",
    "Txns per Registered User": "txns_per_user",
    "Period CAGR (%)": "cagr_pct",
}
with cmd1:
    sel_metric_label = st.selectbox("9. Primary Geo & Ranking Metric", list(METRIC_OPTIONS.keys()), index=0)
    sel_metric_col = METRIC_OPTIONS[sel_metric_label]
with cmd2:
    sel_map_mode = st.selectbox(
        "10. Geo Map Visualization Layer",
        ["Choropleth State Map", "Bubble Intensity Geo Layer"],
        index=0,
    )
with cmd3:
    sel_palette = st.selectbox(
        "11. Color Theme Palette",
        ["PhonePe Royal", "Electric Cyber", "Emerald Surge", "Sunset Gold"],
        index=0,
    )
with cmd4:
    sel_top_n_label = st.selectbox("12. Top-N Ranking Limit", ["Top 10", "Top 5", "Top 15", "Top 20"], index=0)
    top_n = int(sel_top_n_label.replace("Top ", ""))

# ---------------------------------------------------------------------------
# Apply Filters Across Datasets
# ---------------------------------------------------------------------------
agg_txn_f = apply_filters(
    agg_txn,
    years=years_filter,
    quarters=quarters_filter,
    regions=regions_filter,
    states=states_filter,
    trans_types=cats_filter,
)
map_txn_f = apply_filters(
    map_txn,
    years=years_filter,
    quarters=quarters_filter,
    regions=regions_filter,
    states=states_filter,
    districts=districts_filter,
)
map_usr_f = apply_filters(
    map_usr,
    years=years_filter,
    quarters=quarters_filter,
    regions=regions_filter,
    states=states_filter,
    districts=districts_filter,
)
agg_usr_f = apply_filters(
    agg_usr,
    years=years_filter,
    quarters=quarters_filter,
    regions=regions_filter,
    states=states_filter,
    brands=brands_filter,
)
top_txn_f = apply_filters(
    top_txn,
    years=years_filter,
    quarters=quarters_filter,
    regions=regions_filter,
    states=states_filter,
    districts=districts_filter,
)
top_usr_f = apply_filters(
    top_usr,
    years=years_filter,
    quarters=quarters_filter,
    regions=regions_filter,
    states=states_filter,
    districts=districts_filter,
)

use_district_source = districts_filter is not None and cats_filter is None
if districts_filter is not None and cats_filter is not None:
    st.info(
        "Note: District-level CSVs do not split by Payment Category (`trans_type`). "
        "State & Category metrics reflect your selected category; District charts reflect your selected district."
    )

# ---------------------------------------------------------------------------
# Executive KPI Ribbon (6 Cards)
# ---------------------------------------------------------------------------
kpis = compute_kpis(agg_txn_f, map_txn_f, map_usr_f, use_district_source=use_district_source)

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    st.markdown(
        render_kpi_card(
            "Total Transaction Value",
            format_inr(kpis["total_amount"], sel_scale),
            f"▲ {kpis['yoy_amt_growth']:,.1f}% ({kpis['yoy_label']})",
            accent="",
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        render_kpi_card(
            "Transaction Volume",
            format_count(kpis["total_count"], sel_scale),
            f"Compound Growth: {kpis['txn_cagr']:,.1f}% / yr",
            accent="cyan",
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        render_kpi_card(
            f"Registered Users ({kpis['latest_yq_label']})",
            format_count(kpis["latest_users"], sel_scale),
            f"▲ +{kpis['user_growth_pct']:,.1f}% across selected span",
            accent="emerald",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        render_kpi_card(
            "Avg Ticket Size",
            f"₹{kpis['avg_ticket']:,.0f}",
            "Value per completed txn",
            accent="amber",
            neutral=True,
        ),
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        render_kpi_card(
            "User Engagement",
            f"{kpis['txns_per_user']:,.1f} txns",
            f"Per registered user ({kpis['latest_yq_label']})",
            accent="pink",
            neutral=True,
        ),
        unsafe_allow_html=True,
    )
with k6:
    st.markdown(
        render_kpi_card(
            "Commercial Monetization",
            f"{kpis['commercial_share']:,.1f}%",
            "Merchant + Financial Services share",
            accent="indigo",
            neutral=True,
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

state_summary = build_state_summary(
    agg_txn_f, map_txn_f, map_usr_f, centroids, use_district_source=use_district_source
)

# ---------------------------------------------------------------------------
# 5 Analytical Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🗺️ Geo-Spatial Intelligence",
        "📈 Growth, CAGR & Seasonality",
        "💳 Payment Categories & Ticket Mix",
        "🏙️ Top Districts & User Penetration",
        "📱 Device Ecosystem & Data Explorer",
    ]
)

# ========================= TAB 1: GEO-SPATIAL ==============================
with tab1:
    col_map, col_bar = st.columns([1.28, 1.0], gap="medium")
    with col_map:
        geo_fig = build_india_geo_map(
            state_summary,
            geojson,
            sel_metric_col,
            sel_metric_label,
            sel_map_mode,
            sel_palette,
            sel_scale,
        )
        st.plotly_chart(geo_fig, width="stretch")
    with col_bar:
        bar_fig = build_top_states_bar(
            state_summary,
            sel_metric_col,
            sel_metric_label,
            top_n,
            sel_palette,
            sel_scale,
        )
        st.plotly_chart(bar_fig, width="stretch")

    ins1, rec1 = insight_geo_and_top_states(state_summary, sel_metric_col, sel_metric_label, sel_scale)
    render_insight_and_recommendation(ins1, rec1)

    tree_fig = build_regional_treemap(
        state_summary, sel_metric_col, sel_metric_label, sel_palette, sel_scale
    )
    st.plotly_chart(tree_fig, width="stretch")
    ins2, rec2 = insight_regional_treemap(state_summary, sel_metric_col, sel_metric_label, sel_scale)
    render_insight_and_recommendation(ins2, rec2)

# ========================= TAB 2: GROWTH & CAGR ============================
with tab2:
    g_col1, g_col2, _ = st.columns([1.0, 1.1, 2.0])
    with g_col1:
        sel_granularity = st.selectbox("Time Series Granularity", ["Quarterly", "Yearly"], index=0)
    with g_col2:
        sel_growth_mode = st.selectbox("Growth Rate Formula", ["YoY Growth (%)", "QoQ Growth (%)"], index=0)

    txn_for_ts = map_txn_f if use_district_source else agg_txn_f
    ts_fig, ts_df = build_growth_trajectory_chart(txn_for_ts, sel_granularity, sel_growth_mode, sel_scale)
    st.plotly_chart(ts_fig, width="stretch")
    ins3, rec3 = insight_growth_trajectory(ts_df, sel_granularity, sel_scale)
    render_insight_and_recommendation(ins3, rec3)

    quad_fig = build_cagr_quadrant_chart(state_summary, sel_scale)
    st.plotly_chart(quad_fig, width="stretch")
    ins4, rec4 = insight_quadrant_cagr(state_summary, sel_scale)
    render_insight_and_recommendation(ins4, rec4)

    heat_fig, heat_df = build_seasonality_heatmap(txn_for_ts, sel_palette, sel_scale)
    st.plotly_chart(heat_fig, width="stretch")
    ins5, rec5 = insight_seasonality_heatmap(heat_df, sel_scale)
    render_insight_and_recommendation(ins5, rec5)

# ========================= TAB 3: CATEGORIES ===============================
with tab3:
    c_col1, _ = st.columns([1.1, 2.5])
    with c_col1:
        sel_cat_mode = st.selectbox(
            "Category Trend Display",
            ["100% Mix Shift (%)", "Absolute Volume (Crores)"],
            index=0,
        )

    cat_fig = build_category_mix_chart(agg_txn_f, normalized=("100%" in sel_cat_mode), scale_mode=sel_scale)
    st.plotly_chart(cat_fig, width="stretch")
    ins6, rec6 = insight_category_mix(agg_txn_f, sel_scale)
    render_insight_and_recommendation(ins6, rec6)

    tkt_fig = build_ticket_vs_volume_chart(agg_txn_f, sel_scale)
    st.plotly_chart(tkt_fig, width="stretch")
    ins7, rec7 = insight_ticket_vs_volume(agg_txn_f)
    render_insight_and_recommendation(ins7, rec7)

# ========================= TAB 4: DISTRICTS & TOP USERS ====================
with tab4:
    dist_fig, _ = build_top_districts_charts(map_txn_f, map_usr_f, top_n, sel_scale)
    st.plotly_chart(dist_fig, width="stretch")
    ins8, rec8 = insight_top_districts(map_txn_f, map_usr_f, top_n, sel_scale)
    render_insight_and_recommendation(ins8, rec8)

    scat_fig, dist_merged = build_district_scatter(map_txn_f, map_usr_f, sel_palette, sel_scale)
    st.plotly_chart(scat_fig, width="stretch")
    ins9, rec9 = insight_district_penetration(dist_merged)
    render_insight_and_recommendation(ins9, rec9)

    with st.expander("🏆 View Verified Top-Performing Districts Dataset (`top_transaction.csv` & `top_user.csv`)"):
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Top Transaction Districts (Aggregated over Active Filter)**")
            if not top_txn_f.empty:
                t_tbl = (
                    top_txn_f.groupby(["state_name", "district_name"], as_index=False)[["trans_counts", "amount"]]
                    .sum()
                    .sort_values("amount", ascending=False)
                    .head(25)
                )
                t_tbl["Formatted Value"] = [format_inr(v, sel_scale) for v in t_tbl["amount"]]
                t_tbl["Formatted Txns"] = [format_count(v, sel_scale) for v in t_tbl["trans_counts"]]
                st.dataframe(
                    t_tbl[["state_name", "district_name", "Formatted Value", "Formatted Txns"]].rename(
                        columns={"state_name": "State", "district_name": "District"}
                    ),
                    width="stretch",
                    hide_index=True,
                )
        with t2:
            st.markdown("**Top Registered User Districts (Latest Active Quarter)**")
            if not top_usr_f.empty:
                lyq = int(top_usr_f["yq_num"].max())
                u_tbl = (
                    top_usr_f[top_usr_f["yq_num"] == lyq]
                    .groupby(["state_name", "district_name"], as_index=False)["registered_user_counts"]
                    .sum()
                    .sort_values("registered_user_counts", ascending=False)
                    .head(25)
                )
                u_tbl["Registered Users"] = [format_count(v, sel_scale) for v in u_tbl["registered_user_counts"]]
                st.dataframe(
                    u_tbl[["state_name", "district_name", "Registered Users"]].rename(
                        columns={"state_name": "State", "district_name": "District"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

# ========================= TAB 5: BRANDS & EXPLORER ========================
with tab5:
    if agg_usr_f.empty:
        st.warning(
            "Smartphone brand telemetry in PhonePe Pulse is available from **2018-Q1 through 2022-Q1**. "
            "Your current filter (`2022` with Q2/Q3/Q4) has no brand rows — select All Quarters or Q1 to inspect device mix."
        )
    b_col1, b_col2 = st.columns([1.0, 1.25], gap="medium")
    fig_brand_bar, fig_brand_evo = build_brand_charts(agg_usr_f, top_n, sel_scale)
    with b_col1:
        st.plotly_chart(fig_brand_bar, width="stretch")
    with b_col2:
        st.plotly_chart(fig_brand_evo, width="stretch")

    ins10, rec10 = insight_brand_ecosystem(agg_usr_f, sel_scale)
    render_insight_and_recommendation(ins10, rec10)

    st.markdown("### 📑 Merged State Intelligence Table & Export")
    if not state_summary.empty:
        export_df = state_summary[
            [
                "state_name",
                "region",
                "amount",
                "trans_counts",
                "registered_users",
                "avg_ticket",
                "txns_per_user",
                "cagr_pct",
                "yoy_growth_pct",
            ]
        ].rename(
            columns={
                "state_name": "State / UT",
                "region": "Region",
                "amount": "Transaction Amount (INR)",
                "trans_counts": "Transaction Count",
                "registered_users": "Registered Users (Latest Qtr)",
                "avg_ticket": "Avg Ticket Size (INR)",
                "txns_per_user": "Txns per User",
                "cagr_pct": "Period CAGR (%)",
                "yoy_growth_pct": "Latest YoY Growth (%)",
            }
        )
        st.dataframe(
            export_df.style.format(
                {
                    "Transaction Amount (INR)": "{:,.0f}",
                    "Transaction Count": "{:,.0f}",
                    "Registered Users (Latest Qtr)": "{:,.0f}",
                    "Avg Ticket Size (INR)": "₹{:,.0f}",
                    "Txns per User": "{:,.2f}",
                    "Period CAGR (%)": "{:,.1f}%",
                    "Latest YoY Growth (%)": "{:,.1f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered State Summary CSV",
            data=csv_bytes,
            file_name="phonepe_pulse_filtered_summary.csv",
            mime="text/csv",
        )
