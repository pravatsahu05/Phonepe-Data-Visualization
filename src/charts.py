"""
Plotly visualization builders for the PhonePe Pulse Fintech Analytics Dashboard.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_loader import format_count, format_inr

COLOR_SCALES: dict[str, list[str]] = {
    "PhonePe Royal": ["#190A33", "#4C1D95", "#7C3AED", "#A855F7", "#E879F9"],
    "Electric Cyber": ["#0A192F", "#1E3A8A", "#2563EB", "#06B6D4", "#67E8F9"],
    "Emerald Surge": ["#06281E", "#065F46", "#059669", "#10B981", "#6EE7B7"],
    "Sunset Gold": ["#2E101E", "#7C2D12", "#EA580C", "#F59E0B", "#FDE047"],
}

CATEGORY_COLORS: dict[str, str] = {
    "Peer-to-peer payments": "#8B5CF6",
    "Merchant payments": "#06B6D4",
    "Recharge & bill payments": "#10B981",
    "Financial Services": "#F59E0B",
    "Others": "#EC4899",
}

BRAND_COLORS: list[str] = [
    "#8B5CF6",
    "#06B6D4",
    "#10B981",
    "#F59E0B",
    "#EC4899",
    "#3B82F6",
    "#A855F7",
    "#14B8A6",
    "#F97316",
    "#64748B",
]


def _apply_base_layout(fig: go.Figure, height: int = 440, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=16, r=16, t=46 if title else 22, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 22, 41, 0.45)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
        title=dict(
            text=title or "",
            font=dict(size=15, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        )
        if title
        else None,
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.55)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
            font=dict(size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#7C3AED",
            font=dict(color="#F8FAFC", size=12),
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.09)", zerolinecolor="rgba(148, 163, 184, 0.15)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.09)", zerolinecolor="rgba(148, 163, 184, 0.15)")
    return fig


def _format_metric_series(series: pd.Series, metric_col: str, scale_mode: str) -> list[str]:
    if "amount" in metric_col:
        return [format_inr(v, scale_mode) for v in series]
    if "ticket" in metric_col:
        return [f"₹{v:,.0f}" for v in series]
    if "cagr" in metric_col or "growth" in metric_col:
        return [f"{v:,.1f}%" for v in series]
    if "txns_per_user" in metric_col:
        return [f"{v:,.1f} txns/user" for v in series]
    return [format_count(v, scale_mode) for v in series]


def build_india_geo_map(
    state_df: pd.DataFrame,
    geojson: dict[str, Any],
    metric_col: str,
    metric_label: str,
    map_mode: str,
    palette_name: str,
    scale_mode: str,
) -> go.Figure:
    if state_df.empty:
        fig = go.Figure()
        return _apply_base_layout(fig, height=520, title="India Geo-Spatial Map (No matching records)")

    df = state_df.copy()
    df["metric_fmt"] = _format_metric_series(df[metric_col], metric_col, scale_mode)
    df["amt_fmt"] = [format_inr(v, scale_mode) for v in df["amount"]]
    df["cnt_fmt"] = [format_count(v, scale_mode) for v in df["trans_counts"]]
    df["usr_fmt"] = [format_count(v, scale_mode) for v in df["registered_users"]]
    color_seq = COLOR_SCALES.get(palette_name, COLOR_SCALES["PhonePe Royal"])

    if map_mode == "Choropleth State Map":
        fig = px.choropleth(
            df,
            geojson=geojson,
            locations="state_name",
            featureidkey="properties.ST_NM",
            color=metric_col,
            color_continuous_scale=color_seq,
            custom_data=["state_name", "region", "metric_fmt", "amt_fmt", "cnt_fmt", "usr_fmt", "avg_ticket", "cagr_pct"],
        )
        fig.update_traces(
            marker_line_color="rgba(226, 232, 240, 0.35)",
            marker_line_width=0.8,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                f"<b>{metric_label}:</b> %{{customdata[2]}}<br>"
                "Txn Value: %{customdata[3]}<br>"
                "Txn Volume: %{customdata[4]}<br>"
                "Registered Users: %{customdata[5]}<br>"
                "Avg Ticket: ₹%{customdata[6]:,.0f}<br>"
                "Period CAGR: %{customdata[7]:,.1f}%<extra></extra>"
            ),
        )
    else:
        # Bubble Intensity Geo Layer over India outline
        fig = go.Figure()
        # Base subtle polygon outline
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=df["state_name"],
                z=[1] * len(df),
                featureidkey="properties.ST_NM",
                colorscale=[[0, "rgba(30, 41, 59, 0.55)"], [1, "rgba(30, 41, 59, 0.55)"]],
                showscale=False,
                marker_line_color="rgba(148, 163, 184, 0.35)",
                marker_line_width=0.7,
                hoverinfo="skip",
            )
        )
        vals = df[metric_col].clip(lower=0)
        max_v = float(vals.max()) if float(vals.max()) > 0 else 1.0
        sizes = 10 + 38 * np.sqrt(vals / max_v)
        fig.add_trace(
            go.Scattergeo(
                lat=df["lat"],
                lon=df["lon"],
                mode="markers",
                marker=dict(
                    size=sizes,
                    color=df[metric_col],
                    colorscale=color_seq,
                    showscale=True,
                    colorbar=dict(title=metric_label, thickness=12, len=0.7),
                    line=dict(width=1.2, color="#F8FAFC"),
                    opacity=0.88,
                ),
                customdata=np.stack(
                    [
                        df["state_name"],
                        df["region"],
                        df["metric_fmt"],
                        df["amt_fmt"],
                        df["cnt_fmt"],
                        df["usr_fmt"],
                        df["avg_ticket"],
                        df["cagr_pct"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    f"<b>{metric_label}:</b> %{{customdata[2]}}<br>"
                    "Txn Value: %{customdata[3]}<br>"
                    "Txn Volume: %{customdata[4]}<br>"
                    "Registered Users: %{customdata[5]}<br>"
                    "Avg Ticket: ₹%{customdata[6]:,.0f}<br>"
                    "Period CAGR: %{customdata[7]:,.1f}%<extra></extra>"
                ),
                name="States",
            )
        )

    fig.update_geos(
        fitbounds="locations",
        visible=False,
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        coloraxis_colorbar=dict(
            title=dict(text=metric_label, font=dict(size=11)),
            thickness=12,
            len=0.72,
            bgcolor="rgba(15,23,42,0.4)",
        )
    )
    return _apply_base_layout(fig, height=530, title=f"India Geo-Spatial Pulse — {metric_label}")


def build_top_states_bar(
    state_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    top_n: int,
    palette_name: str,
    scale_mode: str,
) -> go.Figure:
    if state_df.empty:
        return _apply_base_layout(go.Figure(), height=530, title="Top States Ranking")

    top_df = state_df.sort_values(metric_col, ascending=False).head(top_n).copy()
    top_df = top_df.iloc[::-1]  # reverse for horizontal bar top-down
    top_df["lbl"] = _format_metric_series(top_df[metric_col], metric_col, scale_mode)
    color_seq = COLOR_SCALES.get(palette_name, COLOR_SCALES["PhonePe Royal"])

    fig = px.bar(
        top_df,
        x=metric_col,
        y="state_name",
        orientation="h",
        color=metric_col,
        color_continuous_scale=color_seq,
        text="lbl",
        custom_data=["region", "avg_ticket", "cagr_pct"],
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b> (%{customdata[0]})<br>"
            f"{metric_label}: %{{text}}<br>"
            "Avg Ticket: ₹%{customdata[1]:,.0f}<br>"
            "Period CAGR: %{customdata[2]:,.1f}%<extra></extra>"
        ),
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(title=metric_label, showticklabels=False)
    fig.update_yaxes(title="")
    return _apply_base_layout(fig, height=530, title=f"Top {min(top_n, len(top_df))} States/UTs by {metric_label}")


def build_regional_treemap(
    state_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    palette_name: str,
    scale_mode: str,
) -> go.Figure:
    if state_df.empty:
        return _apply_base_layout(go.Figure(), height=430, title="Regional Hierarchy Treemap")

    df = state_df[state_df[metric_col] > 0].copy()
    if df.empty:
        return _apply_base_layout(go.Figure(), height=430, title="Regional Hierarchy Treemap")

    df["metric_fmt"] = _format_metric_series(df[metric_col], metric_col, scale_mode)
    color_seq = COLOR_SCALES.get(palette_name, COLOR_SCALES["PhonePe Royal"])
    size_col = metric_col if metric_col in ("amount", "trans_counts", "registered_users") else "amount"
    df["size_val"] = df[size_col].clip(lower=1.0)

    fig = px.treemap(
        df,
        path=[px.Constant("All India"), "region", "state_name"],
        values="size_val",
        color=metric_col,
        color_continuous_scale=color_seq,
        custom_data=["metric_fmt", "cagr_pct", "avg_ticket"],
    )
    fig.update_traces(
        textinfo="label+percent parent",
        hovertemplate=(
            "<b>%{label}</b><br>"
            f"{metric_label}: %{{customdata[0]}}<br>"
            "Period CAGR: %{customdata[1]:,.1f}%<br>"
            "Avg Ticket: ₹%{customdata[2]:,.0f}<extra></extra>"
        ),
    )
    fig.update_layout(coloraxis_colorbar=dict(title=metric_label, thickness=12))
    return _apply_base_layout(fig, height=430, title=f"Regional & State Footprint Hierarchy — {metric_label}")


def build_growth_trajectory_chart(
    agg_txn_f: pd.DataFrame,
    granularity: str,
    growth_mode: str,
    scale_mode: str,
) -> tuple[go.Figure, pd.DataFrame]:
    if agg_txn_f.empty:
        return _apply_base_layout(go.Figure(), height=440, title="Growth Trajectory"), pd.DataFrame()

    if granularity == "Yearly":
        ts = (
            agg_txn_f.groupby("year", as_index=False)[["amount", "trans_counts"]]
            .sum()
            .sort_values("year")
        )
        ts["period"] = ts["year"].astype(str)
        ts["sort_key"] = ts["year"]
        ts["growth_pct"] = ts["amount"].pct_change() * 100.0
        growth_label = "YoY Value Growth (%)"
    else:
        ts = (
            agg_txn_f.groupby(["yq_num", "yq", "year", "quarter"], as_index=False)[["amount", "trans_counts"]]
            .sum()
            .sort_values("yq_num")
        )
        ts["period"] = ts["yq"]
        ts["sort_key"] = ts["yq_num"]
        if "YoY" in growth_mode:
            ts["growth_pct"] = ts["amount"].pct_change(4) * 100.0
            growth_label = "YoY Value Growth (%)"
        else:
            ts["growth_pct"] = ts["amount"].pct_change() * 100.0
            growth_label = "QoQ Value Growth (%)"

    ts["amt_fmt"] = [format_inr(v, scale_mode) for v in ts["amount"]]
    ts["cnt_fmt"] = [format_count(v, scale_mode) for v in ts["trans_counts"]]
    ts["avg_ticket"] = np.where(ts["trans_counts"] > 0, ts["amount"] / ts["trans_counts"], 0.0)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=ts["period"],
            y=ts["amount"] / 1e7,
            name="Txn Value (₹ Cr)",
            marker=dict(
                color=ts["amount"],
                colorscale=[[0, "#4C1D95"], [0.5, "#7C3AED"], [1, "#06B6D4"]],
                line=dict(width=0),
            ),
            customdata=np.stack([ts["amt_fmt"], ts["cnt_fmt"], ts["avg_ticket"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Txn Value: %{customdata[0]}<br>"
                "Txn Volume: %{customdata[1]}<br>"
                "Avg Ticket: ₹%{customdata[2]:,.0f}<extra></extra>"
            ),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts["period"],
            y=ts["growth_pct"],
            name=growth_label,
            mode="lines+markers",
            line=dict(color="#10B981", width=3),
            marker=dict(size=8, color="#34D399", line=dict(width=1.5, color="#064E3B")),
            hovertemplate="<b>%{x}</b><br>" + growth_label + ": %{y:,.1f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Transaction Value (₹ Crores)", secondary_y=False)
    fig.update_yaxes(title_text=growth_label, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Period")
    return _apply_base_layout(fig, height=450, title=f"Transaction Scale & {growth_label} ({granularity})"), ts


def build_cagr_quadrant_chart(state_df: pd.DataFrame, scale_mode: str) -> go.Figure:
    valid = state_df[(state_df["amount"] > 0) & (state_df["cagr_pct"].notna())].copy()
    if len(valid) < 2:
        return _apply_base_layout(go.Figure(), height=450, title="State Scale vs CAGR Quadrant")

    valid["amt_cr"] = valid["amount"] / 1e7
    valid["amt_fmt"] = [format_inr(v, scale_mode) for v in valid["amount"]]
    valid["usr_fmt"] = [format_count(v, scale_mode) for v in valid["registered_users"]]
    med_x = float(valid["amt_cr"].median())
    med_y = float(valid["cagr_pct"].median())

    def _quadrant(row: pd.Series) -> str:
        if row["amt_cr"] >= med_x and row["cagr_pct"] >= med_y:
            return "Scale Leaders"
        if row["amt_cr"] < med_x and row["cagr_pct"] >= med_y:
            return "High-Growth Challengers"
        if row["amt_cr"] >= med_x and row["cagr_pct"] < med_y:
            return "Mature Hubs"
        return "Emerging Frontiers"

    valid["quadrant"] = valid.apply(_quadrant, axis=1)
    quad_colors = {
        "Scale Leaders": "#10B981",
        "High-Growth Challengers": "#06B6D4",
        "Mature Hubs": "#8B5CF6",
        "Emerging Frontiers": "#F59E0B",
    }

    fig = px.scatter(
        valid,
        x="amt_cr",
        y="cagr_pct",
        size=np.maximum(valid["registered_users"], 1e4),
        color="quadrant",
        color_discrete_map=quad_colors,
        text="state_name",
        size_max=44,
        custom_data=["state_name", "region", "amt_fmt", "usr_fmt", "avg_ticket"],
    )
    fig.update_traces(
        textposition="top center",
        textfont=dict(size=9.5, color="#CBD5E1"),
        marker=dict(line=dict(width=1, color="#0F172A"), opacity=0.88),
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Txn Value: %{customdata[2]}<br>"
            "CAGR: %{y:,.1f}%<br>"
            "Registered Users: %{customdata[3]}<br>"
            "Avg Ticket: ₹%{customdata[4]:,.0f}<extra></extra>"
        ),
    )
    fig.add_vline(x=med_x, line_dash="dash", line_color="rgba(248, 250, 252, 0.35)")
    fig.add_hline(y=med_y, line_dash="dash", line_color="rgba(248, 250, 252, 0.35)")
    fig.update_xaxes(title="Cumulative Transaction Value (₹ Crores, log scale)", type="log")
    fig.update_yaxes(title="Compound Annual Growth Rate (CAGR %)")
    return _apply_base_layout(fig, height=470, title="Strategic Growth Matrix — State Scale vs CAGR %")


def build_seasonality_heatmap(agg_txn_f: pd.DataFrame, palette_name: str, scale_mode: str) -> tuple[go.Figure, pd.DataFrame]:
    if agg_txn_f.empty:
        return _apply_base_layout(go.Figure(), height=380, title="Quarterly Seasonality Matrix"), pd.DataFrame()

    heat = agg_txn_f.groupby(["year", "quarter"], as_index=False)[["amount", "trans_counts"]].sum()
    pivot_val = heat.pivot(index="year", columns="quarter", values="amount").fillna(0.0)
    pivot_cr = pivot_val / 1e7
    text_grid = pivot_val.map(lambda v: format_inr(v, scale_mode) if v > 0 else "-")

    color_seq = COLOR_SCALES.get(palette_name, COLOR_SCALES["PhonePe Royal"])
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_cr.values,
            x=[f"Q{int(c)}" for c in pivot_cr.columns],
            y=[str(int(y)) for y in pivot_cr.index],
            colorscale=color_seq,
            text=text_grid.values,
            texttemplate="%{text}",
            textfont=dict(size=11),
            hovertemplate="Year %{y} | %{x}<br>Txn Value: %{text}<extra></extra>",
            colorbar=dict(title="₹ Crores", thickness=12),
        )
    )
    fig.update_xaxes(title="Quarter")
    fig.update_yaxes(title="Year", autorange="reversed")
    return _apply_base_layout(fig, height=370, title="Quarterly Seasonality & Throughput Heatmap"), heat


def build_category_mix_chart(agg_txn_f: pd.DataFrame, normalized: bool, scale_mode: str) -> go.Figure:
    if agg_txn_f.empty:
        return _apply_base_layout(go.Figure(), height=440, title="Transaction Category Evolution")

    cat_ts = (
        agg_txn_f.groupby(["yq_num", "yq", "trans_type"], as_index=False)[["amount", "trans_counts"]]
        .sum()
        .sort_values("yq_num")
    )
    if normalized:
        totals = cat_ts.groupby("yq")["trans_counts"].transform("sum")
        cat_ts["plot_val"] = np.where(totals > 0, (cat_ts["trans_counts"] / totals) * 100.0, 0.0)
        y_title = "Share of Transaction Volume (%)"
    else:
        cat_ts["plot_val"] = cat_ts["trans_counts"] / 1e7
        y_title = "Transaction Volume (Crores)"

    cat_ts["amt_fmt"] = [format_inr(v, scale_mode) for v in cat_ts["amount"]]
    cat_ts["cnt_fmt"] = [format_count(v, scale_mode) for v in cat_ts["trans_counts"]]

    fig = px.area(
        cat_ts,
        x="yq",
        y="plot_val",
        color="trans_type",
        color_discrete_map=CATEGORY_COLORS,
        custom_data=["trans_type", "amt_fmt", "cnt_fmt"],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{x})<br>"
            "Volume: %{customdata[2]}<br>"
            "Value: %{customdata[1]}<extra></extra>"
        )
    )
    fig.update_xaxes(title="Quarter")
    fig.update_yaxes(title=y_title)
    mode_lbl = "100% Mix Shift" if normalized else "Absolute Volume"
    return _apply_base_layout(fig, height=440, title=f"Payment Category Evolution ({mode_lbl})")


def build_ticket_vs_volume_chart(agg_txn_f: pd.DataFrame, scale_mode: str) -> go.Figure:
    if agg_txn_f.empty:
        return _apply_base_layout(go.Figure(), height=430, title="Category Ticket Size vs Volume")

    g = agg_txn_f.groupby("trans_type", as_index=False)[["amount", "trans_counts"]].sum()
    g["avg_ticket"] = np.where(g["trans_counts"] > 0, g["amount"] / g["trans_counts"], 0.0)
    g["cnt_cr"] = g["trans_counts"] / 1e7
    g["amt_fmt"] = [format_inr(v, scale_mode) for v in g["amount"]]
    g["cnt_fmt"] = [format_count(v, scale_mode) for v in g["trans_counts"]]

    fig = px.scatter(
        g,
        x="cnt_cr",
        y="avg_ticket",
        size=np.maximum(g["amount"], 1e6),
        color="trans_type",
        color_discrete_map=CATEGORY_COLORS,
        text="trans_type",
        size_max=55,
        custom_data=["amt_fmt", "cnt_fmt"],
    )
    fig.update_traces(
        textposition="top center",
        marker=dict(line=dict(width=1.5, color="#F8FAFC"), opacity=0.9),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Volume: %{customdata[1]}<br>"
            "Value: %{customdata[0]}<br>"
            "Avg Ticket Size: ₹%{y:,.0f}<extra></extra>"
        ),
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Transaction Volume (Crores)")
    fig.update_yaxes(title="Average Ticket Size (₹)")
    return _apply_base_layout(fig, height=430, title="Category Monetization Matrix — Volume vs Ticket Size")


def build_top_districts_charts(
    map_txn_f: pd.DataFrame,
    map_usr_f: pd.DataFrame,
    top_n: int,
    scale_mode: str,
) -> tuple[go.Figure, pd.DataFrame]:
    if map_txn_f.empty:
        return _apply_base_layout(go.Figure(), height=470, title="Top Districts Leaderboard"), pd.DataFrame()

    d_txn = (
        map_txn_f.groupby(["state_name", "district_name"], as_index=False)[["amount", "trans_counts"]]
        .sum()
        .sort_values("amount", ascending=False)
    )
    d_txn["label"] = d_txn["district_name"] + " (" + d_txn["state_name"].str[:3].str.upper() + ")"
    top_t = d_txn.head(top_n).iloc[::-1].copy()
    top_t["amt_fmt"] = [format_inr(v, scale_mode) for v in top_t["amount"]]
    top_t["cnt_fmt"] = [format_count(v, scale_mode) for v in top_t["trans_counts"]]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Top {min(top_n, len(top_t))} Districts by Txn Value", f"Top {top_n} Districts by Registered Users"),
        horizontal_spacing=0.18,
    )
    fig.add_trace(
        go.Bar(
            x=top_t["amount"] / 1e7,
            y=top_t["label"],
            orientation="h",
            text=top_t["amt_fmt"],
            textposition="outside",
            marker=dict(color=top_t["amount"], colorscale=[[0, "#4C1D95"], [1, "#06B6D4"]]),
            customdata=np.stack([top_t["state_name"], top_t["cnt_fmt"]], axis=-1),
            hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>Value: %{text}<br>Volume: %{customdata[1]}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    if not map_usr_f.empty:
        latest_yq = int(map_usr_f["yq_num"].max())
        d_usr = (
            map_usr_f[map_usr_f["yq_num"] == latest_yq]
            .groupby(["state_name", "district_name"], as_index=False)["registered_user_counts"]
            .sum()
            .sort_values("registered_user_counts", ascending=False)
        )
        d_usr["label"] = d_usr["district_name"] + " (" + d_usr["state_name"].str[:3].str.upper() + ")"
        top_u = d_usr.head(top_n).iloc[::-1].copy()
        top_u["usr_fmt"] = [format_count(v, scale_mode) for v in top_u["registered_user_counts"]]
        fig.add_trace(
            go.Bar(
                x=top_u["registered_user_counts"] / 1e5,
                y=top_u["label"],
                orientation="h",
                text=top_u["usr_fmt"],
                textposition="outside",
                marker=dict(color=top_u["registered_user_counts"], colorscale=[[0, "#065F46"], [1, "#34D399"]]),
                customdata=top_u["state_name"],
                hovertemplate="<b>%{y}</b> (%{customdata})<br>Registered Users: %{text}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(showticklabels=False)
    return _apply_base_layout(fig, height=max(440, min(top_n, 20) * 32 + 100)), d_txn


def build_district_scatter(
    map_txn_f: pd.DataFrame,
    map_usr_f: pd.DataFrame,
    palette_name: str,
    scale_mode: str,
) -> tuple[go.Figure, pd.DataFrame]:
    if map_txn_f.empty or map_usr_f.empty:
        return _apply_base_layout(go.Figure(), height=450, title="District Penetration vs Engagement"), pd.DataFrame()

    latest_yq = int(map_usr_f["yq_num"].max())
    d_usr = (
        map_usr_f[map_usr_f["yq_num"] == latest_yq]
        .groupby(["state_name", "district_name", "region"], as_index=False)["registered_user_counts"]
        .sum()
        .rename(columns={"registered_user_counts": "registered_users"})
    )
    d_txn_latest = (
        map_txn_f[map_txn_f["yq_num"] == latest_yq]
        .groupby(["state_name", "district_name"], as_index=False)[["trans_counts", "amount"]]
        .sum()
    )
    merged = d_usr.merge(d_txn_latest, on=["state_name", "district_name"], how="inner")
    merged = merged[(merged["registered_users"] > 0) & (merged["trans_counts"] > 0)].copy()
    if merged.empty:
        return _apply_base_layout(go.Figure(), height=450, title="District Penetration vs Engagement"), merged

    merged["txns_per_user"] = merged["trans_counts"] / merged["registered_users"]
    merged["avg_ticket"] = merged["amount"] / merged["trans_counts"]
    merged["usr_fmt"] = [format_count(v, scale_mode) for v in merged["registered_users"]]
    merged["amt_fmt"] = [format_inr(v, scale_mode) for v in merged["amount"]]

    # Plot top 150 districts by registered users to keep visual crisp and responsive
    plot_df = merged.sort_values("registered_users", ascending=False).head(150)
    color_seq = COLOR_SCALES.get(palette_name, COLOR_SCALES["PhonePe Royal"])

    fig = px.scatter(
        plot_df,
        x="registered_users",
        y="txns_per_user",
        size=np.maximum(plot_df["amount"], 1e5),
        color="avg_ticket",
        color_continuous_scale=color_seq,
        size_max=34,
        custom_data=["district_name", "state_name", "usr_fmt", "amt_fmt", "avg_ticket"],
    )
    fig.update_traces(
        marker=dict(line=dict(width=0.8, color="#0F172A"), opacity=0.85),
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Registered Users: %{customdata[2]}<br>"
            "Engagement: %{y:,.1f} txns/user<br>"
            "Latest Qtr Value: %{customdata[3]}<br>"
            "Avg Ticket: ₹%{customdata[4]:,.0f}<extra></extra>"
        ),
    )
    med_x = float(merged["registered_users"].median())
    med_y = float(merged["txns_per_user"].median())
    fig.add_vline(x=med_x, line_dash="dash", line_color="rgba(248,250,252,0.3)")
    fig.add_hline(y=med_y, line_dash="dash", line_color="rgba(248,250,252,0.3)")
    fig.update_xaxes(title="Registered Users (Latest Quarter, log scale)", type="log")
    fig.update_yaxes(title="Transactions per Registered User")
    fig.update_layout(coloraxis_colorbar=dict(title="Avg Ticket (₹)", thickness=12))
    return _apply_base_layout(fig, height=460, title="District Penetration vs Engagement Velocity (Top 150 Districts)"), merged


def build_brand_charts(agg_usr_f: pd.DataFrame, top_n: int, scale_mode: str) -> tuple[go.Figure, go.Figure]:
    if agg_usr_f.empty:
        empty1 = _apply_base_layout(go.Figure(), height=420, title="Smartphone Brand Market Share")
        empty2 = _apply_base_layout(go.Figure(), height=420, title="Brand Share Evolution")
        return empty1, empty2

    latest_yq = int(agg_usr_f["yq_num"].max())
    latest_label = str(agg_usr_f[agg_usr_f["yq_num"] == latest_yq]["yq"].iloc[0])
    latest_b = (
        agg_usr_f[agg_usr_f["yq_num"] == latest_yq]
        .groupby(["brand", "brand_tier"], as_index=False)["user_counts"]
        .sum()
        .sort_values("user_counts", ascending=False)
    )
    tot_u = float(latest_b["user_counts"].sum())
    latest_b["share_pct"] = np.where(tot_u > 0, (latest_b["user_counts"] / tot_u) * 100.0, 0.0)
    latest_b["usr_fmt"] = [format_count(v, scale_mode) for v in latest_b["user_counts"]]

    top_b = latest_b.head(top_n).iloc[::-1]
    fig_bar = px.bar(
        top_b,
        x="share_pct",
        y="brand",
        orientation="h",
        color="brand_tier",
        text=top_b["share_pct"].map(lambda v: f"{v:.1f}%"),
        color_discrete_sequence=BRAND_COLORS,
        custom_data=["usr_fmt", "brand_tier"],
    )
    fig_bar.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b> (%{customdata[1]})<br>Share: %{text}<br>Users: %{customdata[0]}<extra></extra>",
    )
    fig_bar.update_xaxes(title="Market Share (%)", showticklabels=False)
    fig_bar.update_yaxes(title="")
    _apply_base_layout(fig_bar, height=430, title=f"Top Smartphone Brands ({latest_label})")

    # Brand evolution over time (keep top 7 brands + group rest into Others)
    top7 = latest_b[~latest_b["brand"].isin(["Others"])].head(7)["brand"].tolist()
    evo = agg_usr_f.copy()
    evo["brand_grp"] = np.where(evo["brand"].isin(top7), evo["brand"], "Others")
    evo_ts = evo.groupby(["yq_num", "yq", "brand_grp"], as_index=False)["user_counts"].sum().sort_values("yq_num")
    q_totals = evo_ts.groupby("yq")["user_counts"].transform("sum")
    evo_ts["share_pct"] = np.where(q_totals > 0, (evo_ts["user_counts"] / q_totals) * 100.0, 0.0)

    fig_evo = px.area(
        evo_ts,
        x="yq",
        y="share_pct",
        color="brand_grp",
        color_discrete_sequence=BRAND_COLORS,
    )
    fig_evo.update_traces(hovertemplate="<b>%{fullData.name}</b> (%{x})<br>Share: %{y:.1f}%<extra></extra>")
    fig_evo.update_xaxes(title="Quarter (Available through 2022-Q1)")
    fig_evo.update_yaxes(title="Device Share (%)", range=[0, 100])
    _apply_base_layout(fig_evo, height=430, title="OEM Device Share Shift (2018-Q1 to 2022-Q1)")

    return fig_bar, fig_evo
