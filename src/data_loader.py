"""
Data loading, cleaning, geo-mapping, and metric computation engine
for the PhonePe Pulse Data Visualization & Exploration dashboard.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

STATE_TO_GEO: dict[str, str] = {
    "andaman-&-nicobar-islands": "Andaman & Nicobar",
    "andhra-pradesh": "Andhra Pradesh",
    "arunachal-pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chandigarh": "Chandigarh",
    "chhattisgarh": "Chhattisgarh",
    "dadra-&-nagar-haveli-&-daman-&-diu": "Dadra and Nagar Haveli and Daman and Diu",
    "delhi": "Delhi",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal-pradesh": "Himachal Pradesh",
    "jammu-&-kashmir": "Jammu & Kashmir",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "ladakh": "Ladakh",
    "lakshadweep": "Lakshadweep",
    "madhya-pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "puducherry": "Puducherry",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil-nadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar-pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "west-bengal": "West Bengal",
}

STATE_TO_REGION: dict[str, str] = {
    "andaman-&-nicobar-islands": "Islands & UTs",
    "andhra-pradesh": "South",
    "arunachal-pradesh": "North-East",
    "assam": "North-East",
    "bihar": "East",
    "chandigarh": "North",
    "chhattisgarh": "Central",
    "dadra-&-nagar-haveli-&-daman-&-diu": "West",
    "delhi": "North",
    "goa": "West",
    "gujarat": "West",
    "haryana": "North",
    "himachal-pradesh": "North",
    "jammu-&-kashmir": "North",
    "jharkhand": "East",
    "karnataka": "South",
    "kerala": "South",
    "ladakh": "North",
    "lakshadweep": "Islands & UTs",
    "madhya-pradesh": "Central",
    "maharashtra": "West",
    "manipur": "North-East",
    "meghalaya": "North-East",
    "mizoram": "North-East",
    "nagaland": "North-East",
    "odisha": "East",
    "puducherry": "South",
    "punjab": "North",
    "rajasthan": "North",
    "sikkim": "North-East",
    "tamil-nadu": "South",
    "telangana": "South",
    "tripura": "North-East",
    "uttar-pradesh": "Central",
    "uttarakhand": "North",
    "west-bengal": "East",
}

BRAND_TIERS: dict[str, str] = {
    "Apple": "Premium",
    "OnePlus": "Upper-Mid / Premium",
    "Samsung": "Multi-Tier",
    "Xiaomi": "Value / Mass",
    "Realme": "Value / Mass",
    "Vivo": "Mid / Mass",
    "Oppo": "Mid / Mass",
    "Motorola": "Mid / Value",
    "Infinix": "Budget",
    "Tecno": "Budget",
    "Huawei": "Mid / Legacy",
    "Honor": "Mid / Legacy",
    "Lenovo": "Legacy / Budget",
    "Asus": "Mid / Gaming",
    "Micromax": "Budget",
    "Lava": "Budget",
    "Gionee": "Legacy / Budget",
    "HMD Global": "Budget / Mid",
    "COOLPAD": "Budget",
    "Lyf": "Entry / Legacy",
    "Others": "Other Brands",
}


def clean_state_name(raw_state: str) -> str:
    return STATE_TO_GEO.get(raw_state, raw_state.replace("-", " ").title())


def clean_district_name(raw_district: str) -> str:
    text = str(raw_district).strip()
    if text.lower().endswith(" district"):
        text = text[:-9].strip()
    return text.title()


def _drop_unnamed(df: pd.DataFrame) -> pd.DataFrame:
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed")]
    return df.drop(columns=unnamed_cols) if unnamed_cols else df


def _enrich_common(df: pd.DataFrame) -> pd.DataFrame:
    df = _drop_unnamed(df).copy()
    df["state_name"] = df["states"].map(clean_state_name)
    df["region"] = df["states"].map(lambda s: STATE_TO_REGION.get(s, "Other"))
    df["year"] = df["year"].astype(int)
    df["quarter"] = df["quarter"].astype(int)
    df["yq"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
    df["yq_num"] = df["year"] * 10 + df["quarter"]
    if "district" in df.columns:
        df["district_name"] = df["district"].map(clean_district_name)
    return df


def _extract_polygon_centroid(geometry: dict[str, Any]) -> tuple[float, float]:
    """Compute bounding-box + vertex mean centroid for a GeoJSON Polygon/MultiPolygon."""
    coords: list[list[float]] = []
    gtype = geometry.get("type")
    raw = geometry.get("coordinates", [])
    if gtype == "Polygon":
        if raw:
            coords = raw[0]
    elif gtype == "MultiPolygon":
        best_ring: list[list[float]] = []
        for poly in raw:
            if poly and len(poly[0]) > len(best_ring):
                best_ring = poly[0]
        coords = best_ring
    if not coords:
        return 22.5, 79.0
    lons = [pt[0] for pt in coords]
    lats = [pt[1] for pt in coords]
    return float(np.mean(lats)), float(np.mean(lons))


@st.cache_data(show_spinner=False)
def load_geojson() -> tuple[dict[str, Any], pd.DataFrame]:
    geojson_path = DATA_DIR / "india_states.geojson"
    with open(geojson_path, "r", encoding="utf-8") as f:
        geojson = json.load(f)

    centroids = []
    for feat in geojson.get("features", []):
        st_nm = feat["properties"]["ST_NM"]
        lat, lon = _extract_polygon_centroid(feat["geometry"])
        centroids.append({"state_name": st_nm, "lat": lat, "lon": lon})
    return geojson, pd.DataFrame(centroids)


@st.cache_data(show_spinner=False)
def load_all_datasets() -> dict[str, pd.DataFrame]:
    agg_txn = _enrich_common(pd.read_csv(DATA_DIR / "aggregated_transaction.csv"))
    agg_usr = _enrich_common(pd.read_csv(DATA_DIR / "aggregated_user.csv"))
    map_txn = _enrich_common(pd.read_csv(DATA_DIR / "map_transaction.csv"))
    map_usr = _enrich_common(pd.read_csv(DATA_DIR / "map_user.csv"))
    top_txn = _enrich_common(pd.read_csv(DATA_DIR / "top_transaction.csv"))
    top_usr = _enrich_common(pd.read_csv(DATA_DIR / "top_user.csv"))

    agg_txn["avg_ticket"] = np.where(
        agg_txn["trans_counts"] > 0, agg_txn["amount"] / agg_txn["trans_counts"], 0.0
    )
    map_txn["avg_ticket"] = np.where(
        map_txn["trans_counts"] > 0, map_txn["amount"] / map_txn["trans_counts"], 0.0
    )
    top_txn["avg_ticket"] = np.where(
        top_txn["trans_counts"] > 0, top_txn["amount"] / top_txn["trans_counts"], 0.0
    )
    agg_usr["brand_tier"] = agg_usr["brand"].map(lambda b: BRAND_TIERS.get(b, "Other Brands"))

    return {
        "agg_txn": agg_txn,
        "agg_usr": agg_usr,
        "map_txn": map_txn,
        "map_usr": map_usr,
        "top_txn": top_txn,
        "top_usr": top_usr,
    }


def format_inr(amount: float, scale_mode: str = "Auto (Indian Units)") -> str:
    if pd.isna(amount):
        return "₹0"
    abs_val = abs(amount)
    sign = "-" if amount < 0 else ""

    if scale_mode == "Crores (₹ Cr)":
        return f"{sign}₹{abs_val / 1e7:,.2f} Cr"
    if scale_mode == "Lakhs (₹ L)":
        return f"{sign}₹{abs_val / 1e5:,.2f} L"
    if scale_mode == "Billions (₹ B)":
        return f"{sign}₹{abs_val / 1e9:,.2f} B"
    if scale_mode == "Trillions (₹ T)":
        return f"{sign}₹{abs_val / 1e12:,.2f} T"

    if abs_val >= 1e12:
        return f"{sign}₹{abs_val / 1e12:,.2f} Lakh Cr"
    if abs_val >= 1e9:
        return f"{sign}₹{abs_val / 1e7:,.1f} Cr"
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:,.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:,.2f} L"
    return f"{sign}₹{abs_val:,.0f}"


def format_count(val: float, scale_mode: str = "Auto (Indian Units)") -> str:
    if pd.isna(val):
        return "0"
    abs_val = abs(val)
    sign = "-" if val < 0 else ""

    if scale_mode == "Billions (₹ B)":
        return f"{sign}{abs_val / 1e9:,.2f} B"
    if scale_mode == "Crores (₹ Cr)":
        return f"{sign}{abs_val / 1e7:,.2f} Cr"
    if scale_mode == "Lakhs (₹ L)":
        return f"{sign}{abs_val / 1e5:,.2f} L"

    if abs_val >= 1e9:
        return f"{sign}{abs_val / 1e7:,.1f} Cr"
    if abs_val >= 1e7:
        return f"{sign}{abs_val / 1e7:,.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}{abs_val / 1e5:,.2f} L"
    return f"{sign}{abs_val:,.0f}"


def compute_cagr(start_val: float, end_val: float, periods: float) -> float:
    if start_val <= 0 or end_val <= 0 or periods <= 0:
        return 0.0
    return ((end_val / start_val) ** (1.0 / periods) - 1.0) * 100.0


def apply_filters(
    df: pd.DataFrame,
    years: list[int] | None = None,
    quarters: list[int] | None = None,
    regions: list[str] | None = None,
    states: list[str] | None = None,
    districts: list[str] | None = None,
    trans_types: list[str] | None = None,
    brands: list[str] | None = None,
) -> pd.DataFrame:
    out = df
    if years:
        out = out[out["year"].isin(years)]
    if quarters:
        out = out[out["quarter"].isin(quarters)]
    if regions:
        out = out[out["region"].isin(regions)]
    if states:
        out = out[out["state_name"].isin(states)]
    if districts and "district_name" in out.columns:
        out = out[out["district_name"].isin(districts)]
    if trans_types and "trans_type" in out.columns:
        out = out[out["trans_type"].isin(trans_types)]
    if brands and "brand" in out.columns:
        out = out[out["brand"].isin(brands)]
    return out


def compute_kpis(
    agg_txn_f: pd.DataFrame,
    map_txn_f: pd.DataFrame,
    map_usr_f: pd.DataFrame,
    use_district_source: bool = False,
) -> dict[str, Any]:
    """
    Compute executive KPIs accurately:
    - Flow metrics (amount, trans_counts) are summed over the filtered period.
    - Stock metrics (registered_user_counts) take the latest quarter in the filtered window
      so users are never double-counted across quarters.
    """
    txn_df = map_txn_f if use_district_source else agg_txn_f
    total_amount = float(txn_df["amount"].sum()) if not txn_df.empty else 0.0
    total_count = float(txn_df["trans_counts"].sum()) if not txn_df.empty else 0.0
    avg_ticket = total_amount / total_count if total_count > 0 else 0.0

    # Latest quarter registered users (stock metric)
    latest_users = 0.0
    user_growth_pct = 0.0
    latest_yq_label = "N/A"
    if not map_usr_f.empty:
        yq_users = (
            map_usr_f.groupby(["yq_num", "yq"], as_index=False)["registered_user_counts"]
            .sum()
            .sort_values("yq_num")
        )
        latest_users = float(yq_users.iloc[-1]["registered_user_counts"])
        latest_yq_label = str(yq_users.iloc[-1]["yq"])
        first_users = float(yq_users.iloc[0]["registered_user_counts"])
        if len(yq_users) > 1 and first_users > 0:
            user_growth_pct = ((latest_users - first_users) / first_users) * 100.0

    # Transactions per user (in the latest quarter of the filtered window)
    txns_per_user = 0.0
    if not txn_df.empty and not map_usr_f.empty:
        latest_yq_num = int(map_usr_f["yq_num"].max())
        latest_txn_cnt = float(txn_df[txn_df["yq_num"] == latest_yq_num]["trans_counts"].sum())
        if latest_users > 0:
            txns_per_user = latest_txn_cnt / latest_users

    # YoY / Period Growth on Transaction Amount (comparing latest full year or latest vs earliest year in slice)
    txn_cagr = 0.0
    yoy_amt_growth = 0.0
    yoy_label = "Period CAGR"
    if not txn_df.empty:
        yearly = txn_df.groupby("year", as_index=False)[["amount", "trans_counts"]].sum().sort_values("year")
        if len(yearly) >= 2:
            s_amt = float(yearly.iloc[0]["amount"])
            e_amt = float(yearly.iloc[-1]["amount"])
            n_years = int(yearly.iloc[-1]["year"]) - int(yearly.iloc[0]["year"])
            txn_cagr = compute_cagr(s_amt, e_amt, n_years)
            prev_amt = float(yearly.iloc[-2]["amount"])
            if prev_amt > 0:
                yoy_amt_growth = ((e_amt - prev_amt) / prev_amt) * 100.0
            yoy_label = f"{int(yearly.iloc[-2]['year'])}→{int(yearly.iloc[-1]['year'])} YoY"
        else:
            yq_series = txn_df.groupby("yq_num", as_index=False)["amount"].sum().sort_values("yq_num")
            if len(yq_series) >= 2 and yq_series.iloc[0]["amount"] > 0:
                yoy_amt_growth = (
                    (float(yq_series.iloc[-1]["amount"]) - float(yq_series.iloc[0]["amount"]))
                    / float(yq_series.iloc[0]["amount"])
                ) * 100.0
                yoy_label = "QoQ Span"

    # Commercial monetization share (Merchant payments + Financial Services)
    commercial_share = 0.0
    if not agg_txn_f.empty and total_count > 0:
        comm_cnt = float(
            agg_txn_f[agg_txn_f["trans_type"].isin(["Merchant payments", "Financial Services"])][
                "trans_counts"
            ].sum()
        )
        agg_total_cnt = float(agg_txn_f["trans_counts"].sum())
        if agg_total_cnt > 0:
            commercial_share = (comm_cnt / agg_total_cnt) * 100.0

    return {
        "total_amount": total_amount,
        "total_count": total_count,
        "avg_ticket": avg_ticket,
        "latest_users": latest_users,
        "latest_yq_label": latest_yq_label,
        "user_growth_pct": user_growth_pct,
        "txns_per_user": txns_per_user,
        "txn_cagr": txn_cagr,
        "yoy_amt_growth": yoy_amt_growth,
        "yoy_label": yoy_label,
        "commercial_share": commercial_share,
    }


def build_state_summary(
    agg_txn_f: pd.DataFrame,
    map_txn_f: pd.DataFrame,
    map_usr_f: pd.DataFrame,
    centroids: pd.DataFrame,
    use_district_source: bool = False,
) -> pd.DataFrame:
    """Build enriched state-level dataset for Geo Maps, Quadrant Scatter, and Rankings."""
    txn_src = map_txn_f if use_district_source else agg_txn_f
    if txn_src.empty:
        return pd.DataFrame()

    state_txn = txn_src.groupby(["states", "state_name", "region"], as_index=False).agg(
        amount=("amount", "sum"),
        trans_counts=("trans_counts", "sum"),
    )
    state_txn["avg_ticket"] = np.where(
        state_txn["trans_counts"] > 0, state_txn["amount"] / state_txn["trans_counts"], 0.0
    )

    # Latest quarter registered users per state
    if not map_usr_f.empty:
        latest_yq = int(map_usr_f["yq_num"].max())
        usr_latest = (
            map_usr_f[map_usr_f["yq_num"] == latest_yq]
            .groupby("state_name", as_index=False)["registered_user_counts"]
            .sum()
            .rename(columns={"registered_user_counts": "registered_users"})
        )
        # Latest quarter txns per user
        txn_latest = (
            txn_src[txn_src["yq_num"] == latest_yq]
            .groupby("state_name", as_index=False)["trans_counts"]
            .sum()
            .rename(columns={"trans_counts": "latest_q_txns"})
        )
        state_txn = state_txn.merge(usr_latest, on="state_name", how="left")
        state_txn = state_txn.merge(txn_latest, on="state_name", how="left")
        state_txn["registered_users"] = state_txn["registered_users"].fillna(0.0)
        state_txn["latest_q_txns"] = state_txn["latest_q_txns"].fillna(0.0)
        state_txn["txns_per_user"] = np.where(
            state_txn["registered_users"] > 0,
            state_txn["latest_q_txns"] / state_txn["registered_users"],
            0.0,
        )
    else:
        state_txn["registered_users"] = 0.0
        state_txn["txns_per_user"] = 0.0

    # Compute State-level CAGR & YoY Growth
    yearly_st = (
        txn_src.groupby(["state_name", "year"], as_index=False)["amount"]
        .sum()
        .sort_values(["state_name", "year"])
    )
    cagr_rows = []
    for st_name, grp in yearly_st.groupby("state_name"):
        if len(grp) >= 2:
            s_val = float(grp.iloc[0]["amount"])
            e_val = float(grp.iloc[-1]["amount"])
            yrs = int(grp.iloc[-1]["year"]) - int(grp.iloc[0]["year"])
            cagr = compute_cagr(s_val, e_val, yrs)
            prev_val = float(grp.iloc[-2]["amount"])
            yoy = ((e_val - prev_val) / prev_val) * 100.0 if prev_val > 0 else 0.0
        else:
            cagr = 0.0
            yoy = 0.0
        cagr_rows.append({"state_name": st_name, "cagr_pct": cagr, "yoy_growth_pct": yoy})

    state_txn = state_txn.merge(pd.DataFrame(cagr_rows), on="state_name", how="left")
    state_txn = state_txn.merge(centroids, on="state_name", how="left")
    state_txn["amount_cr"] = state_txn["amount"] / 1e7
    state_txn["trans_cr"] = state_txn["trans_counts"] / 1e7
    state_txn["users_cr"] = state_txn["registered_users"] / 1e7
    return state_txn.sort_values("amount", ascending=False).reset_index(drop=True)
