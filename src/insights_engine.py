"""
Dynamic, data-driven Insight & Business Recommendation engine.
Every chart receives a quantitative insight computed directly from the active filtered slice,
paired with an actionable fintech business recommendation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import compute_cagr, format_count, format_inr


def insight_geo_and_top_states(
    state_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    scale_mode: str,
) -> tuple[str, str]:
    if state_df.empty:
        return (
            "No state-level records match the current filter selection.",
            "Broaden the Year, Region, or Category filters to restore state-level geo comparisons.",
        )

    ordered = state_df.sort_values(metric_col, ascending=False).reset_index(drop=True)
    top1 = ordered.iloc[0]
    total_metric = float(ordered[metric_col].sum())

    def _fmt(val: float) -> str:
        if "amount" in metric_col:
            return format_inr(val, scale_mode)
        if "ticket" in metric_col:
            return f"₹{val:,.0f}"
        if "cagr" in metric_col or "growth" in metric_col:
            return f"{val:,.1f}%"
        if "txns_per_user" in metric_col:
            return f"{val:,.1f} txns/user"
        return format_count(val, scale_mode)

    if len(ordered) == 1:
        insight = (
            f"**{top1['state_name']}** ({top1['region']} region) records **{_fmt(float(top1[metric_col]))}** "
            f"for **{metric_label}**, with an average ticket size of **₹{top1['avg_ticket']:,.0f}** "
            f"and **{top1['txns_per_user']:,.1f} transactions per registered user**."
        )
        rec = (
            f"Benchmark **{top1['state_name']}**'s district-level hotspots (via the District & Top Performers tab) "
            f"to concentrate merchant QR onboarding and credit cross-sell in its highest-velocity corridors."
        )
        return insight, rec

    top3_names = ", ".join(ordered.head(3)["state_name"].tolist())
    if metric_col in ("amount", "trans_counts", "registered_users") and total_metric > 0:
        top3_share = (float(ordered.head(3)[metric_col].sum()) / total_metric) * 100.0
        bottom3_share = (float(ordered.tail(3)[metric_col].sum()) / total_metric) * 100.0
        insight = (
            f"**{top1['state_name']}** leads all {len(ordered)} active states/UTs in **{metric_label}** at "
            f"**{_fmt(float(top1[metric_col]))}**. The top 3 states (**{top3_names}**) capture **{top3_share:.1f}%** "
            f"of the total, while the bottom 3 combined contribute **{bottom3_share:.2f}%**, revealing strong geographic concentration."
        )
    else:
        median_val = float(ordered[metric_col].median())
        insight = (
            f"**{top1['state_name']}** ranks #1 in **{metric_label}** at **{_fmt(float(top1[metric_col]))}**, "
            f"outperforming the {len(ordered)}-state median of **{_fmt(median_val)}**. Top performers include **{top3_names}**."
        )

    # Identify highest-growth vs lagging state for concrete recommendation
    fast_row = ordered.sort_values("cagr_pct", ascending=False).iloc[0]
    rec = (
        f"Double down on high-value merchant & financial-services monetization in **{top1['state_name']}** and the top-3 hub states, "
        f"while deploying vernacular onboarding and zero-MDR micro-merchant incentives in high-momentum markets like "
        f"**{fast_row['state_name']}** ({fast_row['cagr_pct']:,.1f}% period CAGR) to capture next-wave UPI volume."
    )
    return insight, rec


def insight_regional_treemap(
    state_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    scale_mode: str,
) -> tuple[str, str]:
    if state_df.empty:
        return (
            "No regional breakdown available for the selected filters.",
            "Reset filters to inspect regional distribution across India.",
        )

    reg = (
        state_df.groupby("region", as_index=False)
        .agg(
            metric=(metric_col, "sum" if metric_col in ("amount", "trans_counts", "registered_users") else "mean"),
            states_cnt=("state_name", "nunique"),
            avg_ticket=("avg_ticket", "mean"),
        )
        .sort_values("metric", ascending=False)
        .reset_index(drop=True)
    )
    top_r = reg.iloc[0]
    total_m = float(reg["metric"].sum())
    share_str = f" ({(top_r['metric'] / total_m * 100):.1f}% share)" if total_m > 0 and metric_col in ("amount", "trans_counts", "registered_users") else ""

    if len(reg) > 1:
        sec_r = reg.iloc[1]
        low_r = reg.iloc[-1]
        insight = (
            f"The **{top_r['region']}** region dominates **{metric_label}**{share_str}, followed by **{sec_r['region']}**. "
            f"Conversely, **{low_r['region']}** shows the smallest footprint across {int(low_r['states_cnt'])} states/UTs "
            f"with an average ticket size of **₹{low_r['avg_ticket']:,.0f}**."
        )
        rec = (
            f"Tailor regional growth playbooks: launch wealth, insurance, and merchant lending in mature **{top_r['region']}** "
            f"and **{sec_r['region']}** hubs, while partnering with regional banks and offline kirana networks to deepen digital "
            f"acceptance in **{low_r['region']}**."
        )
    else:
        insight = (
            f"Selection focuses exclusively on the **{top_r['region']}** region spanning **{int(top_r['states_cnt'])}** state(s)/UT(s) "
            f"with an average ticket size of **₹{top_r['avg_ticket']:,.0f}**."
        )
        rec = (
            f"Compare individual state contributions inside **{top_r['region']}** to reallocate field-sales capacity from saturated "
            f"metros toward fast-growing tier-2/3 belts."
        )
    return insight, rec


def insight_growth_trajectory(
    ts_df: pd.DataFrame,
    granularity: str,
    scale_mode: str,
) -> tuple[str, str]:
    if ts_df.empty or len(ts_df) < 2:
        return (
            "At least two time periods are required to evaluate growth velocity and trend inflection.",
            "Include multiple quarters or years in the filter to unlock YoY, QoQ, and CAGR trajectory diagnostics.",
        )

    ordered = ts_df.sort_values("sort_key").reset_index(drop=True)
    first = ordered.iloc[0]
    last = ordered.iloc[-1]
    n_periods = len(ordered) - 1
    amt_cagr = compute_cagr(float(first["amount"]), float(last["amount"]), n_periods)
    cnt_cagr = compute_cagr(float(first["trans_counts"]), float(last["trans_counts"]), n_periods)
    peak_row = ordered.loc[ordered["amount"].idxmax()]

    # Compare count growth vs value growth to see ticket size compression/expansion
    ticket_start = float(first["amount"]) / float(first["trans_counts"]) if first["trans_counts"] > 0 else 0.0
    ticket_end = float(last["amount"]) / float(last["trans_counts"]) if last["trans_counts"] > 0 else 0.0
    ticket_dir = "compressed" if ticket_end < ticket_start else "expanded"

    unit_lbl = "year" if granularity == "Yearly" else "quarter"
    insight = (
        f"Between **{first['period']}** and **{last['period']}**, transaction value compounded at **{amt_cagr:,.1f}% per {unit_lbl}** "
        f"(from **{format_inr(float(first['amount']), scale_mode)}** to **{format_inr(float(last['amount']), scale_mode)}**), "
        f"while volume grew at **{cnt_cagr:,.1f}% per {unit_lbl}**. Peak throughput occurred in **{peak_row['period']}** "
        f"(**{format_inr(float(peak_row['amount']), scale_mode)}**), and average ticket size **{ticket_dir}** from "
        f"**₹{ticket_start:,.0f}** to **₹{ticket_end:,.0f}**."
    )

    if ticket_end < ticket_start:
        rec = (
            "Declining ticket size paired with surging transaction counts proves UPI has become an everyday micro-payment habit. "
            "Monetize this high-frequency habit via merchant soundboxes, UPI Lite wallet adoption (reducing core banking failures), "
            "and contextual credit/BNPL offers at checkout."
        )
    else:
        rec = (
            "Rising average ticket sizes signal growing consumer trust for high-value transfers and commerce. "
            "Expand high-ticket categories such as insurance premiums, mutual fund SIPs, credit card bill payments, and B2B merchant settlements."
        )
    return insight, rec


def insight_quadrant_cagr(state_df: pd.DataFrame, scale_mode: str) -> tuple[str, str]:
    valid = state_df[(state_df["amount"] > 0) & (state_df["cagr_pct"].notna())].copy()
    if len(valid) < 4:
        return (
            "Quadrant segmentation requires at least 4 states across 2+ years to compute meaningful median scale and CAGR.",
            "Select 'All Years' (2018–2022) and multiple states to reveal Leaders vs High-Growth Challengers.",
        )

    med_amt = float(valid["amount"].median())
    med_cagr = float(valid["cagr_pct"].median())
    leaders = valid[(valid["amount"] >= med_amt) & (valid["cagr_pct"] >= med_cagr)].sort_values("amount", ascending=False)
    challengers = valid[(valid["amount"] < med_amt) & (valid["cagr_pct"] >= med_cagr)].sort_values("cagr_pct", ascending=False)
    mature = valid[(valid["amount"] >= med_amt) & (valid["cagr_pct"] < med_cagr)].sort_values("amount", ascending=False)

    lead_names = ", ".join(leaders.head(3)["state_name"].tolist()) if not leaders.empty else "None"
    chal_names = ", ".join(challengers.head(3)["state_name"].tolist()) if not challengers.empty else "None"
    mat_names = ", ".join(mature.head(2)["state_name"].tolist()) if not mature.empty else "None"

    insight = (
        f"Across {len(valid)} states (median scale **{format_inr(med_amt, scale_mode)}**, median CAGR **{med_cagr:,.1f}%**): "
        f"**{len(leaders)} Scale Leaders** (e.g., **{lead_names}**) sustain both above-median volume and growth; "
        f"**{len(challengers)} High-Growth Challengers** (led by **{chal_names}**) are compounding rapidly from a smaller base; "
        f"and **{len(mature)} Mature Hubs** (**{mat_names}**) hold high volume with moderating growth."
    )
    rec = (
        f"Allocate growth-marketing budgets to **High-Growth Challengers ({chal_names})** where customer acquisition elasticity is highest, "
        f"and shift **Mature Hubs ({mat_names})** from user acquisition KPIs to ARPU expansion (merchant subscriptions, lending, and wealth products)."
    )
    return insight, rec


def insight_seasonality_heatmap(heat_df: pd.DataFrame, scale_mode: str) -> tuple[str, str]:
    if heat_df.empty:
        return (
            "No quarterly matrix data available for the active filter selection.",
            "Include multiple years and quarters to uncover seasonal payment peaks.",
        )

    q_avg = heat_df.groupby("quarter")["amount"].mean()
    best_q = int(q_avg.idxmax())
    worst_q = int(q_avg.idxmin())
    lift_pct = ((float(q_avg.loc[best_q]) - float(q_avg.loc[worst_q])) / float(q_avg.loc[worst_q]) * 100.0) if q_avg.loc[worst_q] > 0 else 0.0

    q_labels = {1: "Q1 (Jan–Mar)", 2: "Q2 (Apr–Jun)", 3: "Q3 (Jul–Sep)", 4: "Q4 (Oct–Dec)"}
    insight = (
        f"Across the observed timeline, **{q_labels.get(best_q, f'Q{best_q}')}** consistently records the highest average quarterly throughput "
        f"at **{format_inr(float(q_avg.loc[best_q]), scale_mode)}**, outperforming **{q_labels.get(worst_q, f'Q{worst_q}')}** by **{lift_pct:,.1f}%** "
        f"— reflecting festive retail spending and year-end settlement surges."
    )
    rec = (
        f"Time flagship cashback campaigns, merchant festive credit lines, and infrastructure auto-scaling ahead of **{q_labels.get(best_q, f'Q{best_q}')}**, "
        f"while deploying utility-bill & recharge retention triggers during softer **{q_labels.get(worst_q, f'Q{worst_q}')}** months."
    )
    return insight, rec


def insight_category_mix(cat_df: pd.DataFrame, scale_mode: str) -> tuple[str, str]:
    if cat_df.empty:
        return (
            "No transaction category records match the current filters.",
            "Select multiple transaction categories to evaluate P2P vs Merchant monetization mix.",
        )

    summary = cat_df.groupby("trans_type", as_index=False)[["amount", "trans_counts"]].sum()
    tot_amt = float(summary["amount"].sum())
    tot_cnt = float(summary["trans_counts"].sum())

    top_val = summary.sort_values("amount", ascending=False).iloc[0]
    top_cnt = summary.sort_values("trans_counts", ascending=False).iloc[0]
    val_share = (float(top_val["amount"]) / tot_amt * 100.0) if tot_amt > 0 else 0.0
    cnt_share = (float(top_cnt["trans_counts"]) / tot_cnt * 100.0) if tot_cnt > 0 else 0.0

    # Check Merchant shift from earliest to latest year
    merch_shift_txt = ""
    yearly_cat = cat_df.groupby(["year", "trans_type"], as_index=False)["trans_counts"].sum()
    years_sorted = sorted(yearly_cat["year"].unique())
    if len(years_sorted) >= 2 and "Merchant payments" in yearly_cat["trans_type"].values:
        y0, y1 = years_sorted[0], years_sorted[-1]
        t0 = float(yearly_cat[yearly_cat["year"] == y0]["trans_counts"].sum())
        t1 = float(yearly_cat[yearly_cat["year"] == y1]["trans_counts"].sum())
        m0 = float(yearly_cat[(yearly_cat["year"] == y0) & (yearly_cat["trans_type"] == "Merchant payments")]["trans_counts"].sum())
        m1 = float(yearly_cat[(yearly_cat["year"] == y1) & (yearly_cat["trans_type"] == "Merchant payments")]["trans_counts"].sum())
        if t0 > 0 and t1 > 0:
            s0, s1 = (m0 / t0 * 100.0), (m1 / t1 * 100.0)
            merch_shift_txt = f" Notably, **Merchant payments** share of volume shifted from **{s0:.1f}%** ({y0}) to **{s1:.1f}%** ({y1})."

    fin_row = summary[summary["trans_type"] == "Financial Services"]
    fin_share = (float(fin_row["trans_counts"].sum()) / tot_cnt * 100.0) if (not fin_row.empty and tot_cnt > 0) else 0.0

    insight = (
        f"**{top_val['trans_type']}** drives **{val_share:.1f}%** of total value (**{format_inr(float(top_val['amount']), scale_mode)}**), "
        f"while **{top_cnt['trans_type']}** leads transaction volume at **{cnt_share:.1f}%** share.{merch_shift_txt} "
        f"Meanwhile, high-margin **Financial Services** accounts for **{fin_share:.2f}%** of total transactions."
    )
    rec = (
        "Convert high-frequency **P2P** and **Merchant** payment users into higher-margin **Financial Services** adopters "
        "(micro-insurance, digital gold, mutual funds, and credit) via post-payment nudges, as Financial Services remains under-penetrated relative to core UPI rails."
    )
    return insight, rec


def insight_ticket_vs_volume(cat_df: pd.DataFrame) -> tuple[str, str]:
    if cat_df.empty:
        return (
            "No category ticket-size records available under current filters.",
            "Reset category filters to compare ticket sizes across segments.",
        )

    g = cat_df.groupby("trans_type", as_index=False)[["amount", "trans_counts"]].sum()
    g["avg_ticket"] = np.where(g["trans_counts"] > 0, g["amount"] / g["trans_counts"], 0.0)
    hi_tkt = g.sort_values("avg_ticket", ascending=False).iloc[0]
    lo_tkt = g.sort_values("avg_ticket", ascending=True).iloc[0]

    insight = (
        f"**{hi_tkt['trans_type']}** commands the highest average ticket size at **₹{hi_tkt['avg_ticket']:,.0f}**, "
        f"whereas **{lo_tkt['trans_type']}** averages **₹{lo_tkt['avg_ticket']:,.0f}** per transaction — a "
        f"**{(hi_tkt['avg_ticket'] / max(lo_tkt['avg_ticket'], 1.0)):,.1f}x** spread in transaction value."
    )
    rec = (
        "Adopt a dual-rail product strategy: optimize **low-ticket, high-frequency** flows for sub-second speed and zero failure rates (UPI Lite), "
        "while embedding **fraud shields, EMI/credit splits, and loyalty rewards** on high-ticket flows."
    )
    return insight, rec


def insight_top_districts(
    dist_txn_df: pd.DataFrame,
    dist_usr_df: pd.DataFrame,
    top_n: int,
    scale_mode: str,
) -> tuple[str, str]:
    if dist_txn_df.empty:
        return (
            "No district-level transaction data matches the active filters.",
            "Broaden State or District filters to inspect top-performing urban and semi-urban districts.",
        )

    d_txn = (
        dist_txn_df.groupby(["state_name", "district_name"], as_index=False)[["amount", "trans_counts"]]
        .sum()
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )
    top1 = d_txn.iloc[0]
    tot_amt = float(d_txn["amount"].sum())
    top_n_share = (float(d_txn.head(top_n)["amount"].sum()) / tot_amt * 100.0) if tot_amt > 0 else 0.0

    usr_txt = ""
    if not dist_usr_df.empty:
        latest_yq = int(dist_usr_df["yq_num"].max())
        d_usr = (
            dist_usr_df[dist_usr_df["yq_num"] == latest_yq]
            .groupby(["state_name", "district_name"], as_index=False)["registered_user_counts"]
            .sum()
            .sort_values("registered_user_counts", ascending=False)
            .reset_index(drop=True)
        )
        if not d_usr.empty:
            u1 = d_usr.iloc[0]
            usr_txt = f" On user base, **{u1['district_name']}** ({u1['state_name']}) leads with **{format_count(float(u1['registered_user_counts']), scale_mode)}** registered users."

    insight = (
        f"Out of **{len(d_txn)}** active districts, **{top1['district_name']}** ({top1['state_name']}) ranks #1 in transaction value "
        f"at **{format_inr(float(top1['amount']), scale_mode)}**. The top **{min(top_n, len(d_txn))}** districts concentrate **{top_n_share:.1f}%** "
        f"of all transaction value.{usr_txt}"
    )
    rec = (
        f"Deploy dedicated enterprise merchant account teams and hyperlocal SmartSpeaker campaigns in the top {min(top_n, len(d_txn))} metro districts, "
        f"while creating a 'Next-50 Tier-2/3 Districts' expansion program targeting districts immediately below the top-{min(top_n, len(d_txn))} cutoff."
    )
    return insight, rec


def insight_district_penetration(dist_merged: pd.DataFrame) -> tuple[str, str]:
    if dist_merged.empty or len(dist_merged) < 3:
        return (
            "Insufficient district records to model Registered Users vs Engagement intensity.",
            "Select an entire State or All India to view district-level penetration vs activity scatter.",
        )

    med_usr = float(dist_merged["registered_users"].median())
    med_tpu = float(dist_merged["txns_per_user"].median())
    under_monetized = dist_merged[
        (dist_merged["registered_users"] >= med_usr) & (dist_merged["txns_per_user"] < med_tpu)
    ].sort_values("registered_users", ascending=False)
    power_hubs = dist_merged[
        (dist_merged["registered_users"] >= med_usr) & (dist_merged["txns_per_user"] >= med_tpu)
    ].sort_values("txns_per_user", ascending=False)

    power_ex = power_hubs.iloc[0]["district_name"] if not power_hubs.empty else "top metros"
    under_ex = ", ".join(under_monetized.head(3)["district_name"].tolist()) if not under_monetized.empty else "none"

    insight = (
        f"Across {len(dist_merged)} districts, median latest-quarter engagement is **{med_tpu:,.1f} txns/user**. "
        f"**{power_ex}** exemplifies high-engagement power hubs, whereas **{len(under_monetized)} high-user districts** "
        f"(such as **{under_ex}**) show above-median registered users but below-median transaction frequency."
    )
    rec = (
        f"Launch habit-forming activation campaigns (bill-pay autopay, scratch-card streaks, and local merchant QR density drives) "
        f"specifically in **{under_ex}** — converting dormant registered accounts into active weekly transactors yields the lowest-CAC growth."
    )
    return insight, rec


def insight_brand_ecosystem(brand_df: pd.DataFrame, scale_mode: str) -> tuple[str, str]:
    if brand_df.empty:
        return (
            "No smartphone brand telemetry is available for the selected filter window (PhonePe Pulse provides brand data through 2022-Q1).",
            "Include quarters between 2018-Q1 and 2022-Q1 to analyze smartphone OEM market share and device-tier targeting.",
        )

    latest_yq = int(brand_df["yq_num"].max())
    latest_label = str(brand_df[brand_df["yq_num"] == latest_yq]["yq"].iloc[0])
    latest_b = (
        brand_df[brand_df["yq_num"] == latest_yq]
        .groupby(["brand", "brand_tier"], as_index=False)["user_counts"]
        .sum()
        .sort_values("user_counts", ascending=False)
        .reset_index(drop=True)
    )
    tot_u = float(latest_b["user_counts"].sum())
    b1 = latest_b.iloc[0]
    b1_share = (float(b1["user_counts"]) / tot_u * 100.0) if tot_u > 0 else 0.0
    top3 = latest_b.head(3)
    top3_share = (float(top3["user_counts"].sum()) / tot_u * 100.0) if tot_u > 0 else 0.0

    apple_row = latest_b[latest_b["brand"] == "Apple"]
    apple_share = (float(apple_row["user_counts"].sum()) / tot_u * 100.0) if (not apple_row.empty and tot_u > 0) else 0.0

    insight = (
        f"As of **{latest_label}**, **{b1['brand']}** leads the PhonePe device base with **{b1_share:.1f}%** share "
        f"(**{format_count(float(b1['user_counts']), scale_mode)}** users), and the top 3 OEMs "
        f"(**{', '.join(top3['brand'].tolist())}** ) command **{top3_share:.1f}%** of registered devices. "
        f"Premium iOS (**Apple**) represents **{apple_share:.1f}%**, underscoring a predominantly Android value/mid-tier user base."
    )
    rec = (
        "Prioritize APK size optimization, low-RAM performance, and OEM pre-install/widget partnerships with "
        f"**{', '.join(top3['brand'].tolist())}** for mass reach, while targeting the **{apple_share:.1f}% Apple** and **OnePlus** cohort "
        "with high-ARPU wealth management, international UPI, and credit-card rewards."
    )
    return insight, rec
