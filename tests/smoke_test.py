"""End-to-end smoke tests for data loading, filtering, charts, and insight generation."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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


def main() -> None:
    ds = load_all_datasets()
    gj, cen = load_geojson()

    cases = [
        ("Full India", None, None, None, None, None, None, None),
        ("2022 Q4 (brand empty)", [2022], [4], None, None, None, None, None),
        ("Single State Karnataka", None, None, None, ["Karnataka"], None, None, None),
        ("Single District Bengaluru Urban", None, None, None, ["Karnataka"], ["Bengaluru Urban"], None, None),
        ("Single Category Merchant", [2021, 2022], None, ["South"], None, None, ["Merchant payments"], None),
    ]

    for name, yrs, qtrs, regs, sts, dists, cats, brs in cases:
        at = apply_filters(ds["agg_txn"], yrs, qtrs, regs, sts, trans_types=cats)
        mt = apply_filters(ds["map_txn"], yrs, qtrs, regs, sts, districts=dists)
        mu = apply_filters(ds["map_usr"], yrs, qtrs, regs, sts, districts=dists)
        au = apply_filters(ds["agg_usr"], yrs, qtrs, regs, sts, brands=brs)
        use_d = dists is not None and cats is None

        kpis = compute_kpis(at, mt, mu, use_district_source=use_d)
        ss = build_state_summary(at, mt, mu, cen, use_district_source=use_d)

        build_india_geo_map(ss, gj, "amount", "Transaction Value (₹)", "Choropleth State Map", "PhonePe Royal", "Auto (Indian Units)")
        build_india_geo_map(ss, gj, "amount", "Transaction Value (₹)", "Bubble Intensity Geo Layer", "Electric Cyber", "Auto (Indian Units)")
        build_top_states_bar(ss, "amount", "Transaction Value (₹)", 10, "PhonePe Royal", "Auto (Indian Units)")
        i1, r1 = insight_geo_and_top_states(ss, "amount", "Transaction Value (₹)", "Auto (Indian Units)")
        assert i1 and r1

        build_regional_treemap(ss, "amount", "Transaction Value (₹)", "PhonePe Royal", "Auto (Indian Units)")
        i2, r2 = insight_regional_treemap(ss, "amount", "Transaction Value (₹)", "Auto (Indian Units)")
        assert i2 and r2

        _, ts = build_growth_trajectory_chart(mt if use_d else at, "Quarterly", "YoY Growth (%)", "Auto (Indian Units)")
        i3, r3 = insight_growth_trajectory(ts, "Quarterly", "Auto (Indian Units)")
        assert i3 and r3

        build_cagr_quadrant_chart(ss, "Auto (Indian Units)")
        i4, r4 = insight_quadrant_cagr(ss, "Auto (Indian Units)")
        assert i4 and r4

        _, h = build_seasonality_heatmap(mt if use_d else at, "PhonePe Royal", "Auto (Indian Units)")
        i5, r5 = insight_seasonality_heatmap(h, "Auto (Indian Units)")
        assert i5 and r5

        build_category_mix_chart(at, True, "Auto (Indian Units)")
        i6, r6 = insight_category_mix(at, "Auto (Indian Units)")
        assert i6 and r6

        build_ticket_vs_volume_chart(at, "Auto (Indian Units)")
        i7, r7 = insight_ticket_vs_volume(at)
        assert i7 and r7

        build_top_districts_charts(mt, mu, 10, "Auto (Indian Units)")
        i8, r8 = insight_top_districts(mt, mu, 10, "Auto (Indian Units)")
        assert i8 and r8

        _, dm = build_district_scatter(mt, mu, "PhonePe Royal", "Auto (Indian Units)")
        i9, r9 = insight_district_penetration(dm)
        assert i9 and r9

        build_brand_charts(au, 10, "Auto (Indian Units)")
        i10, r10 = insight_brand_ecosystem(au, "Auto (Indian Units)")
        assert i10 and r10

        print(
            f"PASS [{name}] | States={len(ss)} | TxnAmt={kpis['total_amount']:.2e} | Users={kpis['latest_users']:,.0f}"
        )


if __name__ == "__main__":
    main()
