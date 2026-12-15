import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import streamlit as st

st.set_page_config(
    page_title="Bengaluru Traffic KDD Dashboard",
    page_icon="🚦",
    layout="wide",
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
REQUIRED_FILES = [
    "overview_stats.json",
    "algorithm_comparison.csv",
    "k_tuning_metrics.csv",
    "cluster_profiles.csv",
    "pca_cluster_sample.csv",
    "fpgrowth_itemsets.csv",
    "fpgrowth_rules.csv",
    "anomaly_summary.csv",
    "anomaly_samples.csv",
    "route_congestion_summary.csv",
]

ALGO_PCA_COL = {
    "K-Means": "kmeans_cluster",
    "DBSCAN": "dbscan_cluster",
    "BIRCH": "birch_cluster",
    "Agglomerative (subset)": "agglomerative_cluster",
    "Gaussian Mixture Model": "gmm_cluster",
}

VIEW_LEVEL_AREA_CORRIDORS = "Area-to-Area Corridors (Aggregated)"
VIEW_LEVEL_DEST_HUBS = "Destination Hubs (Aggregated)"
VIEW_LEVEL_EXACT_ROUTES = "Exact Stop-to-Stop Routes"

_STOP_SUFFIX_RE = re.compile(
    r"\s+(?:"
    r"\d+(?:st|nd|rd|th)\s+(?:Cross|Main)\b.*"
    r"|(?:Block|Stage|Phase|Sector)\s+[A-Za-z0-9]+\b.*"
    r"|[A-Z]\s+Sector\b.*"
    r"|(?:BBMP\s+Park|Childrens\s+Park|Senior\s+Citizen\s+Park|Musical\s+Fountain\s+Park|"
    r"Institute\s+of|Main\s+Road|Bus\s+Stop|Auto\s+Stand|Circle\s+Point|Community\s+Hall|"
    r"Traffic\s+Junction|Namma\s+Metro\s+Gate|Government\s+School|Metro\s+Gate|Metro\s+Station|"
    r"Central|Market|Lake|Police\s+Station|Post\s+Office|Temple|Signal|Garden|Mall|Hospital|"
    r"Office|Apartments|Colony|School|Chowk|Square|Point|Hub|Depot|Extension|Gate|Junction|"
    r"Station|Terminal|East|West|North|South)\b.*"
    r")$",
    flags=re.IGNORECASE,
)
_OPTIONAL_AREA_SUFFIX_RE = re.compile(r"\s+(?:Circle|Cross|Layout)$", flags=re.IGNORECASE)


def build_area_lookup(stops: list[str] | pd.Index) -> dict[str, str]:
    """Map granular stop/landmark names to broader Bengaluru area names."""
    base_pass = {}
    for raw in stops:
        s = str(raw).strip()
        stripped = _STOP_SUFFIX_RE.sub("", s).strip()
        base_pass[s] = stripped or s
    known_bases = set(base_pass.values())
    lookup = {}
    for s, base in base_pass.items():
        cand = _OPTIONAL_AREA_SUFFIX_RE.sub("", base).strip()
        lookup[s] = cand if (cand and cand in known_bases) else base
    return lookup


@st.cache_data(show_spinner="Aggregating Bengaluru routes...")
def get_route_view_df(routes_df: pd.DataFrame, view_level: str) -> pd.DataFrame:
    """Return routes aggregated to the requested view level using observation-weighted averages."""
    if view_level == VIEW_LEVEL_EXACT_ROUTES:
        return routes_df

    src_series = routes_df["source_location"].fillna("Unknown").astype(str).str.strip()
    dst_series = routes_df["destination_location"].fillna("Unknown").astype(str).str.strip()
    unique_stops = pd.Index(src_series.unique()).union(pd.Index(dst_series.unique()))
    area_lookup = build_area_lookup(unique_stops)

    obs = routes_df["observations"].to_numpy(dtype=np.float64)
    dst_area = dst_series.map(area_lookup)

    weighted_cols = {
        "observations": obs,
        "_w_mean_speed": routes_df["mean_speed"].to_numpy(dtype=np.float64) * obs,
        "_w_mean_travel_time": routes_df["mean_travel_time"].to_numpy(dtype=np.float64) * obs,
        "_w_mean_distance": routes_df["mean_distance"].to_numpy(dtype=np.float64) * obs,
        "_w_mean_vehicle_capacity_ratio": routes_df["mean_vehicle_capacity_ratio"].to_numpy(dtype=np.float64) * obs,
        "_w_mean_delay_per_km": routes_df["mean_delay_per_km"].to_numpy(dtype=np.float64) * obs,
        "_w_high_congestion_share": routes_df["high_congestion_share"].to_numpy(dtype=np.float64) * obs,
        "_w_lat_dest": routes_df["lat_dest"].to_numpy(dtype=np.float64) * obs,
        "_w_lon_dest": routes_df["lon_dest"].to_numpy(dtype=np.float64) * obs,
    }

    if view_level == VIEW_LEVEL_AREA_CORRIDORS:
        src_area = src_series.map(area_lookup)
        weighted_cols["source_location"] = src_area
        weighted_cols["destination_location"] = dst_area
        weighted_cols["_w_lat_src"] = routes_df["lat_src"].to_numpy(dtype=np.float64) * obs
        weighted_cols["_w_lon_src"] = routes_df["lon_src"].to_numpy(dtype=np.float64) * obs
        group_cols = ["source_location", "destination_location"]
    else:
        weighted_cols["destination_location"] = dst_area
        group_cols = ["destination_location"]

    agg_df = pd.DataFrame(weighted_cols).groupby(group_cols, sort=False, as_index=False).sum()
    tot_obs = agg_df["observations"].to_numpy(dtype=np.float64)
    safe_obs = np.where(tot_obs > 0, tot_obs, 1.0)

    metric_names = [
        "mean_speed",
        "mean_travel_time",
        "mean_distance",
        "mean_vehicle_capacity_ratio",
        "mean_delay_per_km",
        "high_congestion_share",
        "lat_dest",
        "lon_dest",
    ]
    if view_level == VIEW_LEVEL_AREA_CORRIDORS:
        metric_names.extend(["lat_src", "lon_src"])

    for col in metric_names:
        agg_df[col] = agg_df.pop(f"_w_{col}").to_numpy(dtype=np.float64) / safe_obs

    agg_df["observations"] = agg_df["observations"].round().astype(int)
    agg_df = agg_df.sort_values(["high_congestion_share", "observations"], ascending=[False, False]).reset_index(drop=True)
    return agg_df


def check_outputs_ready() -> tuple[bool, list[str]]:
    if not OUTPUT_DIR.exists():
        return False, REQUIRED_FILES
    missing = [f for f in REQUIRED_FILES if not (OUTPUT_DIR / f).exists()]
    return len(missing) == 0, missing


@st.cache_data(show_spinner=False)
def load_json(filename: str) -> dict:
    with open(OUTPUT_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(OUTPUT_DIR / filename)


def render_missing_outputs_screen(missing: list[str]) -> None:
    st.title("🚦 Bengaluru Traffic KDD Dashboard")
    st.warning(
        "Precomputed `outputs/` files were not found locally. This dashboard loads "
        "lightweight summaries without touching the 2.1M-row raw dataset."
    )
    st.markdown(
        """
### How to generate `outputs/`
1. Upload and run **`Bangalore_Traffic_KDD_Project.ipynb`** on Kaggle using the dataset:
   `/kaggle/input/datasets/asshridattaaigal/bangalore-traffic-analysis-dataset/bangalore_routes.csv`
2. Download the generated **`outputs/`** folder from Kaggle (`/kaggle/working/outputs`).
3. Place the **`outputs/`** folder in the same directory as **`app.py`**:
   `{output_dir}`
4. Refresh this Streamlit app.
        """.format(output_dir=OUTPUT_DIR)
    )
    with st.expander("Missing output files", expanded=True):
        for fname in missing:
            st.write(f"- `outputs/{fname}`")
    st.stop()


def make_histogram_figure(hist_dict: dict, title: str, xlabel: str, color: str) -> go.Figure:
    edges = np.asarray(hist_dict["bin_edges"], dtype=float)
    counts = np.asarray(hist_dict["counts"], dtype=int)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges) * 0.92
    fig = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=counts,
                width=widths,
                marker_color=color,
                hovertemplate=f"{xlabel}: %{{x:.2f}}<br>Records: %{{y:,}}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title="Records",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def main() -> None:
    ready, missing = check_outputs_ready()
    if not ready:
        render_missing_outputs_screen(missing)

    overview = load_json("overview_stats.json")
    algo_df = load_csv("algorithm_comparison.csv")
    k_df = load_csv("k_tuning_metrics.csv")
    profiles_df = load_csv("cluster_profiles.csv")
    pca_df = load_csv("pca_cluster_sample.csv")
    itemsets_df = load_csv("fpgrowth_itemsets.csv")
    rules_df = load_csv("fpgrowth_rules.csv")
    anom_summary_df = load_csv("anomaly_summary.csv")
    anom_samples_df = load_csv("anomaly_samples.csv")
    routes_df = load_csv("route_congestion_summary.csv")

    st.title("🚦 Bengaluru Urban Traffic KDD Dashboard")
    st.caption(
        "Interactive exploration of precomputed KDD pattern mining, clustering, "
        "association rules, and anomaly detection outputs."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview & Data Quality",
        "Bengaluru Traffic Hotspot Map",
        "Clustering & Model Comparison",
        "Association Rules (FP-Growth)",
        "Anomaly Inspector",
    ])

    # ------------------------------------------------------------------
    # TAB 1: Overview & Data Quality
    # ------------------------------------------------------------------
    with tab1:
        info = overview["dataset_info"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Raw Rows", f"{info['raw_rows']:,}")
        c2.metric("Cleaned Bengaluru Rows", f"{info['cleaned_rows']:,}")
        c3.metric("Retention Rate", f"{info['retention_rate_pct']:.2f}%")
        c4.metric("Excluded Rows", f"{info['excluded_rows']:,}")
        min_filter_obs = int(info.get("min_route_observations_filter", 20))
        is_unfiltered_fallback = (
            info.get("unique_routes_filtered_ge20") == info.get("unique_routes_all")
            or int(routes_df["observations"].max()) < min_filter_obs
        )
        route_metric_label = (
            "Unique Routes"
            if is_unfiltered_fallback
            else f"Qualified Routes (≥{min_filter_obs} obs)"
        )
        c5.metric(route_metric_label, f"{info['unique_routes_filtered_ge20']:,}")

        st.subheader("Data Cleaning & Quality Audit")
        q_col1, q_col2 = st.columns([1.1, 1.3])
        with q_col1:
            quality_table = pd.DataFrame([
                {"Stage / Flag": "Raw CSV Records", "Rows": info["raw_rows"]},
                {"Stage / Flag": "Exact Duplicates Removed", "Rows": info["exact_duplicates_removed"]},
                {"Stage / Flag": "Rows After Deduplication", "Rows": info["rows_after_dedup"]},
                {"Stage / Flag": "Outside Bengaluru Envelope (12.6–13.3°N, 77.2–78.0°E)", "Rows": info["outside_bengaluru_envelope"]},
                {"Stage / Flag": "Invalid Physical Values (≤0 speed/dist/time)", "Rows": info["invalid_physical_values"]},
                {"Stage / Flag": "Cleaned Analysis Dataset", "Rows": info["cleaned_rows"]},
            ])
            st.dataframe(quality_table, use_container_width=True, hide_index=True)

            missing_map = overview.get("missing_before_imputation", {})
            if missing_map:
                st.caption("Missing values imputed before filtering:")
                st.dataframe(
                    pd.DataFrame(
                        [{"Column": k, "Missing Count": v} for k, v in missing_map.items()]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No missing values detected after deduplication.")

        with q_col2:
            cong_df = pd.DataFrame(overview["congestion_breakdown"])
            fig_cong = px.bar(
                cong_df,
                x="congestion_level",
                y="records",
                color="congestion_level",
                color_discrete_map={"Low": "#2ca02c", "Moderate": "#ffbf00", "High": "#d62728"},
                text=cong_df["share_pct"].map(lambda x: f"{x:.1f}%"),
                title="Congestion Level Breakdown (Rule-Based Operational Categories)",
            )
            fig_cong.update_layout(showlegend=False, height=340, xaxis_title="Congestion Level", yaxis_title="Records")
            st.plotly_chart(fig_cong, use_container_width=True)

        st.subheader("Congestion Category Summary")
        st.dataframe(
            cong_df.rename(columns={
                "congestion_level": "Level",
                "records": "Records",
                "share_pct": "Share (%)",
                "mean_speed": "Mean Speed (km/h)",
                "mean_travel_time": "Mean Travel Time (min)",
                "mean_vehicle_capacity_ratio": "Mean Veh/Cap Ratio",
                "mean_delay_per_km": "Mean Delay/km (min/km)",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Precomputed Exploratory Distributions")
        h1, h2, h3 = st.columns(3)
        hists = overview.get("histograms", {})
        with h1:
            if "speed" in hists:
                st.plotly_chart(
                    make_histogram_figure(hists["speed"], "Speed Distribution", "Speed (km/h)", "#1f77b4"),
                    use_container_width=True,
                )
        with h2:
            if "travel_time_p99" in hists:
                st.plotly_chart(
                    make_histogram_figure(hists["travel_time_p99"], "Travel Time (≤99th pctl)", "Travel Time (min)", "#ff7f0e"),
                    use_container_width=True,
                )
        with h3:
            if "vehicle_capacity_ratio" in hists:
                st.plotly_chart(
                    make_histogram_figure(hists["vehicle_capacity_ratio"], "Vehicle-to-Capacity Ratio", "Ratio", "#9467bd"),
                    use_container_width=True,
                )

        p1, p2 = st.columns(2)
        with p1:
            hourly_df = pd.DataFrame(overview.get("hourly_profile", []))
            if not hourly_df.empty:
                hourly_df["high_cong_pct"] = hourly_df["high_congestion_share"] * 100.0
                fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
                fig_hr.add_trace(
                    go.Scatter(x=hourly_df["hour"], y=hourly_df["mean_speed"], mode="lines+markers", name="Mean Speed (km/h)"),
                    secondary_y=False,
                )
                fig_hr.add_trace(
                    go.Bar(x=hourly_df["hour"], y=hourly_df["high_cong_pct"], name="High Congestion (%)", opacity=0.45, marker_color="#d62728"),
                    secondary_y=True,
                )
                fig_hr.update_layout(title="Hourly Speed & High-Congestion Profile", height=340, xaxis_title="Hour of Day")
                fig_hr.update_yaxes(title_text="Mean Speed (km/h)", secondary_y=False)
                fig_hr.update_yaxes(title_text="High Congestion (%)", secondary_y=True)
                st.plotly_chart(fig_hr, use_container_width=True)

        with p2:
            weather_df = pd.DataFrame(overview.get("weather_profile", []))
            if not weather_df.empty:
                weather_df["high_cong_pct"] = (weather_df["high_congestion_share"] * 100.0).round(2)
                fig_w = px.bar(
                    weather_df,
                    x="weather",
                    y="high_cong_pct",
                    color="mean_speed",
                    color_continuous_scale="RdYlGn",
                    text="high_cong_pct",
                    title="Weather Impact: High Congestion Share (%) & Mean Speed",
                )
                fig_w.update_layout(height=340, xaxis_title="Weather", yaxis_title="High Congestion (%)")
                st.plotly_chart(fig_w, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Bengaluru Traffic Hotspot Map
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Bengaluru Corridor & Hotspot Map")
        view_level = st.radio(
            "View Level",
            [VIEW_LEVEL_AREA_CORRIDORS, VIEW_LEVEL_DEST_HUBS, VIEW_LEVEL_EXACT_ROUTES],
            horizontal=True,
        )
        active_routes_df = get_route_view_df(routes_df, view_level)
        is_dest_hubs = view_level == VIEW_LEVEL_DEST_HUBS

        f1, f2, f3, f4 = st.columns(4)
        min_obs_data = int(active_routes_df["observations"].min())
        max_obs_data = int(active_routes_df["observations"].max())
        if max_obs_data <= min_obs_data:
            min_obs = min_obs_data
            f1.metric("Min Observations", f"{min_obs:,}")
            f1.caption("All entries share the same observation count.")
        else:
            if view_level == VIEW_LEVEL_EXACT_ROUTES:
                default_obs = max(min_obs_data, min(2, max_obs_data))
            else:
                default_obs = max(min_obs_data, min(20, max_obs_data))
            min_obs = f1.slider(
                "Min Route Observations",
                min_value=min_obs_data,
                max_value=max_obs_data,
                value=default_obs,
            )

        min_cong_pct = f2.slider("Min High-Congestion Share (%)", min_value=0, max_value=100, value=0)
        if is_dest_hubs:
            map_mode = "Hotspot Points Only"
            f3.selectbox("Map Layer", ["Hotspot Points Only"], disabled=True)
        else:
            map_mode = f3.selectbox("Map Layer", ["Hotspot Points + Route Arcs", "Hotspot Points Only", "Route Arcs Only"])

        max_top_n = min(2000, max(1, len(active_routes_df)))
        min_top_n = min(50, max_top_n)
        if max_top_n <= min_top_n:
            top_n = max_top_n
            f4.metric("Max Plotted", f"{top_n:,}")
        else:
            top_n = f4.slider(
                "Max Routes Plotted",
                min_value=min_top_n,
                max_value=max_top_n,
                value=min(400, max_top_n),
            )

        filtered_routes = active_routes_df.loc[
            (active_routes_df["observations"] >= min_obs)
            & (active_routes_df["high_congestion_share"] * 100.0 >= min_cong_pct)
        ].copy()

        m1, m2, m3 = st.columns(3)
        m1.metric("Matching Hubs" if is_dest_hubs else "Matching Corridors", f"{len(filtered_routes):,}")
        if not filtered_routes.empty:
            m2.metric("Avg High-Congestion Share", f"{filtered_routes['high_congestion_share'].mean() * 100:.1f}%")
            m3.metric("Avg Corridor Speed", f"{filtered_routes['mean_speed'].mean():.1f} km/h")
        else:
            m2.metric("Avg High-Congestion Share", "—")
            m3.metric("Avg Corridor Speed", "—")

        if filtered_routes.empty:
            st.info("No routes match the current filter thresholds. Lower the minimum observations or congestion threshold.")
        else:
            plot_routes = filtered_routes.head(top_n).copy()
            plot_routes["high_cong_pct"] = (plot_routes["high_congestion_share"] * 100.0).round(1)
            plot_routes["mean_speed_rnd"] = plot_routes["mean_speed"].round(1)
            plot_routes["mean_tt_rnd"] = plot_routes["mean_travel_time"].round(1)

            # Color gradient: green (low congestion) -> amber -> red (high congestion)
            share = np.clip(plot_routes["high_congestion_share"].to_numpy(), 0.0, 1.0)
            plot_routes["r"] = np.clip((share * 2.0) * 235, 35, 235).astype(int)
            plot_routes["g"] = np.clip(((1.0 - share) * 2.0) * 200, 35, 200).astype(int)
            plot_routes["b"] = 45
            plot_routes["radius"] = np.clip(np.sqrt(plot_routes["observations"].to_numpy()) * 35.0, 120.0, 900.0)

            layers = []
            if not is_dest_hubs and "Arcs" in map_mode:
                layers.append(
                    pdk.Layer(
                        "ArcLayer",
                        data=plot_routes,
                        get_source_position="[lon_src, lat_src]",
                        get_target_position="[lon_dest, lat_dest]",
                        get_source_color="[r, g, b, 140]",
                        get_target_color="[r, g, b, 220]",
                        get_width=2,
                        pickable=True,
                        auto_highlight=True,
                    )
                )
            if is_dest_hubs or "Points" in map_mode:
                layers.append(
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=plot_routes,
                        get_position="[lon_dest, lat_dest]",
                        get_fill_color="[r, g, b, 195]",
                        get_radius="radius",
                        pickable=True,
                        auto_highlight=True,
                    )
                )

            view_state = pdk.ViewState(
                latitude=float(plot_routes["lat_dest"].median()),
                longitude=float(plot_routes["lon_dest"].median()),
                zoom=10.6,
                pitch=30 if (not is_dest_hubs and "Arcs" in map_mode) else 0,
            )
            title_html = (
                "<b>{destination_location}</b><br/>"
                if is_dest_hubs
                else "<b>{source_location} → {destination_location}</b><br/>"
            )
            tooltip = {
                "html": (
                    f"{title_html}"
                    "High Congestion: <b>{high_cong_pct}%</b><br/>"
                    "Mean Speed: <b>{mean_speed_rnd} km/h</b><br/>"
                    "Mean Travel Time: {mean_tt_rnd} min<br/>"
                    "Observations: {observations}"
                ),
                "style": {"backgroundColor": "#1e293b", "color": "white", "fontSize": "12px"},
            }
            st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view_state, tooltip=tooltip))

            if is_dest_hubs:
                st.subheader("Top Congested Destination Hubs")
                display_cols = [
                    "destination_location", "observations",
                    "high_congestion_share", "mean_speed", "mean_travel_time",
                    "mean_distance", "mean_vehicle_capacity_ratio", "mean_delay_per_km",
                ]
            else:
                st.subheader(
                    "Top Congested Area-to-Area Corridors"
                    if view_level == VIEW_LEVEL_AREA_CORRIDORS
                    else "Top Congested Routes"
                )
                display_cols = [
                    "source_location", "destination_location", "observations",
                    "high_congestion_share", "mean_speed", "mean_travel_time",
                    "mean_distance", "mean_vehicle_capacity_ratio", "mean_delay_per_km",
                ]

            table_df = filtered_routes[display_cols].copy()
            table_df["high_congestion_share"] = (table_df["high_congestion_share"] * 100.0).round(2)
            rename_map = {
                "source_location": "Source Area" if view_level == VIEW_LEVEL_AREA_CORRIDORS else "Source",
                "destination_location": (
                    "Destination Hub"
                    if is_dest_hubs
                    else ("Destination Area" if view_level == VIEW_LEVEL_AREA_CORRIDORS else "Destination")
                ),
                "observations": "Observations",
                "high_congestion_share": "High Congestion (%)",
                "mean_speed": "Mean Speed (km/h)",
                "mean_travel_time": "Mean Travel Time (min)",
                "mean_distance": "Mean Distance (km)",
                "mean_vehicle_capacity_ratio": "Mean Veh/Cap",
                "mean_delay_per_km": "Mean Delay/km",
            }
            table_df = table_df.rename(columns=rename_map)
            st.dataframe(table_df.head(200), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: Clustering & Model Comparison
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("5-Algorithm Clustering Comparison")
        cmeta = overview.get("clustering_meta", {})
        st.caption(
            f"Traffic-state features: `{', '.join(cmeta.get('cluster_features', []))}` | "
            f"Sample: `{cmeta.get('sample_size', 0):,}` rows | "
            f"Selected `k = {cmeta.get('chosen_k', '?')}` | "
            f"DBSCAN `eps = {cmeta.get('dbscan_eps', '?')}` (min_samples={cmeta.get('dbscan_min_samples', 20)})"
        )

        st.dataframe(algo_df.round(4), use_container_width=True, hide_index=True)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            fig_sil = px.bar(
                algo_df,
                x="algorithm",
                y="silhouette",
                color="algorithm",
                text=algo_df["silhouette"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "N/A"),
                title="Silhouette Score (Higher is Better)",
            )
            fig_sil.update_layout(showlegend=False, height=320, xaxis_title="", yaxis_title="Silhouette")
            st.plotly_chart(fig_sil, use_container_width=True)
        with m_col2:
            fig_dbi = px.bar(
                algo_df,
                x="algorithm",
                y="davies_bouldin",
                color="algorithm",
                text=algo_df["davies_bouldin"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "N/A"),
                title="Davies–Bouldin Index (Lower is Better)",
            )
            fig_dbi.update_layout(showlegend=False, height=320, xaxis_title="", yaxis_title="Davies–Bouldin")
            st.plotly_chart(fig_dbi, use_container_width=True)

        st.subheader("Hyperparameter Tuning Curves")
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            fig_k = make_subplots(specs=[[{"secondary_y": True}]])
            fig_k.add_trace(
                go.Scatter(x=k_df["k"], y=k_df["inertia"], mode="lines+markers", name="Inertia (Elbow)"),
                secondary_y=False,
            )
            fig_k.add_trace(
                go.Scatter(x=k_df["k"], y=k_df["silhouette"], mode="lines+markers", name="Silhouette Score"),
                secondary_y=True,
            )
            if "chosen_k" in cmeta:
                fig_k.add_vline(x=cmeta["chosen_k"], line_dash="dash", line_color="red")
            fig_k.update_layout(title="K-Means k = 2..8 Sweep (Elbow & Silhouette)", height=340, xaxis_title="k")
            fig_k.update_yaxes(title_text="Inertia", secondary_y=False)
            fig_k.update_yaxes(title_text="Silhouette Score", secondary_y=True)
            st.plotly_chart(fig_k, use_container_width=True)

        with t_col2:
            kcurve = cmeta.get("k_distance_curve", {})
            if kcurve.get("quantiles") and kcurve.get("distances"):
                fig_eps = go.Figure()
                fig_eps.add_trace(
                    go.Scatter(
                        x=kcurve["quantiles"],
                        y=kcurve["distances"],
                        mode="lines",
                        name="20-NN Distance",
                        line=dict(color="#9467bd"),
                    )
                )
                if "dbscan_eps" in cmeta:
                    fig_eps.add_hline(
                        y=cmeta["dbscan_eps"],
                        line_dash="dash",
                        line_color="red",
                        annotation_text=f"Chosen eps={cmeta['dbscan_eps']:.3f}",
                    )
                fig_eps.update_layout(
                    title="DBSCAN 20-NN k-Distance Curve",
                    xaxis_title="Sample Percentile (%)",
                    yaxis_title="Distance to 20th Nearest Neighbor",
                    height=340,
                )
                st.plotly_chart(fig_eps, use_container_width=True)

        st.subheader("Cluster Profiles & 2D PCA Projection")
        available_algos = [a for a in ALGO_PCA_COL if a in profiles_df["algorithm"].unique()]
        selected_algo = st.selectbox("Select Clustering Algorithm to Inspect", available_algos)

        prof_sub = profiles_df.loc[profiles_df["algorithm"] == selected_algo].drop(columns=["algorithm"])
        st.dataframe(prof_sub.round(3), use_container_width=True, hide_index=True)

        pca_col = ALGO_PCA_COL[selected_algo]
        if pca_col in pca_df.columns:
            pca_plot_df = pca_df.copy()
            pca_plot_df["cluster_label"] = pca_plot_df[pca_col].astype(str)
            pca_var = cmeta.get("pca_explained_variance_ratio", [0.0, 0.0])
            fig_pca = px.scatter(
                pca_plot_df,
                x="pca_1",
                y="pca_2",
                color="cluster_label",
                opacity=0.65,
                hover_data=["speed", "vehicle_capacity_ratio", "delay_per_km", "congestion_level", "weather", "hour"],
                title=f"2D PCA Cluster Projection — {selected_algo} (n={len(pca_plot_df):,})",
                labels={
                    "pca_1": f"PC1 ({pca_var[0]:.1%} variance)",
                    "pca_2": f"PC2 ({pca_var[1]:.1%} variance)",
                    "cluster_label": "Cluster",
                },
            )
            fig_pca.update_traces(marker=dict(size=5))
            fig_pca.update_layout(height=480)
            st.plotly_chart(fig_pca, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Association Rules Explorer (FP-Growth)
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Non-Tautological FP-Growth Rules (Context → Congestion)")
        st.caption(
            "Mined strictly from external context items (`Weather`, `Day`, `HourBand`, `SignalBand`, `DistanceBand`) "
            "against `Congestion=...`, excluding `speed` and `vehicle_capacity_ratio`."
        )

        r1, r2, r3 = st.columns(3)
        min_sup_data = float(rules_df["support"].min()) if not rules_df.empty else 0.01
        max_sup_data = float(rules_df["support"].max()) if not rules_df.empty else 0.50
        min_sup = r1.slider("Min Support", min_value=0.01, max_value=max(0.10, round(max_sup_data, 2)), value=max(0.02, round(min_sup_data, 2)), step=0.005)
        min_conf = r2.slider("Min Confidence", min_value=0.25, max_value=1.00, value=0.40, step=0.05)
        max_lift_data = float(rules_df["lift"].max()) if not rules_df.empty else 3.0
        min_lift = r3.slider("Min Lift", min_value=1.00, max_value=max(2.0, round(max_lift_data, 1)), value=1.05, step=0.05)

        rf1, rf2, rf3 = st.columns([1.2, 1.2, 1.2])
        weather_items = sorted({
            tok.split("=", 1)[1]
            for s in pd.concat([rules_df["antecedents"], rules_df["consequents"]]).dropna()
            for tok in str(s).split(", ")
            if tok.startswith("Weather=")
        })
        weather_choice = rf1.selectbox("Filter by Weather Condition", ["All"] + weather_items)
        peak_choice = rf2.selectbox(
            "Filter by Peak / Time Band",
            ["All", "Peak (Morning/Evening)", "MorningPeak", "EveningPeak", "Midday", "Night"],
        )
        only_cong = rf3.checkbox("Only rules predicting Congestion=...", value=True)

        filt_rules = rules_df.loc[
            (rules_df["support"] >= min_sup)
            & (rules_df["confidence"] >= min_conf)
            & (rules_df["lift"] >= min_lift)
        ].copy()

        if only_cong and "consequent_is_congestion" in filt_rules.columns:
            filt_rules = filt_rules.loc[filt_rules["consequent_is_congestion"]]

        combined_text = filt_rules["antecedents"].astype(str) + ", " + filt_rules["consequents"].astype(str)
        if weather_choice != "All":
            filt_rules = filt_rules.loc[combined_text.str.contains(f"Weather={weather_choice}", regex=False)]
            combined_text = filt_rules["antecedents"].astype(str) + ", " + filt_rules["consequents"].astype(str)

        if peak_choice == "Peak (Morning/Evening)":
            filt_rules = filt_rules.loc[
                combined_text.str.contains("MorningPeak|EveningPeak", regex=True)
            ]
        elif peak_choice != "All":
            filt_rules = filt_rules.loc[
                combined_text.str.contains(f"HourBand={peak_choice}", regex=False)
            ]

        k1, k2, k3 = st.columns(3)
        k1.metric("Matching Rules", f"{len(filt_rules):,}")
        k2.metric("Max Lift", f"{filt_rules['lift'].max():.3f}" if not filt_rules.empty else "—")
        k3.metric("Max Confidence", f"{filt_rules['confidence'].max():.1%}" if not filt_rules.empty else "—")

        if filt_rules.empty:
            st.info("No association rules match the selected thresholds/filters. Try relaxing support, confidence, or lift.")
        else:
            fig_rules = px.scatter(
                filt_rules.head(300),
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                color_continuous_scale="Turbo",
                hover_data=["antecedents", "consequents", "lift"],
                title="Association Rules: Support vs. Confidence (Size & Color = Lift)",
            )
            fig_rules.update_layout(height=380)
            st.plotly_chart(fig_rules, use_container_width=True)

            st.dataframe(
                filt_rules[["antecedents", "consequents", "support", "confidence", "lift", "leverage"]]
                .sort_values(["lift", "confidence"], ascending=False)
                .reset_index(drop=True),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Explore Frequent Itemsets (FP-Growth)"):
            st.dataframe(itemsets_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 5: Anomaly Inspector
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Multi-Method Anomaly Summary (Robust IQR, DBSCAN Noise, Isolation Forest)")

        sample_summary = anom_summary_df.copy()
        st.dataframe(sample_summary, use_container_width=True, hide_index=True)

        fig_anom_bar = px.bar(
            sample_summary.loc[sample_summary["scope"] != "full"],
            x="method",
            y="anomaly_count",
            color="scope",
            text="anomaly_pct",
            title="Sample-Level Anomaly Counts & Method Overlaps (N = 30,000)",
        )
        fig_anom_bar.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_anom_bar.update_layout(height=360, xaxis_title="", yaxis_title="Flagged Records")
        st.plotly_chart(fig_anom_bar, use_container_width=True)

        st.subheader("Inspect Top Travel-Time Deviation Anomalies")
        a1, a2, a3 = st.columns(3)
        method_filter = a1.selectbox(
            "Detection Method Filter",
            [
                "Any Method Flagged",
                "All 3 Methods Consensus",
                "2+ Methods Consensus",
                "Robust IQR",
                "DBSCAN Noise",
                "Isolation Forest",
            ],
        )
        anom_weathers = ["All"] + sorted(anom_samples_df["weather"].dropna().astype(str).unique().tolist())
        anom_weather = a2.selectbox("Weather Filter", anom_weathers)
        max_abs_dev = float(anom_samples_df["travel_time_deviation"].abs().max()) if not anom_samples_df.empty else 50.0
        min_abs_dev = a3.slider("Min |Travel-Time Deviation| (min)", 0.0, max(10.0, round(max_abs_dev, 0)), 0.0, step=1.0)

        filt_anom = anom_samples_df.copy()
        if method_filter == "All 3 Methods Consensus":
            filt_anom = filt_anom.loc[filt_anom["methods_flagged_count"] == 3]
        elif method_filter == "2+ Methods Consensus":
            filt_anom = filt_anom.loc[filt_anom["methods_flagged_count"] >= 2]
        elif method_filter == "Robust IQR":
            filt_anom = filt_anom.loc[filt_anom["flag_iqr"].astype(bool)]
        elif method_filter == "DBSCAN Noise":
            filt_anom = filt_anom.loc[filt_anom["flag_dbscan"].astype(bool)]
        elif method_filter == "Isolation Forest":
            filt_anom = filt_anom.loc[filt_anom["flag_isoforest"].astype(bool)]

        if anom_weather != "All":
            filt_anom = filt_anom.loc[filt_anom["weather"].astype(str) == anom_weather]
        filt_anom = filt_anom.loc[filt_anom["travel_time_deviation"].abs() >= min_abs_dev].copy()

        if filt_anom.empty:
            st.info("No anomaly records match the selected filters.")
        else:
            filt_anom["consensus_label"] = filt_anom["methods_flagged_count"].map(
                {1: "1 Method", 2: "2 Methods", 3: "All 3 Methods"}
            ).fillna("Flagged")

            fig_anom_scat = px.scatter(
                filt_anom.head(1500),
                x="expected_travel_time_min",
                y="travel_time",
                color="consensus_label",
                color_discrete_map={"1 Method": "#636efa", "2 Methods": "#ffa15a", "All 3 Methods": "#ef553b"},
                hover_data=[
                    "source_location", "destination_location", "distance", "speed",
                    "travel_time_deviation", "weather", "hour",
                    "flag_iqr", "flag_dbscan", "flag_isoforest",
                ],
                title="Expected vs. Actual Travel Time for Flagged Anomalies",
                labels={
                    "expected_travel_time_min": "Expected Travel Time (min)",
                    "travel_time": "Actual Travel Time (min)",
                    "consensus_label": "Detector Consensus",
                },
            )
            max_axis = float(max(
                filt_anom["expected_travel_time_min"].head(1500).max(),
                filt_anom["travel_time"].head(1500).max(),
            ))
            fig_anom_scat.add_trace(
                go.Scatter(
                    x=[0, max_axis],
                    y=[0, max_axis],
                    mode="lines",
                    name="Expected = Actual (y = x)",
                    line=dict(color="gray", dash="dash"),
                )
            )
            fig_anom_scat.update_layout(height=420)
            st.plotly_chart(fig_anom_scat, use_container_width=True)

            st.dataframe(filt_anom.head(300), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
