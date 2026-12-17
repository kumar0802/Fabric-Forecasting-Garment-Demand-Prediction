"""Streamlit Garment Demand & Fabric Planner App."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from forecasting import (
    calculate_fabric_plan,
    evaluate_all_models,
    forecast_future,
    load_data,
    prepare_series,
)

st.set_page_config(
    page_title="Garment Demand & Fabric Planner",
    page_icon="🧵",
    layout="wide",
)

st.title("Garment Demand & Fabric Planner")
st.caption(
    "Compare ARIMA, SARIMA (s=12), SARIMAX (with promotions, unit price, and 2020 COVID disruption), "
    "and PyTorch LSTM on monthly garment orders, then plan fabric requirements."
)


@st.cache_data
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_data()


@st.cache_data
def run_evaluation(
    garment: str,
    test_months: int,
    lookback: int,
    lstm_epochs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orders, _ = get_datasets()
    series_df = prepare_series(orders, garment)
    metrics_df, pred_df = evaluate_all_models(
        series_df,
        test_months=test_months,
        lookback=lookback,
        lstm_epochs=lstm_epochs,
    )
    return series_df, metrics_df, pred_df


orders_df, fabric_df = get_datasets()
garments = fabric_df["garment"].tolist()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Configuration")
    selected_garment = st.selectbox("Garment Category", garments, index=garments.index("Dress"))
    fabric_row = fabric_df[fabric_df["garment"] == selected_garment].iloc[0]

    st.subheader("Evaluation Settings")
    test_months = st.slider("Test Window (months)", min_value=6, max_value=24, value=12, step=1)
    lookback = st.slider("LSTM Lookback Window (months)", min_value=6, max_value=24, value=12, step=1)
    lstm_epochs = st.slider("LSTM Training Epochs", min_value=50, max_value=400, value=200, step=50)

    st.subheader("Fabric Parameters")
    metres_per_piece = st.number_input(
        "Metres per Garment",
        min_value=0.1,
        max_value=10.0,
        value=float(fabric_row["metres_per_piece"]),
        step=0.1,
    )
    allowance_pct = st.number_input(
        "Wastage / Allowance (%)",
        min_value=0.0,
        max_value=50.0,
        value=float(fabric_row["allowance_pct"]),
        step=0.5,
    )

    st.subheader("Forward Forecast Settings")
    default_horizon = max(int(fabric_row["lead_time_months"]), 6)
    forecast_horizon = st.slider(
        "Forecast Horizon (months)",
        min_value=1,
        max_value=12,
        value=default_horizon,
        step=1,
    )

series_df, metrics_df, pred_df = run_evaluation(
    selected_garment,
    test_months=test_months,
    lookback=lookback,
    lstm_epochs=lstm_epochs,
)

best_model = metrics_df.iloc[0]["Model"]

# --- Top Fabric Info Banner ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Fabric Type", str(fabric_row["fabric"]))
col2.metric("Fabric Width", f"{int(fabric_row['width_inches'])} in")
col3.metric("Lead Time", f"{int(fabric_row['lead_time_months'])} months")
col4.metric("Best Model (Lowest RMSE)", best_model)

tab_eval, tab_plan, tab_data = st.tabs(
    ["Model Comparison (MAE & RMSE)", "Fabric Forecast Planner", "Historical Data"]
)

# --- Tab 1: Model Comparison ---
with tab_eval:
    st.subheader(f"Test Set Performance — Last {test_months} Months ({selected_garment})")
    left, right = st.columns([1, 2])

    with left:
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        fig_bar, ax_bar = plt.subplots(figsize=(5, 3.2))
        x = range(len(metrics_df))
        width = 0.35
        ax_bar.bar([i - width / 2 for i in x], metrics_df["MAE"], width=width, label="MAE")
        ax_bar.bar([i + width / 2 for i in x], metrics_df["RMSE"], width=width, label="RMSE")
        ax_bar.set_xticks(list(x))
        ax_bar.set_xticklabels(metrics_df["Model"])
        ax_bar.set_ylabel("Units")
        ax_bar.set_title("Error Comparison (Lower is Better)")
        ax_bar.legend()
        ax_bar.grid(axis="y", alpha=0.3)
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with right:
        fig_pred, ax_pred = plt.subplots(figsize=(9, 4.8))
        recent_hist = series_df.iloc[-(test_months + 18) : -test_months]
        ax_pred.plot(
            recent_hist.index,
            recent_hist["units_ordered"],
            color="#888888",
            linestyle="--",
            label="Recent History",
        )
        ax_pred.plot(
            pred_df.index,
            pred_df["Actual"],
            color="#111111",
            linewidth=2.5,
            marker="o",
            label="Actual (Test)",
        )
        colors = {
            "ARIMA": "#d62728",
            "SARIMA": "#ff7f0e",
            "SARIMAX": "#2ca02c",
            "LSTM": "#1f77b4",
        }
        for model_name in ["ARIMA", "SARIMA", "SARIMAX", "LSTM"]:
            ax_pred.plot(
                pred_df.index,
                pred_df[model_name],
                label=model_name,
                color=colors[model_name],
                linewidth=1.8,
            )
        ax_pred.set_title(f"{selected_garment}: Actual vs Model Forecasts (Test Window)")
        ax_pred.set_ylabel("Units Ordered")
        ax_pred.grid(alpha=0.3)
        ax_pred.legend()
        st.pyplot(fig_pred)
        plt.close(fig_pred)

# --- Tab 2: Fabric Forecast Planner ---
with tab_plan:
    st.subheader(f"Forward Demand & Fabric Plan — Next {forecast_horizon} Months")

    last_date = series_df.index.max()
    future_dates = pd.date_range(
        start=last_date + pd.offsets.MonthBegin(1),
        periods=forecast_horizon,
        freq="MS",
    )
    future_labels = future_dates.strftime("%Y-%m").tolist()
    recent_avg_price = round(float(series_df["unit_price_usd"].tail(6).mean()), 2)

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        chosen_model = st.selectbox(
            "Forecasting Model",
            options=metrics_df["Model"].tolist(),
            index=0,
        )
    with p_col2:
        planned_price = st.number_input(
            "Assumed Unit Price (USD)",
            min_value=1.0,
            max_value=100.0,
            value=recent_avg_price,
            step=0.1,
        )
    with p_col3:
        promo_months = st.multiselect(
            "Planned Promotion Months",
            options=future_labels,
            default=[],
        )

    future_exog = pd.DataFrame(
        {
            "buyer_promo": [1 if m in promo_months else 0 for m in future_labels],
            "unit_price_usd": [planned_price] * forecast_horizon,
            "disruption": [0] * forecast_horizon,
        },
        index=future_dates,
    )

    forecast_units = forecast_future(
        series_df,
        model_name=chosen_model,
        future_exog=future_exog,
        lookback=lookback,
        lstm_epochs=lstm_epochs,
    )
    fabric_plan = calculate_fabric_plan(
        forecast_units,
        metres_per_piece=metres_per_piece,
        allowance_pct=allowance_pct,
    )

    total_units = int(fabric_plan["Forecasted Units"].sum())
    total_base_m = float(fabric_plan["Base Fabric (m)"].sum())
    total_with_allow_m = float(fabric_plan["Total Fabric w/ Allowance (m)"].sum())

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Forecasted Units", f"{total_units:,}")
    k2.metric("Base Fabric Needed", f"{total_base_m:,.1f} m")
    k3.metric(
        f"Total Fabric (incl. {allowance_pct:.1f}% allowance)",
        f"{total_with_allow_m:,.1f} m",
    )

    st.dataframe(fabric_plan, use_container_width=True, hide_index=True)

    fig_fut, ax_fut = plt.subplots(figsize=(10, 4))
    hist_tail = series_df.tail(24)
    ax_fut.plot(hist_tail.index, hist_tail["units_ordered"], label="Historical Orders", color="#555555")
    ax_fut.plot(
        forecast_units.index,
        forecast_units.values,
        label=f"{chosen_model} Forecast",
        color="#2ca02c",
        marker="o",
        linewidth=2.2,
    )
    ax_fut.set_title(f"{selected_garment} — 24-Month History & {forecast_horizon}-Month Forecast")
    ax_fut.set_ylabel("Units Ordered")
    ax_fut.grid(alpha=0.3)
    ax_fut.legend()
    st.pyplot(fig_fut)
    plt.close(fig_fut)

    csv_bytes = fabric_plan.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Fabric Plan (CSV)",
        data=csv_bytes,
        file_name=f"{selected_garment.lower()}_fabric_plan.csv",
        mime="text/csv",
    )

# --- Tab 3: Historical Data ---
with tab_data:
    st.subheader(f"Historical Monthly Orders ({selected_garment})")
    fig_hist, ax_hist = plt.subplots(figsize=(10, 4))
    ax_hist.plot(series_df.index, series_df["units_ordered"], color="#1f77b4", label="Units Ordered")

    disruption_pts = series_df[series_df["disruption"] == 1]
    if not disruption_pts.empty:
        ax_hist.scatter(
            disruption_pts.index,
            disruption_pts["units_ordered"],
            color="#d62728",
            zorder=5,
            label="2020 COVID Disruption",
        )
    promo_pts = series_df[series_df["buyer_promo"] == 1]
    if not promo_pts.empty:
        ax_hist.scatter(
            promo_pts.index,
            promo_pts["units_ordered"],
            color="#ff7f0e",
            marker="^",
            zorder=4,
            label="Buyer Promo",
        )
    ax_hist.set_ylabel("Units Ordered")
    ax_hist.grid(alpha=0.3)
    ax_hist.legend()
    st.pyplot(fig_hist)
    plt.close(fig_hist)

    st.dataframe(series_df.reset_index(), use_container_width=True, hide_index=True)
