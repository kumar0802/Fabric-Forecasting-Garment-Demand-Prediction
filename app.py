import io
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Fabric Forecasting AI",
    page_icon="🧵",
    layout="wide",
)

st.title("🧵 Fabric Forecasting & Garment Demand Prediction")
st.caption("Forecast garment demand, compare forecasting models, and generate a fabric procurement plan.")

REQUIRED_ORDER_COLUMNS = [
    "month", "garment", "units_ordered", "unit_price_usd",
    "buyer_promo", "disruption",
]
REQUIRED_FABRIC_COLUMNS = [
    "garment", "fabric", "metres_per_piece",
    "allowance_pct", "lead_time_months",
]


def load_orders(source):
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    missing = [c for c in REQUIRED_ORDER_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Orders CSV is missing columns: {', '.join(missing)}")
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    for col in ["units_ordered", "unit_price_usd", "buyer_promo", "disruption"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["garment"] = df["garment"].astype(str).str.strip()
    df = df.dropna(subset=REQUIRED_ORDER_COLUMNS)
    df["month"] = df["month"].dt.to_period("M").dt.to_timestamp()
    df = df.sort_values(["garment", "month"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("The orders CSV has no valid data rows.")
    if (df["unit_price_usd"] <= 0).any():
        raise ValueError("unit_price_usd must be greater than zero.")
    if (df["units_ordered"] < 0).any():
        raise ValueError("units_ordered cannot be negative.")
    if df.duplicated(["garment", "month"]).any():
        raise ValueError("There must be only one row per garment per month. Remove or combine duplicate months.")
    return df


def load_fabric(source):
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    missing = [c for c in REQUIRED_FABRIC_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Fabric CSV is missing columns: {', '.join(missing)}")
    df["garment"] = df["garment"].astype(str).str.strip()
    for col in ["metres_per_piece", "allowance_pct", "lead_time_months"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_FABRIC_COLUMNS)
    if df["garment"].duplicated().any():
        raise ValueError("Fabric CSV must contain only one row per garment.")
    if (df["metres_per_piece"] <= 0).any():
        raise ValueError("metres_per_piece must be greater than zero.")
    return df.set_index("garment")


def price_gap(price):
    log_price = np.log(price)
    return log_price - log_price.rolling(12, min_periods=1).mean()


def validate_monthly_history(frame, test_size, lookback):
    if len(frame) <= test_size + max(12, lookback):
        raise ValueError(
            f"Not enough monthly history: found {len(frame)} months. "
            f"Use more data or reduce TEST/LOOKBACK."
        )
    expected = pd.date_range(frame["month"].min(), frame["month"].max(), freq="MS")
    actual = pd.DatetimeIndex(frame["month"])
    missing = expected.difference(actual)
    if len(missing):
        examples = ", ".join(d.strftime("%b %Y") for d in missing[:5])
        raise ValueError(
            f"Monthly data has gaps ({len(missing)} missing month(s), e.g. {examples}). "
            "Add the missing months to the CSV before forecasting."
        )


def prepare_lstm(frame, test_size):
    train_units = frame["units_ordered"].iloc[:-test_size]
    low, high = float(train_units.min()), float(train_units.max())
    scale = high - low
    if scale <= 0:
        scale = 1.0

    normalized_units = (frame["units_ordered"].to_numpy() - low) / scale
    rolling_price = (
        frame["unit_price_usd"]
        / frame["unit_price_usd"].rolling(12, min_periods=1).mean()
        - 1
    )
    angle = 2 * np.pi * frame["month"].dt.month.to_numpy() / 12

    features = np.column_stack([
        pd.Series(normalized_units).shift(1).to_numpy(),
        rolling_price.to_numpy() * 10,
        frame["buyer_promo"].to_numpy(),
        frame["disruption"].to_numpy(),
        np.sin(angle),
        np.cos(angle),
    ]).astype("float32")

    return features, normalized_units.astype("float32"), low, scale


def train_lstm_model(all_orders, lookback, test_size, use_cnn, epochs):
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Run: pip install tensorflow"
        ) from exc

    x_samples, y_samples = [], []
    for _, frame in all_orders.groupby("garment"):
        frame = frame.sort_values("month").reset_index(drop=True)
        validate_monthly_history(frame, test_size, lookback)
        features, units, _, _ = prepare_lstm(frame, test_size)

        for t in range(lookback, len(features) - test_size):
            window = features[t - lookback + 1:t + 1]
            if np.isnan(window).any():
                continue
            x_samples.append(window)
            y_samples.append(units[t])

    if not x_samples:
        raise ValueError("No valid LSTM training sequences could be created.")

    X = np.asarray(x_samples, dtype="float32")
    y_train = np.asarray(y_samples, dtype="float32")

    tf.keras.utils.set_random_seed(42)
    inputs = layers.Input(shape=(lookback, X.shape[2]))
    x = inputs
    if use_cnn:
        x = layers.Conv1D(32, 3, padding="causal", activation="relu")(x)
    x = layers.LSTM(50, return_sequences=True)(x)
    x = layers.Attention()([x, x])
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(1)(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(
        X, y_train, epochs=epochs, batch_size=16, verbose=0
    )
    return model, history


def run_forecast(orders, fabric, garment, lookback, test_size,
                 horizon, use_lstm, use_cnn, epochs):
    selected = orders[orders["garment"] == garment].copy()
    selected = selected.sort_values("month").reset_index(drop=True)
    validate_monthly_history(selected, test_size, lookback)

    g = selected.set_index("month").asfreq("MS")
    if g[["units_ordered", "unit_price_usd", "buyer_promo", "disruption"]].isna().any().any():
        raise ValueError("Selected garment has missing monthly values. Complete the monthly data first.")

    g["price_gap"] = price_gap(g["unit_price_usd"])
    y = np.log(g["units_ordered"].clip(lower=1))
    exog_cols = ["price_gap", "buyer_promo", "disruption"]

    y_train, y_test = y.iloc[:-test_size], y.iloc[-test_size:]
    actual = g["units_ordered"].to_numpy()[-test_size:]
    forecasts = {}

    # Seasonal-naive baseline
    forecasts["Same month last year"] = (
        g["units_ordered"].shift(12).to_numpy()[-test_size:]
    )

    # ARIMA
    arima = SARIMAX(y_train, order=(1, 1, 1)).fit(disp=False, maxiter=500)
    forecasts["ARIMA"] = np.exp(arima.forecast(test_size)).to_numpy()

    # SARIMA
    sarima = SARIMAX(
        y_train, order=(1, 0, 0),
        seasonal_order=(0, 1, 1, 12), trend="c"
    ).fit(disp=False, maxiter=500)
    forecasts["SARIMA"] = np.exp(sarima.forecast(test_size)).to_numpy()

    # SARIMAX
    sarimax = SARIMAX(
        y_train,
        exog=g[exog_cols].iloc[:-test_size],
        order=(1, 0, 0),
        seasonal_order=(0, 1, 1, 12),
        trend="c",
    ).fit(disp=False, maxiter=500)
    forecasts["SARIMAX"] = np.exp(
        sarimax.forecast(test_size, exog=g[exog_cols].iloc[-test_size:])
    ).to_numpy()

    lstm_model = None
    lstm_history = None
    if use_lstm:
        lstm_model, lstm_history = train_lstm_model(
            orders, lookback, test_size, use_cnn, epochs
        )
        features, normalized_units, low, scale = prepare_lstm(selected, test_size)
        features = features.copy()
        predictions = []

        for t in range(len(features) - test_size, len(features)):
            window = features[t - lookback + 1:t + 1][None, :, :]
            if np.isnan(window).any():
                raise ValueError("LSTM prediction window contains missing values.")
            value = float(lstm_model.predict(window, verbose=0)[0, 0])
            predictions.append(value)
            if t + 1 < len(features):
                features[t + 1, 0] = value

        forecasts["LSTM + attention"] = (
            np.asarray(predictions) * scale + low
        )

    scores = pd.DataFrame({
        name: {
            "MAE": np.mean(np.abs(actual - prediction)),
            "RMSE": np.sqrt(np.mean((actual - prediction) ** 2)),
        }
        for name, prediction in forecasts.items()
    }).T.sort_values("MAE").round(2)

    # Future SARIMAX forecast
    future_dates = pd.date_range(
        g.index[-1] + pd.DateOffset(months=1),
        periods=horizon,
        freq="MS",
    )
    future = pd.DataFrame(index=future_dates)
    future["unit_price_usd"] = float(g["unit_price_usd"].tail(3).mean().round(2))
    future["buyer_promo"] = 0
    future["disruption"] = 0
    future["price_gap"] = price_gap(
        pd.concat([g["unit_price_usd"], future["unit_price_usd"]])
    ).iloc[-horizon:]

    final_model = SARIMAX(
        y, exog=g[exog_cols],
        order=(1, 0, 0),
        seasonal_order=(0, 1, 1, 12),
        trend="c",
    ).fit(disp=False, maxiter=500)

    result = final_model.get_forecast(horizon, exog=future[exog_cols])
    predicted_units = np.maximum(np.exp(result.predicted_mean).to_numpy(), 0)
    upper_units = np.maximum(
        np.exp(result.conf_int(alpha=0.2).iloc[:, 1].to_numpy()), 0
    )

    spec = fabric.loc[garment]
    metres_each = float(spec["metres_per_piece"]) * (
        1 + float(spec["allowance_pct"]) / 100
    )
    order_dates = future_dates - pd.DateOffset(
        months=int(spec["lead_time_months"])
    )

    plan = pd.DataFrame({
        "production_month": future_dates.strftime("%b %Y"),
        "units": np.rint(predicted_units).astype(int),
        "fabric": spec["fabric"],
        "fabric_m": np.ceil(predicted_units * metres_each).astype(int),
        "fabric_m_high": np.ceil(upper_units * metres_each).astype(int),
        "order_by": order_dates.strftime("%b %Y"),
        "status": np.select(
            [order_dates < future_dates[0], order_dates == future_dates[0]],
            ["CHECK: date passed", "ORDER NOW"],
            default="later",
        ),
    })

    return {
        "g": g, "actual": actual, "forecasts": forecasts,
        "scores": scores, "plan": plan, "future": future,
        "sarimax": sarimax, "lstm_history": lstm_history,
        "test_size": test_size,
    }


# Public raw GitHub files: the app reads the datasets directly from the repository.
GITHUB_ORDERS_URL = (
    "https://raw.githubusercontent.com/kumar0802/"
    "Fabric-Forecasting-Garment-Demand-Prediction/main/sample_garment_orders.csv"
)
GITHUB_FABRIC_URL = (
    "https://raw.githubusercontent.com/kumar0802/"
    "Fabric-Forecasting-Garment-Demand-Prediction/main/sample_fabric_consumption.csv"
)


@st.cache_data(ttl=900, show_spinner=False)
def load_github_datasets():
    orders_data = pd.read_csv(GITHUB_ORDERS_URL)
    fabric_data = pd.read_csv(GITHUB_FABRIC_URL)
    return orders_data, fabric_data


with st.sidebar:
    st.header("⚙️ Forecast settings")
    st.success("Datasets are connected to GitHub")
    st.caption("Source: kumar0802/Fabric-Forecasting-Garment-Demand-Prediction")
    if st.button("🔄 Refresh GitHub datasets", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("orders_editor_widget", None)
        st.session_state.pop("fabric_editor_widget", None)
        st.session_state.pop("orders_editor_data", None)
        st.session_state.pop("fabric_editor_data", None)
        st.rerun()
    st.divider()
    lookback = st.number_input("LOOKBACK (months)", min_value=3, max_value=36, value=12)
    test_size = st.number_input("TEST (months)", min_value=3, max_value=24, value=12)
    horizon = st.number_input("Forecast horizon (months)", min_value=1, max_value=24, value=6)
    use_lstm = st.checkbox("Enable LSTM + Attention", value=False)
    use_cnn = st.checkbox("Use CNN before LSTM", value=False, disabled=not use_lstm)
    epochs = st.number_input("LSTM training epochs", min_value=1, max_value=300, value=100, disabled=not use_lstm)
    run_button = st.button("🚀 Run forecasting", type="primary", use_container_width=True)

try:
    with st.spinner("Loading garment and fabric datasets from GitHub..."):
        github_orders, github_fabric = load_github_datasets()
except Exception as error:
    st.error("Could not load the datasets from GitHub. Check your internet connection and repository file paths.")
    st.exception(error)
    st.stop()

# Keep editable copies in this browser session. Changes affect forecasts immediately,
# but do not write back to GitHub or alter the repository CSV files.
if "orders_editor_data" not in st.session_state:
    st.session_state["orders_editor_data"] = github_orders.copy()
if "fabric_editor_data" not in st.session_state:
    st.session_state["fabric_editor_data"] = github_fabric.copy()

st.info(
    "Your datasets are loaded automatically from GitHub. Use **Manage items & data** "
    "to change garment records or fabric specifications inside the app, then select "
    "a garment and run the forecast."
)

with st.expander("🛠️ Manage items & data", expanded=False):
    st.markdown("Edit the records for **all garments** here. You can change values, add rows, or remove rows. These edits are session-only and do not modify GitHub.")
    st.subheader("Garment order history")
    edited_orders = st.data_editor(
        st.session_state["orders_editor_data"],
        key="orders_editor_widget",
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "month": st.column_config.TextColumn("Month (e.g. 1/1/2026)"),
            "garment": st.column_config.TextColumn("Garment item"),
            "units_ordered": st.column_config.NumberColumn("Units ordered", min_value=0, step=10),
            "unit_price_usd": st.column_config.NumberColumn("Unit price (USD)", min_value=0.01, format="%.2f"),
            "buyer_promo": st.column_config.NumberColumn("Buyer promotion", min_value=0, max_value=1, step=1),
            "disruption": st.column_config.NumberColumn("Disruption", min_value=0, max_value=1, step=1),
            "unit_price_inr": st.column_config.NumberColumn("Unit price (INR)", format="%.2f"),
        },
    )
    st.divider()
    st.subheader("Fabric specifications — all garments")
    edited_fabric = st.data_editor(
        st.session_state["fabric_editor_data"],
        key="fabric_editor_widget",
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "garment": st.column_config.TextColumn("Garment item"),
            "fabric": st.column_config.TextColumn("Fabric type"),
            "width_inches": st.column_config.NumberColumn("Fabric width (inches)", min_value=1, step=1),
            "metres_per_piece": st.column_config.NumberColumn("Metres per piece", min_value=0.01, step=0.1, format="%.2f"),
            "allowance_pct": st.column_config.NumberColumn("Allowance (%)", min_value=0, step=0.5, format="%.1f"),
            "lead_time_months": st.column_config.NumberColumn("Lead time (months)", min_value=0, step=1),
        },
    )
    st.session_state["orders_editor_data"] = edited_orders.copy()
    st.session_state["fabric_editor_data"] = edited_fabric.copy()
    st.caption("Tip: use the garment item name consistently in both tables so its demand history matches its fabric specification.")
    export_col1, export_col2 = st.columns(2)
    export_col1.download_button(
        "⬇️ Download edited orders CSV",
        data=edited_orders.to_csv(index=False).encode("utf-8"),
        file_name="garment_orders_edited.csv",
        mime="text/csv",
        use_container_width=True,
    )
    export_col2.download_button(
        "⬇️ Download edited fabric CSV",
        data=edited_fabric.to_csv(index=False).encode("utf-8"),
        file_name="fabric_consumption_edited.csv",
        mime="text/csv",
        use_container_width=True,
    )

try:
    orders = load_orders(st.session_state["orders_editor_data"])
    fabric = load_fabric(st.session_state["fabric_editor_data"])
except Exception as error:
    st.error(f"Edited data is not valid: {error}")
    st.stop()

available_garments = sorted(set(orders["garment"]) & set(fabric.index))
if not available_garments:
    st.error("No matching garment names were found in both CSV files.")
    st.stop()

garment = st.selectbox("Select garment item to forecast", available_garments)

col1, col2, col3 = st.columns(3)
col1.metric("Available garment items", len(available_garments))
col2.metric("Total order records", f"{len(orders):,}")
col3.metric("Fabric types", fabric["fabric"].nunique())
st.caption("Available items: " + ", ".join(available_garments))

with st.expander("Preview uploaded data"):
    left, right = st.columns(2)
    left.subheader("Garment orders (GitHub + app edits)")
    left.dataframe(orders.head(20), use_container_width=True)
    right.subheader("Fabric consumption (GitHub + app edits)")
    right.dataframe(fabric.reset_index(), use_container_width=True)

data_signature = (
    int(pd.util.hash_pandas_object(orders, index=True).sum()),
    int(pd.util.hash_pandas_object(fabric.reset_index(), index=True).sum()),
)

if st.session_state.get("forecast_data_signature") != data_signature:
    st.session_state.pop("forecast_results", None)
    st.session_state.pop("forecast_garment", None)

if run_button:
    try:
        with st.spinner("Training forecasting models and preparing the fabric order plan..."):
            results = run_forecast(
                orders, fabric, garment, int(lookback), int(test_size),
                int(horizon), use_lstm, use_cnn, int(epochs)
            )
        st.session_state["forecast_results"] = results
        st.session_state["forecast_garment"] = garment
        st.session_state["forecast_data_signature"] = data_signature
    except Exception as error:
        st.error(f"Forecasting failed: {error}")
        st.exception(error)
        st.stop()

if (
    "forecast_results" not in st.session_state
    or st.session_state.get("forecast_garment") != garment
):
    st.caption("Choose settings and click **Run forecasting** to generate results.")
    st.stop()

results = st.session_state["forecast_results"]
g = results["g"]
actual = results["actual"]
forecasts = results["forecasts"]
scores = results["scores"]
plan = results["plan"]
test_size = results["test_size"]

st.divider()
st.header(f"📊 Forecast results: {garment}")

metric_cols = st.columns(3)
metric_cols[0].metric("Best model (lowest MAE)", str(scores.index[0]))
metric_cols[1].metric("Best model MAE", f"{scores.iloc[0]['MAE']:.2f}")
metric_cols[2].metric("Test period", f"{test_size} months")

tab1, tab2, tab3, tab4 = st.tabs([
    "Demand analysis", "Model comparison", "Future forecast", "Fabric order plan"
])

with tab1:
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(9, 4))
    g["units_ordered"].plot(ax=ax, title=f"{garment}: monthly orders")
    ax.set_ylabel("Units ordered")
    ax.set_xlabel("Month")
    c1.pyplot(fig, use_container_width=True)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    g["units_ordered"].groupby(g.index.month).mean().plot.bar(ax=ax)
    ax.set_title("Average orders by calendar month")
    ax.set_xlabel("Calendar month")
    ax.set_ylabel("Average units")
    c2.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Train and test periods")
    st.write(f"Training: **{g.index[0]:%b %Y} – {g.index[-test_size-1]:%b %Y}**")
    st.write(f"Testing: **{g.index[-test_size]:%b %Y} – {g.index[-1]:%b %Y}**")

with tab2:
    st.subheader("Model evaluation")
    st.dataframe(scores, use_container_width=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    test_dates = g.index[-test_size:]
    ax.plot(test_dates, actual, "k-o", label="Actual")
    for name, prediction in forecasts.items():
        ax.plot(test_dates, prediction, marker="o", label=name)
    ax.set_title(f"{garment}: actual vs model forecasts")
    ax.set_ylabel("Units ordered")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("SARIMAX diagnostics")
    try:
        fig = results["sarimax"].plot_diagnostics(figsize=(12, 7))
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as error:
        st.warning(f"Could not display diagnostics: {error}")

    if results["lstm_history"] is not None:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(results["lstm_history"].history["loss"])
        ax.set_title("LSTM training loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE loss")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with tab3:
    st.subheader(f"Next {len(plan)} months")
    future_units = plan[["production_month", "units", "fabric_m", "fabric_m_high"]].copy()
    st.dataframe(future_units, use_container_width=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(plan["production_month"], plan["units"], marker="o", label="Forecast units")
    ax.set_title(f"{garment}: future demand forecast")
    ax.set_ylabel("Units")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab4:
    st.subheader("Fabric procurement plan")
    st.dataframe(plan, use_container_width=True)
    total_fabric = int(plan["fabric_m"].sum())
    high_fabric = int(plan["fabric_m_high"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total forecast units", f"{plan['units'].sum():,}")
    c2.metric("Fabric required (metres)", f"{total_fabric:,}")
    c3.metric("High-demand fabric (metres)", f"{high_fabric:,}")

    csv_data = plan.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download fabric order plan (CSV)",
        data=csv_data,
        file_name=f"fabric_plan_{garment.lower()}.csv",
        mime="text/csv",
        type="primary",
    )

st.caption(
    "Note: SARIMAX future forecasts assume the recent average unit price continues "
    "and buyer_promo/disruption are zero unless changed in the application code. "
    "Forecasts are estimates, not guaranteed demand."
)
