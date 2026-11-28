import sqlite3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.data_loader import load_bdi, load_vessels, load_ports, load_sources
from src.forecasting import evaluate_models, forecast_future, latest_summary
from src.xgboost_model import evaluate_xgboost, forecast_xgboost
from src.lstm_model import evaluate_lstm, forecast_lstm
from src.feasibility import evaluate_vessels
from src.database import (
    save_scenario, 
    get_scenarios, 
    delete_scenario,
    add_reference_ports)

import src.forecasting as forecasting_module
st.write("Forecasting module location:", forecasting_module.__file__)

def clean_port_name(name):
    """Remove prototype wording from port names for display."""
    return (
        str(name)
        .replace(" (prototype constraints)", "")
        .replace("(prototype constraints)", "")
        .strip()
    )

def clean_vessel_name(name):
    """Remove the Prototype prefix for display only."""
    return str(name).replace("Prototype ", "").strip()

@st.cache_data(show_spinner=False)
def get_lstm_metrics(data):
    return evaluate_lstm(data, test_fraction=0.20)


@st.cache_data(show_spinner=False)
def get_lstm_forecast(data, horizon):
    return forecast_lstm(data, horizon=int(horizon))


def select_bdi_date_range(data, key_prefix):
    """Let the user choose the historical BDI window used for forecasting."""
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"])
    min_date = data["date"].min().date()
    max_date = data["date"].max().date()

    st.markdown("**Historical data date range**")
    start_date, end_date = st.date_input(
        "Select start and end dates",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"{key_prefix}_date_range",
    )

    if start_date > end_date:
        st.error("Start date must be on or before the end date.")
        return data.iloc[0:0].copy()

    selected = data[
        (data["date"].dt.date >= start_date)
        & (data["date"].dt.date <= end_date)
    ].copy()

    st.caption(
        f"Selected period: {start_date:%d %b %Y} to "
        f"{end_date:%d %b %Y} · {len(selected):,} observations"
    )
    return selected


st.set_page_config(
    page_title="Freight Chartering Decision Support",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>

/* Main application background */
.main {
    background: #0f1117;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #171b24;
    border: 1px solid #2d3440;
    padding: 16px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.20);
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #aeb7c4 !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #f5f7fa !important;
}

/* Metric delta */
[data-testid="stMetricDelta"] {
    color: #cbd5e1 !important;
}

/* Headings */
h1, h2, h3 {
    letter-spacing: -0.02em;
    color: #f5f7fa !important;
}

/* Normal text */
p {
    color: #cbd5e1;
}

/* Section cards */
.section {
    background: #171b24;
    border: 1px solid #2d3440;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 16px;
    color: #cbd5e1;
}

.section h3 {
    color: #f5f7fa !important;
}

.section p {
    color: #cbd5e1 !important;
}

/* Small muted text */
.small-muted {
    color: #9ca3af;
    font-size: 0.88rem;
}

/* Prototype badge */
.badge {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 999px;
    background: #eef2ff;
    color: #3730a3;
    font-size: 0.78rem;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

# Permanently add reference ports to the SQLite database.
# Existing entries are not modified and duplicates are skipped.
add_reference_ports()

@st.cache_data
def get_data():
    return load_bdi(), load_vessels(), load_ports(), load_sources()

bdi, vessels, ports, sources = get_data()


def render_port_selector(ports, key_prefix):
    """
    Allow selection of an existing database port
    or entry of temporary custom port constraints.
    """

    st.markdown("**Port selection**")

    selection_mode = st.radio(
        "Choose port source",
        ["Existing database port", "Custom port"],
        horizontal=True,
        key=f"{key_prefix}_port_mode"
    )

    if selection_mode == "Existing database port":

        if ports.empty:
            st.warning("No ports are currently available in the database.")
            return None, None

        port_name = st.selectbox(
            "Destination port",
            ports["port_name"].tolist(),
            format_func=clean_port_name,
            key=f"{key_prefix}_existing_port"
        )

        port_row = ports[
            ports["port_name"] == port_name
        ].iloc[0]

        return port_name, port_row

    # Custom port entry
    st.caption(
        "Enter verified port specifications. "
        "These values will only be used for the current session "
        "and will not be saved to the database."
    )

    port_name = st.text_input(
        "Custom port name",
        placeholder="Enter port name",
        key=f"{key_prefix}_custom_port_name"
    )

    c1, c2, c3 = st.columns(3)

    max_draft = c1.number_input(
        "Maximum draft (m)",
        min_value=0.0,
        value=0.0,
        step=0.5,
        key=f"{key_prefix}_custom_draft"
    )

    max_loa = c2.number_input(
        "Maximum LOA (m)",
        min_value=0.0,
        value=0.0,
        step=1.0,
        key=f"{key_prefix}_custom_loa"
    )

    max_beam = c3.number_input(
        "Maximum beam (m)",
        min_value=0.0,
        value=0.0,
        step=1.0,
        key=f"{key_prefix}_custom_beam"
    )

    if not port_name.strip():
        st.info("Enter a port name to continue.")
        return None, None

    if max_draft <= 0 or max_loa <= 0 or max_beam <= 0:
        st.info("Enter valid positive values for all three port constraints.")
        return port_name.strip(), None

    # Create a temporary port record.
    # No database insertion takes place.
    port_row = pd.Series({
        "port_name": port_name.strip(),
        "max_draft": max_draft,
        "max_loa": max_loa,
        "max_beam": max_beam,
        "cargo_type": "User-provided"
    })

    return port_name.strip(), port_row


st.sidebar.title("Freight Chartering AI")
st.sidebar.caption("Freight forecasting and vessel decision support")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Freight Forecast", "Vessel & Port Feasibility",
     "Decision Support", "Data & Methodology"]
)
st.sidebar.divider()
st.sidebar.caption("Historical BDI dataset: 2015–2026.")
st.sidebar.caption("Vessel and port specifications use reference data.")

latest_date, latest_bdi, daily_change, daily_pct = latest_summary(bdi)

if page == "Overview":
    st.title("Intelligent Freight Forecasting & Chartering Decision Support")
    st.markdown(
        "An AI-driven decision-support system for dry-bulk freight forecasting, "
        "vessel feasibility assessment and port-constraint analysis."
    )
    st.write("")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Latest BDI", f"{latest_bdi:,.0f}", f"{daily_change:+,.0f} ({daily_pct:+.2f}%)")
    c2.metric("Historical observations", f"{len(bdi):,}")
    c3.metric("Start date", bdi["date"].min().strftime("%d %b %Y"))
    c4.metric("End date", bdi["date"].max().strftime("%d %b %Y"))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bdi["date"], y=bdi["bdi"], mode="lines", name="BDI"))
    fig.update_layout(height=430, margin=dict(l=10,r=10,t=20,b=10),
                      xaxis_title="", yaxis_title="Baltic Dry Index",
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="section"><h3>System workflow</h3>'
        '<p>Historical BDI → preprocessing → time-aware model evaluation → '
        'freight forecast → vessel/port feasibility → decision-support summary.</p>'
        '</div>',
        unsafe_allow_html=True
    )

elif page == "Freight Forecast":
    st.title("Freight Forecast")
    st.caption("Models are evaluated on a chronological holdout; no random train/test split is used.")

    forecast_data = select_bdi_date_range(bdi, "freight_forecast")
    if len(forecast_data) < 60:
        st.warning("Please select a date range containing at least 60 BDI observations.")
        st.stop()

    with st.spinner("Evaluating forecasting models..."):
        results, feat, split_data = evaluate_models(forecast_data)
        xgb_metrics = evaluate_xgboost(forecast_data, test_fraction=0.20)
        lstm_metrics = get_lstm_metrics(forecast_data)

    extra_rows = pd.DataFrame([
        {
            "Model": "XGBoost",
            "MAE": xgb_metrics["MAE"],
            "RMSE": xgb_metrics["RMSE"],
            "MAPE (%)": xgb_metrics["MAPE"],
            "R²": xgb_metrics["R2"],
        },
        {
            "Model": "LSTM",
            "MAE": lstm_metrics["MAE"],
            "RMSE": lstm_metrics["RMSE"],
            "MAPE (%)": lstm_metrics["MAPE"],
            "R²": lstm_metrics["R2"],
        },
    ])

    results = results[
        ~results["Model"].isin(["XGBoost", "LSTM"])
    ].copy()

    results = pd.concat(
        [results, extra_rows],
        ignore_index=True,
    )

    st.subheader("Model comparison")
    st.dataframe(results.style.format({
        "MAE":"{:.2f}","RMSE":"{:.2f}","MAPE (%)":"{:.2f}","R²":"{:.3f}"
    }), use_container_width=True, hide_index=True)

    st.info("Lower MAE/RMSE/MAPE indicate smaller forecast errors. R² is shown as a descriptive metric; it is not used alone to select a model.")

    
    model = st.selectbox(
        "Forecast model",
        results["Model"].tolist(),
        index=1
    )

    horizon = st.slider(
        "Forecast horizon (approximate weekday steps)",
        min_value=1,
        max_value=60,
        value=30,
        step=1,
        key="freight_forecast_horizon",
    )

    with st.spinner("Generating forecast..."):
        if model == "XGBoost":
            fc = forecast_xgboost(forecast_data, horizon=int(horizon))
        elif model=="LSTM":
            fc = get_lstm_forecast(forecast_data, int(horizon))
        else:
            fc = forecast_future(forecast_data, model, int(horizon))

        # Validate forecast output
        if fc is None or fc.empty:
            st.error("Forecast could not be generated.")
            st.stop()

        latest_bdi = float(forecast_data["bdi"].iloc[-1])
        end_forecast = float(fc["forecast_bdi"].iloc[-1])

    fig = go.Figure()
    hist = forecast_data.tail(180)
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["bdi"], mode="lines", name="Historical BDI"))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast_bdi"], mode="lines+markers",
                             name=f"{model} forecast", line=dict(dash="dash")))
    fig.update_layout(height=470, hovermode="x unified",
                      xaxis_title="", yaxis_title="BDI")
    st.plotly_chart(fig, use_container_width=True)

    a,b,c = st.columns(3)
    a.metric("Forecast start", fc.iloc[0]["date"].strftime("%d %b %Y"))
    b.metric("Forecast end", fc.iloc[-1]["date"].strftime("%d %b %Y"))
    bdi_change = fc.iloc[-1]["forecast_bdi"] - latest_bdi
    c.metric("End vs latest", f"{bdi_change:+,.0f}",
             f"{(bdi_change/latest_bdi*100):+.1f}%" if latest_bdi else None)

    with st.expander("Forecast table"):
        st.dataframe(fc.style.format({"forecast_bdi":"{:.1f}"}), use_container_width=True, hide_index=True)



elif page == "Vessel & Port Feasibility":
    st.title("Vessel & Port Feasibility")

    st.caption(
        "Evaluates vessel suitability using cargo capacity, "
        "draft, length overall (LOA) and beam against the "
        "selected port constraints."
    )

    cargo = st.number_input(
        "Cargo requirement (tonnes)",
        min_value=1000,
        max_value=200000,
        value=70000,
        step=5000,
        key="feasibility_cargo"
    )

    port_name, port_row = render_port_selector(
        ports,
        "feasibility"
    )

    if port_row is not None:

        st.subheader("Selected port constraints")

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Max draft",
            f'{port_row["max_draft"]:.1f} m'
        )

        p2.metric(
            "Max LOA",
            f'{port_row["max_loa"]:.0f} m'
        )

        p3.metric(
            "Max beam",
            f'{port_row["max_beam"]:.0f} m'
        )

        result = evaluate_vessels(
            vessels,
            cargo,
            port_row
        )

        feasible = result[
            result["feasible"]
        ].copy()

        display = result[
            [
                "vessel_name",
                "vessel_type",
                "dwt",
                "draft",
                "loa",
                "beam",
                "feasible",
                "reason"
            ]
        ].copy()

        # Clean vessel names for display only, before renaming columns
        display["vessel_name"] = display["vessel_name"].apply(
            clean_vessel_name
        )

        display.columns = [
            "Vessel",
            "Type",
            "DWT",
            "Draft",
            "LOA",
            "Beam",
            "Feasible",
            "Reason"
        ]

        st.subheader("Vessel feasibility results")

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

        feasible_count = int(
            result["feasible"].sum()
        )

        st.metric(
            "Feasible vessels",
            feasible_count
        )

    else:
        st.info(
            "Complete the port information above "
            "to view vessel feasibility results."
        )


elif page == "Decision Support":

    st.title("Decision Support")

    st.caption(
        "An integrated view of freight market forecasting, "
        "vessel feasibility and shipping scenario planning."
    )

    # =====================================================
    # INPUTS
    # =====================================================

    st.subheader("Shipment and Forecast Configuration")

    decision_bdi = select_bdi_date_range(bdi, "decision_support")
    if len(decision_bdi) < 60:
        st.warning("Please select a date range containing at least 60 BDI observations.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:

        cargo = st.number_input(
            "Cargo requirement (tonnes)",
            min_value=1000,
            max_value=200000,
            value=50000,
            step=5000,
            key="decision_cargo",
        )

        model = st.selectbox(
            "Forecast model",
            [
                "AutoReg (30 lags)",
                "Random Forest (lag features)",
                "Naive (previous day)",
                "XGBoost",
                "LSTM",
            ],
            index=0,
            key="decision_model",
        )

    with col2:

        horizon = st.slider(
            "Forecast horizon (observations)",
            min_value=1,
            max_value=60,
            value=7,
            step=1,
            key="decision_horizon",
        )

        st.caption(
            "The horizon specifies how many future BDI "
            "observations the selected model predicts."
        )

    port_name, port_row = render_port_selector(
        ports,
        "decision"
    )

    # =====================================================
    # GENERATE FORECAST
    # =====================================================

    with st.spinner("Generating freight forecast..."):

        if model == "XGBoost":

            fc = forecast_xgboost(
                decision_bdi,
                horizon=int(horizon)
            )

        elif model == "LSTM":

            fc = get_lstm_forecast(
                decision_bdi,
                int(horizon)
            )

        else:

            fc = forecast_future(
                decision_bdi,
                model,
                int(horizon)
            )

    if fc is None or fc.empty:

        st.error("Forecast could not be generated.")
        st.stop()

    latest_bdi = float(decision_bdi["bdi"].iloc[-1])

    end_forecast = float(
        fc["forecast_bdi"].iloc[-1]
    )

    first_forecast_date = pd.to_datetime(
        fc["date"].iloc[0]
    )

    last_forecast_date = pd.to_datetime(
        fc["date"].iloc[-1]
    )

    historical_date = pd.to_datetime(
        decision_bdi["date"].max()
    )

    # =====================================================
    # SECTION 1: FREIGHT MARKET OUTLOOK
    # =====================================================

    st.divider()

    st.header("1. Freight Market Outlook")

    st.write(
        "Historical BDI data is used to estimate future "
        "dry-bulk freight market conditions."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Latest Historical BDI",
        f"{latest_bdi:,.2f}"
    )

    c2.metric(
        "Forecasted BDI",
        f"{end_forecast:,.2f}",
        delta=f"{end_forecast - latest_bdi:+,.2f}"
    )

    c3.metric(
        "Forecast Horizon",
        f"{int(horizon)} observations"
    )

    st.write(f"**Selected Model:** {model}")

    d1, d2 = st.columns(2)

    d1.write(
        f"**Last historical observation:** "
        f"{historical_date.strftime('%d %b %Y')}"
    )

    d2.write(
        f"**First forecast observation:** "
        f"{first_forecast_date.strftime('%d %b %Y')}"
    )

    st.write(
        f"**Final forecast observation:** "
        f"{last_forecast_date.strftime('%d %b %Y')}"
    )

    # Forecast interpretation

    if end_forecast > latest_bdi:

        st.info(
            "The model forecasts a higher BDI at the selected "
            "horizon compared with the latest historical observation."
        )

    elif end_forecast < latest_bdi:

        st.info(
            "The model forecasts a lower BDI at the selected "
            "horizon compared with the latest historical observation."
        )

    else:

        st.info(
            "The final forecasted BDI is equal to the latest "
            "historical observation."
        )

    # Forecast chart

    forecast_fig = go.Figure()

    historical_data = decision_bdi.tail(180)

    forecast_fig.add_trace(
        go.Scatter(
            x=historical_data["date"],
            y=historical_data["bdi"],
            mode="lines",
            name="Historical BDI"
        )
    )

    forecast_fig.add_trace(
        go.Scatter(
            x=fc["date"],
            y=fc["forecast_bdi"],
            mode="lines+markers",
            name=f"{model} forecast",
            line=dict(dash="dash")
        )
    )

    forecast_fig.update_layout(
        height=380,
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Baltic Dry Index",
        margin=dict(l=10, r=10, t=20, b=10)
    )

    st.plotly_chart(
        forecast_fig,
        use_container_width=True
    )

    st.caption(
        "The BDI forecast represents broad dry-bulk market "
        "conditions. It is not an exact route-specific freight quotation."
    )

    # =====================================================
    # SECTION 2: VESSEL FEASIBILITY
    # =====================================================

    st.divider()

    st.header("2. Vessel Feasibility")

    st.write(
        "The system evaluates vessels against the cargo "
        "requirement and the selected port's configured limits."
    )

    if port_row is not None:

        # Port constraints

        st.subheader(
            f"Destination: {clean_port_name(port_name)}"
        )

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Maximum Draft",
            f'{port_row["max_draft"]:.1f} m'
        )

        p2.metric(
            "Maximum LOA",
            f'{port_row["max_loa"]:.0f} m'
        )

        p3.metric(
            "Maximum Beam",
            f'{port_row["max_beam"]:.0f} m'
        )

        st.write(
            f"**Cargo requirement:** {cargo:,.0f} tonnes"
        )

        # Run feasibility evaluation

        result = evaluate_vessels(
            vessels,
            cargo,
            port_row
        )

        feasible = result[
            result["feasible"]
        ].copy()

        infeasible_count = (
            len(result) - len(feasible)
        )

        # Feasibility counts

        c1, c2 = st.columns(2)

        c1.metric(
            "Feasible Vessels",
            len(feasible)
        )

        c2.metric(
            "Infeasible Vessels",
            infeasible_count
        )

        # Display table

        display = result[
            [
                "vessel_name",
                "vessel_type",
                "dwt",
                "draft",
                "loa",
                "beam",
                "feasible",
                "reason"
            ]
        ].copy()

        display.columns = [
            "Vessel",
            "Type",
            "DWT",
            "Draft",
            "LOA",
            "Beam",
            "Feasible",
            "Reason"
        ]

        display["Vessel"] = display["Vessel"].apply(
            clean_vessel_name
        )

        st.subheader("Vessel Feasibility Results")

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

        if feasible.empty:

            st.warning(
                "No vessels pass all four configured checks. "
                "Review the cargo requirement and port constraints."
            )

    else:

        result = pd.DataFrame()
        feasible = pd.DataFrame()

        st.info(
            "Enter the destination port information to "
            "view vessel feasibility results."
        )

    # =====================================================
    # SECTION 3: SHIPPING SCENARIO
    # =====================================================

    st.divider()

    st.header("3. Shipping Scenario")

    st.write(
        "Review the forecast and feasibility results, "
        "select a feasible vessel and save the scenario."
    )

    if port_row is not None:

        if not feasible.empty:

            vessel_options = feasible[
                "vessel_name"
            ].tolist()

            selected_vessel = st.selectbox(
                "Select a feasible vessel",
                vessel_options,
                format_func=clean_vessel_name,
                key="decision_vessel"
            )

            st.success(
                f"{clean_vessel_name(selected_vessel)} "
                "passes all configured feasibility checks."
            )

        else:

            selected_vessel = None

            st.warning(
                "No feasible vessel is available for selection. "
                "You can still save this scenario without a vessel."
            )

        # Scenario summary

        st.subheader("Shipping Scenario Summary")

        s1, s2 = st.columns(2)

        with s1:

            st.write("**Cargo Requirement**")
            st.write(f"{cargo:,.0f} tonnes")

            st.write("**Destination Port**")
            st.write(clean_port_name(port_name))

            st.write("**Selected Vessel**")
            st.write(
                clean_vessel_name(selected_vessel)
                if selected_vessel
                else "No feasible vessel selected"
            )

        with s2:

            st.write("**Forecasting Model**")
            st.write(model)

            st.write("**Forecast Horizon**")
            st.write(f"{int(horizon)} observations")

            st.write("**Final Forecasted BDI**")
            st.write(f"{end_forecast:,.2f}")

        # Save scenario

        if st.button(
            "Save Shipping Scenario to SQLite",
            type="primary",
            key="save_decision_scenario"
        ):

            try:

                scenario_id = save_scenario(
                    float(cargo),
                    port_name,
                    selected_vessel,
                    int(horizon),
                    end_forecast,
                )

                st.success(
                    f"Shipping scenario saved successfully. "
                    f"Scenario ID: {scenario_id}"
                )

            except (sqlite3.Error, ValueError, OSError) as exc:

                st.error(
                    f"Could not save the scenario: {exc}"
                )

    else:

        st.warning(
            "Complete the destination port information "
            "before creating a shipping scenario."
        )

    # =====================================================
    # SAVED SCENARIO HISTORY
    # =====================================================

    st.divider()

    st.subheader("Saved Scenario History")

    try:

        scenarios = get_scenarios(limit=100)

        if scenarios.empty:

            st.caption(
                "No saved scenarios yet. Save a shipping "
                "scenario above to begin building your history."
            )

        else:

            st.dataframe(
                scenarios,
                use_container_width=True,
                hide_index=True
            )

            # Delete scenario

            st.markdown("### Delete a saved scenario")

            selected_id = st.selectbox(
                "Select scenario to delete",
                scenarios["scenario_id"].tolist(),
                format_func=lambda sid: (
                    f"Scenario {sid} - "
                    f"{clean_port_name(scenarios.loc[scenarios['scenario_id'] == sid, 'port_name'].iloc[0])}"
                ),
                key="delete_scenario_select"
            )

            if st.button(
                "Delete selected scenario",
                type="secondary",
                key="delete_scenario_button"
            ):

                deleted = delete_scenario(
                    int(selected_id)
                )

                if deleted:

                    st.success(
                        f"Scenario {selected_id} deleted successfully."
                    )

                    st.rerun()

                else:

                    st.warning(
                        "Scenario could not be found."
                    )

            # CSV download

            csv_data = scenarios.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download scenario history as CSV",
                data=csv_data,
                file_name="freight_scenario_history.csv",
                mime="text/csv",
            )

    except (sqlite3.Error, ValueError, OSError) as exc:

        st.error(
            f"Could not load scenario history: {exc}"
        )

elif page == "Data & Methodology":
    st.title("Data & Methodology")
    st.subheader("Data provenance")
    sources_display = sources[
        [
            "source_name",
            "dataset_name",
            "variable",
            "frequency",
            "source_url",
            "notes"
        ]
    ].copy()

    sources_display["notes"] = (
        sources_display["notes"]
        .fillna("")
        .astype(str)
        .str.replace(
            "Used for Phase-1 prototype development.",
            "",
            regex=False
        )
        .str.replace(r"\s{2,}", " ", regex=True)
        .str.strip(" ;,-")
    )

    st.dataframe(
        sources_display,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Dataset profile")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Rows", f"{len(bdi):,}")
    c2.metric("Missing BDI", f"{bdi['bdi'].isna().sum():,}")
    c3.metric("Duplicate dates", f"{bdi['date'].duplicated().sum():,}")
    c4.metric("Frequency", "Business-day observations")

    st.subheader("Methodology")
    
    st.image(
        "assets/decision_support_workflow.png",
        caption="Decision Support Workflow",
        use_container_width=True,
    )

    st.markdown("""
    ### Project methodology

    1. **Target data:** Historical Baltic Dry Index (BDI) observations.

    2. **Preprocessing:** Validate the data, organise observations chronologically,
    and prepare the time series for forecasting.

    3. **Baseline model:** Naive forecasting, which uses the previous observed
    BDI value as the next prediction.

    4. **Statistical model:** AutoReg with 30 historical lags.

    5. **Tree-based machine-learning models:** Random Forest and XGBoost,
    using historical BDI lag features and rolling-window averages.

    6. **Deep-learning model:** LSTM (Long Short-Term Memory), which processes
    sequences of 30 historical BDI observations to predict the next value.

    7. **Evaluation metrics:** Mean Absolute Error (MAE), Root Mean Squared
    Error (RMSE), Mean Absolute Percentage Error (MAPE), and R².

    8. **Vessel and port feasibility:** Rule-based screening of cargo capacity,
    vessel draft, length overall (LOA), and beam against configured limits.

    9. **Decision support:** Interactive forecasts, feasibility results,
    and scenario storage using SQLite.

    ### Important limitations

    - The BDI forecast represents a broad dry-bulk market indicator,
    not a route-specific freight quotation.
    - Historical data currently ends on 6 February 2026.
    - Forecast dates use approximate weekday steps and may not match
    the official BDI publication calendar.
    - Vessel and port constraints are reference values and
    must be verified against authoritative sources before operational use.
    - Forecasts support research and preliminary analysis; they do not
    guarantee future market values or maritime feasibility.
    """)

    st.warning(
        "Research limitation: The current BDI source is a Kaggle dataset "
        "and historical data ends on 6 February 2026. Vessel and port "
        "reference values require validation against authoritative maritime "
        "sources before operational use."
    )
    
    st.subheader("Raw BDI preview")
    st.dataframe(bdi.tail(20), use_container_width=True, hide_index=True)
