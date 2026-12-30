import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

# --- CONSTANTS ---
SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant (W/m^2·K^4)
R_EARTH = 6371.0        # Mean Earth radius (km)
T_SPACE = 3.0           # Deep space sink temperature (K)

# --- MATERIAL PRESETS (alpha_BOL, alpha_EOL, emissivity) ---
COATINGS = {
    "Optical Solar Reflector (OSR)": (0.08, 0.16, 0.80),
    "White Paint (AZ-93)": (0.15, 0.28, 0.91),
    "Silver Teflon (5 mil)": (0.09, 0.22, 0.78),
    "Black Paint (Aeroglaze Z306)": (0.95, 0.96, 0.91),
    "Aluminized Kapton MLI (Effective)": (0.02, 0.04, 0.03),
}

# --- PHYSICS ENGINE ---
def earth_view_factor(altitude_km: float) -> float:
    """Nadir-facing flat plate view factor to Earth."""
    h_ratio = R_EARTH / (R_EARTH + altitude_km)
    return h_ratio ** 2

def calculate_thermal_balance(
    altitude_km: float,
    solar_flux: float,
    albedo_factor: float,
    earth_ir: float,
    q_int_hot: float,
    q_int_cold: float,
    area_solar_proj: float,
    area_nadir_proj: float,
    coating_name: str,
    t_max_c: float,
    t_min_c: float,
    fin_efficiency: float,
    area_margin_pct: float,
):
    alpha_bol, alpha_eol, eps = COATINGS[coating_name]
    f_earth = earth_view_factor(altitude_km)

    # Convert temperatures to Kelvin
    t_max_k = t_max_c + 273.15
    t_min_k = t_min_c + 273.15

    # --- HOT CASE (Subsolar, Max Internal Power, EOL Degradation) ---
    q_solar_hot = solar_flux * alpha_eol * area_solar_proj
    q_albedo_hot = solar_flux * albedo_factor * alpha_eol * area_nadir_proj * f_earth
    q_ir_hot = earth_ir * eps * area_nadir_proj * f_earth
    q_ext_hot = q_solar_hot + q_albedo_hot + q_ir_hot
    q_total_hot = q_int_hot + q_ext_hot

    # Effective sink temperature for radiator (accounts for Earth IR & Albedo on radiator face)
    q_env_rad_hot = (solar_flux * albedo_factor * alpha_eol * f_earth) + (earth_ir * eps * f_earth)
    t_sink_hot = ((T_SPACE ** 4) + (q_env_rad_hot / (eps * SIGMA))) ** 0.25

    # Required Radiator Area (Hot Case)
    net_rad_flux_hot = eps * SIGMA * fin_efficiency * ((t_max_k ** 4) - (t_sink_hot ** 4))
    if net_rad_flux_hot <= 0:
        a_rad_raw = float("inf")
        a_rad_design = float("inf")
    else:
        a_rad_raw = q_total_hot / net_rad_flux_hot
        a_rad_design = a_rad_raw * (1.0 + area_margin_pct / 100.0)

    # --- COLD CASE (Eclipse: No Solar, No Albedo, Min Internal Power, BOL Properties) ---
    q_ir_cold = earth_ir * eps * area_nadir_proj * f_earth
    q_ext_cold = q_ir_cold
    q_total_cold = q_int_cold + q_ext_cold

    # Radiator rejection at T_min using sized design area
    q_env_rad_cold = earth_ir * eps * f_earth
    t_sink_cold = ((T_SPACE ** 4) + (q_env_rad_cold / (eps * SIGMA))) ** 0.25

    if np.isfinite(a_rad_design):
        q_rejected_cold = (
            eps * SIGMA * fin_efficiency * a_rad_design * ((t_min_k ** 4) - (t_sink_cold ** 4))
        )
        heater_power_req = max(0.0, q_rejected_cold - q_total_cold)
    else:
        q_rejected_cold = 0.0
        heater_power_req = 0.0

    return {
        "f_earth": f_earth,
        "q_solar_hot": q_solar_hot,
        "q_albedo_hot": q_albedo_hot,
        "q_ir_hot": q_ir_hot,
        "q_ext_hot": q_ext_hot,
        "q_total_hot": q_total_hot,
        "t_sink_hot_c": t_sink_hot - 273.15,
        "a_rad_raw": a_rad_raw,
        "a_rad_design": a_rad_design,
        "q_ext_cold": q_ext_cold,
        "q_total_cold": q_total_cold,
        "t_sink_cold_c": t_sink_cold - 273.15,
        "heater_power_req": heater_power_req,
        "eps": eps,
        "alpha_eol": alpha_eol,
    }

# --- STREAMLIT UI ---
st.set_page_config(page_title="Satellite Thermal & Radiator Sizer", layout="wide")
st.title("Satellite External Thermal Load & Radiator Sizing Tool")

with st.sidebar:
    st.header("1. Orbit & Environment")
    altitude = st.number_input("Orbit Altitude (km)", min_value=200.0, max_value=36000.0, value=550.0, step=50.0)
    solar_flux = st.number_input("Solar Constant (W/m²)", value=1361.0, step=5.0)
    albedo = st.slider("Earth Albedo Factor", min_value=0.05, max_value=0.60, value=0.30, step=0.01)
    earth_ir = st.number_input("Earth IR Flux (W/m²)", value=237.0, step=5.0)

    st.header("2. Geometry & Surface")
    area_solar = st.number_input("Sun-Exposed Area (m²)", min_value=0.01, value=1.20, step=0.1)
    area_nadir = st.number_input("Nadir-Facing Area (m²)", min_value=0.01, value=1.00, step=0.1)
    coating = st.selectbox("Radiator / Surface Coating", list(COATINGS.keys()))

    st.header("3. Internal Loads & Limits")
    q_int_hot = st.number_input("Hot Case Internal Power (W)", min_value=0.0, value=250.0, step=10.0)
    q_int_cold = st.number_input("Cold Case Survival Power (W)", min_value=0.0, value=40.0, step=5.0)
    t_max = st.number_input("Max Allowable Radiator Temp (°C)", value=45.0, step=1.0)
    t_min = st.number_input("Min Allowable Radiator Temp (°C)", value=-10.0, step=1.0)
    fin_eff = st.slider("Radiator Fin Efficiency", min_value=0.50, max_value=1.00, value=0.85, step=0.01)
    margin = st.slider("Design Area Margin (%)", min_value=0, max_value=40, value=15, step=5)

res = calculate_thermal_balance(
    altitude, solar_flux, albedo, earth_ir, q_int_hot, q_int_cold,
    area_solar, area_nadir, coating, t_max, t_min, fin_eff, margin
)

# --- TOP METRICS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Required Radiator Area (w/ Margin)", f"{res['a_rad_design']:.3f} m²" if np.isfinite(res['a_rad_design']) else "Infeasible")
col2.metric("Hot Case Total Heat Load", f"{res['q_total_hot']:.1f} W")
col3.metric("Cold Case Heater Power", f"{res['heater_power_req']:.1f} W")
col4.metric("Earth View Factor", f"{res['f_earth']:.3f}")

# --- BREAKDOWN TABLE & CHART ---
left, right = st.columns([1, 1.3])

with left:
    st.subheader("Thermal Load Breakdown")
    df_loads = pd.DataFrame({
        "Heat Source": ["Internal Dissipation", "Direct Solar", "Earth Albedo", "Earth IR", "TOTAL LOAD"],
        "Hot Case (W)": [
            round(q_int_hot, 1),
            round(res["q_solar_hot"], 1),
            round(res["q_albedo_hot"], 1),
            round(res["q_ir_hot"], 1),
            round(res["q_total_hot"], 1),
        ],
        "Cold Case (W)": [
            round(q_int_cold, 1),
            0.0,
            0.0,
            round(res["q_ext_cold"], 1),
            round(res["q_total_cold"], 1),
        ],
    })
    st.dataframe(df_loads, use_container_width=True, hide_index=True)
    st.caption(f"Effective Sink Temp — Hot Case: {res['t_sink_hot_c']:.1f} °C | Cold Case: {res['t_sink_cold_c']:.1f} °C")

with right:
    st.subheader("Trade Study: Radiator Area vs. Operating Temp")
    temps_c = np.linspace(max(res["t_sink_hot_c"] + 5, -20), 85, 60)
    areas = []
    for tc in temps_c:
        tk = tc + 273.15
        t_sink_k = res["t_sink_hot_c"] + 273.15
        flux = res["eps"] * SIGMA * fin_eff * (tk**4 - t_sink_k**4)
        a_req = (res["q_total_hot"] / flux) * (1 + margin / 100.0) if flux > 0 else np.nan
        areas.append(a_req)

    df_curve = pd.DataFrame({"Max Radiator Temp (°C)": temps_c, "Design Radiator Area (m²)": areas})
    fig = px.line(df_curve, x="Max Radiator Temp (°C)", y="Design Radiator Area (m²)", markers=False)
    fig.add_vline(x=t_max, line_dash="dash", line_color="red", annotation_text="Selected T_max")
    st.plotly_chart(fig, use_container_width=True)
