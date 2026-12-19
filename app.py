import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import google.genai as genai

# Custom modules
import data_processor as dp
import agent_trainer as at

# ==========================================
# 1. UTILITY FUNCTIONS
# ==========================================

def get_offline_text(s, p, name):
    """Rule-based narrative engine for offline use or API failure."""
    return f"""
    ### 🛡️ Summary Report: {name}
    * **Atmosphere Model:** {'High' if s['Atmos'] > 0.8 else 'Low'} retention potential (Esc Vel: {p['escape_vel']:.2f}x Earth).
    * **Orbit Model:** {'Stable' if s['Orbit'] > 0.8 else 'Instability/Tidal Risk'} detected for current orbital period.
    * **Surface Model:** {'Optimal' if s['Surface'] > 0.8 else 'Extreme'} thermal environment ({p['pl_eqt']:.0f}K).
    * **Meta-model Synthesis:** {'High Priority' if s['Final'] > 0.75 else 'Candidate Rejected'} for spectroscopic follow-up.
    """

@st.cache_data
def load_data():
    return dp.fetch_and_clean_data()

@st.cache_resource
def train_models(_df):
    bundle = dp.prepare_datasets(_df)
    models = {
        'atmosphere': at.train_atmosphere_model(bundle),
        'orbit': at.train_orbit_model(bundle),
        'surface': at.train_surface_model(bundle)
    }
    models['meta_model'] = at.train_meta_model(models['atmosphere'], models['orbit'], models['surface'], bundle)
    return models

def analyze_single_planet(planet_dict, models, is_earth_control=None):
    return at.analyze_planet(planet_dict, models, is_earth_control=is_earth_control)

# ==========================================
# 2. APP CONFIG & UI (Toggles Preserved)
# ==========================================
st.set_page_config(page_title="Celesto Exoplanet Lab", page_icon="🪐", layout="wide")

if 'narrative_cache' not in st.session_state:
    st.session_state['narrative_cache'] = ""

st.title("🪐 Celesto: Exoplanet Habitability Ensemble")

# --- SIDEBAR: GLOBAL SETTINGS ---
with st.sidebar:
    st.header("⚙️ Global Settings")
    use_api = st.checkbox("Use GenAI API", value=False)
    api_key = ""
    if use_api:
        api_key = st.text_input("Gemini API Key", type="password")
    
    st.info("💡 Tip: Try tweaking 'Distance', 'Star Temp', and 'Star Radius' to see how the Habitable Zone shifts!")

# --- LOAD SYSTEM ---
with st.spinner("🔭 Initializing Stacked Ensemble Models..."):
    df_data = load_data()
    models = train_models(df_data)

# --- TABS: SEARCH VS CUSTOM ---
tab1, tab2 = st.tabs(["🔍 Search Database", "🛠️ Custom Builder"])

# ==========================================
# TAB 1: SEARCH DATABASE
# ==========================================
with tab1:
    st.subheader("Search the NASA Exoplanet Archive")
    planet_list = sorted(df_data['pl_name'].unique())
    selected_planet_name = st.selectbox("Type or Select a Planet:", planet_list)
    
    if st.button("🚀 Analyze Selection", key="btn_search"):
        planet_row = df_data[df_data['pl_name'] == selected_planet_name].iloc[0].to_dict()
        st.session_state['analysis_result'] = analyze_single_planet(planet_row, models)
        st.session_state['narrative_cache'] = ""

# ==========================================
# TAB 2: CUSTOM BUILDER (Sliding Toggles)
# ==========================================
with tab2:
    st.subheader("Design a Synthetic World")
    p_name = st.text_input("Planet Name", "Pandora")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🌍 Planet Physics")
        p_mass = st.slider("Mass (Earths)", 0.1, 5.0, 1.0)
        p_rad = st.slider("Radius (Earths)", 0.5, 2.5, 1.0)
        albedo = st.slider("Bond Albedo", 0.0, 0.9, 0.30, help="Fraction of incident stellar light reflected (Earth ≈ 0.30).")
    with col2:
        st.markdown("#### ☀️ Star System")
        s_mass = st.slider("Star Mass (Suns)", 0.08, 1.5, 1.0)
        s_temp = st.slider("Star Temp (K)", 2000, 7000, 5778)
        s_rad = st.slider("Star Radius (Suns)", 0.10, 2.0, 1.0)
    with col3:
        st.markdown("#### 🌡️ Orbit & Derived Physics")
        p_sdist = st.slider("Distance (AU)", 0.01, 2.0, 1.0)

        # Physically consistent derived quantities (1 AU ≈ 215.032 R_sun)
        AU_IN_RSUN = 215.032
        st_lum = (s_rad ** 2) * ((s_temp / 5778.0) ** 4)
        pl_insol = st_lum / (p_sdist ** 2)
        pl_eqt = s_temp * ((1.0 - albedo) ** 0.25) * ((s_rad / (2.0 * AU_IN_RSUN * p_sdist)) ** 0.5)
        p_orb = 365.25 * (p_sdist ** 1.5) / (s_mass ** 0.5)
        pl_dens = 5.51 * p_mass / (p_rad ** 3)
        pl_ratdor = AU_IN_RSUN * p_sdist / s_rad

        st.caption(
            f"Derived (assuming full heat redistribution, A_B={albedo:.2f}):\n"
            f"- Luminosity: `{st_lum:.4f} L☉`\n"
            f"- Insolation: `{pl_insol:.3f} S⊕`\n"
            f"- Eq. Temp: `{pl_eqt:.1f} K`\n"
            f"- Period: `{p_orb:.1f} days`"
        )

    if st.button("🚀 Analyze Custom Build", key="btn_custom"):
        custom = {
            'pl_name': p_name, 'pl_orbper': p_orb, 'pl_orbsmax': p_sdist,
            'pl_rade_imputed': p_rad, 'pl_masse_imputed': p_mass, 'pl_dens': pl_dens,
            'st_mass': s_mass, 'st_teff': s_temp, 'pl_eqt': pl_eqt,
            'pl_insol': pl_insol, 'st_rad': s_rad, 'st_lum': st_lum,
            'pl_ratdor': pl_ratdor, 'pl_orbeccen': 0.0
        }
        st.session_state['analysis_result'] = analyze_single_planet(custom, models)
        st.session_state['narrative_cache'] = ""

# ==========================================
# 3. RESULTS DASHBOARD
# ==========================================
if 'analysis_result' in st.session_state:
    res = st.session_state['analysis_result']
    s, p = res['scores'], res['physics']
    
    st.divider()
    st.header(f"Results for: {res['name']}")
    
    # 1. Top Level Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Habitability", f"{s['Final']:.3f}")
    c2.metric("Atmosphere Surrogate", f"{s['Atmos']:.2f}")
    c3.metric("Orbit Score", f"{s['Orbit']:.2f}")
    c4.metric("Surface Score", f"{s['Surface']:.2f}")

    

    # 2. Concise Report
    st.subheader("📝 Analysis Report")
    if use_api and api_key:
        if st.button("✨ Generate Summary"):
            try:
                client = genai.Client(api_key=api_key)
                prompt = f"""
                Provide a neutral technical summary of the stacked model scores and physical parameters for {res['name']}.
                Scores:
                - Atmosphere Surrogate: {s['Atmos']:.2f} (Analytical retention/stability surrogate)
                - Orbit Model: {s['Orbit']:.2f} (Stellar stability)
                - Surface Model: {s['Surface']:.2f} (Thermal environment)
                - Meta-model Verdict: {s['Final']:.2f}
                Use professional, telegraphic language. Max 2 short sentences per bullet.
                """
                with st.spinner("🤖 Generating summary..."):
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=prompt,
                    )
                    st.session_state['narrative_cache'] = response.text
            except Exception as e:
                st.warning(f"Gemini API error ({e}); showing offline summary.")
                st.session_state['narrative_cache'] = get_offline_text(s, p, res['name'])
        
        if st.session_state['narrative_cache']:
            st.markdown(st.session_state['narrative_cache'])
    else:
        st.markdown(get_offline_text(s, p, res['name']))