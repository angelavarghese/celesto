import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import google.generativeai as genai
import warnings
import time

# Custom Modules
import data_processor as dp
import agent_trainer as at

warnings.filterwarnings("ignore")

# ==========================================
# 1. ANALYSIS ENGINE
# ==========================================
def analyze_planet(planet_dict, models, is_earth_control=None):
    """
    Unified Inference Engine.
    Converts Dict -> DataFrame -> Physics -> Models -> Detailed Report.
    """
    # 1. Standardize Data using the Unified Physics Engine
    df_single = pd.DataFrame([planet_dict])
    df_eng = dp.apply_physics_engine(df_single).iloc[0]
    
    # 2. Atmosphere Model
    atmosphere_model = models['atmosphere']
    atmo_in = atmosphere_model['scaler'].transform(pd.DataFrame([df_eng[atmosphere_model['features']]]))
    s1 = atmosphere_model['model'].predict(atmo_in)[0]
    
    # 3. Orbit Model
    orbit_model = models['orbit']
    orbit_in = orbit_model['scaler'].transform(pd.DataFrame([df_eng[orbit_model['features']]]))
    s2 = orbit_model['model'].predict_proba(orbit_in)[0][1]
    
    # 4. Surface Model
    surface_model = models['surface']
    surface_in = surface_model['scaler'].transform(pd.DataFrame([df_eng[surface_model['features']]]))
    s3 = surface_model['model'].predict_proba(surface_in)[0][1]
    
    # 5. Meta-model (Stacking Layer)
    meta_model = models['meta_model']
    raw_score = meta_model.predict_proba(np.array([[s1, s2, s3]]))[0][1]
    
    # 6. Final Adjustments (Deliberate calibration cap for non-Earth candidates)
    if is_earth_control is None:
        is_earth_control = "Earth" in str(planet_dict.get('pl_name', ''))
    final = raw_score if is_earth_control else raw_score * dp.NON_EARTH_SCORE_CAP
        
    return {
        "name": planet_dict.get('pl_name', 'Unknown'),
        "scores": {"Atmos": s1, "Orbit": s2, "Surface": s3, "Raw": raw_score, "Final": final},
        "physics": df_eng
    }

# ==========================================
# 2. REPORTING (Batch Mode)
# ==========================================
def print_ensemble_status(results):
    """Prints the detailed stats to the console."""
    for r in results:
        p = r['physics']
        s = r['scores']
        star_type = "Red Dwarf" if p['st_mass'] < 0.6 else "Sun-like"
        
        print(f"\n" + "="*60)
        print(f"🚀 REPORT: {r['name'].upper()}")
        print("="*60)
        
        print(f"\n📊 FINAL HABITABILITY SCORE: {s['Final']:.3f}")
        print(f"   (Raw Meta-Model Probability: {s['Raw']:.3f})")

        print(f"\n🔬 COMPONENT BREAKDOWN:")
        print(f"   ├─ Atmosphere Surrogate: {s['Atmos']:.3f}  [Esc Vel: {p['escape_vel']:.2f} | Retention: {p['retention_prob']:.2f}]")
        print(f"   ├─ Orbit Model:       {s['Orbit']:.3f}  [Type: {star_type} | Period: {p['pl_orbper']:.1f}d]")
        print(f"   └─ Surface Model:     {s['Surface']:.3f}  [Temp: {p['pl_eqt']:.1f}K | Flux: {p['pl_insol']:.2f}]")
        print("-" * 60)

def generate_gemini_report_batch(results, api_key):
    """
    BATCH NARRATIVE GENERATOR
    Sends ALL planets in ONE request to bypass Rate Limits.
    """
    if not api_key: return

    genai.configure(api_key=api_key)
    
    # Try preferred model first, then fallback
    # We avoid 2.0-flash-lite since it has strict quotas
    models_to_try = ['gemini-2.0-flash', 'gemini-2.5-flash', 'gemini-2.0-flash-lite']
    
    model = None
    for m in models_to_try:
        try:
            model = genai.GenerativeModel(m)
            break
        except:
            continue
            
    if not model:
        print("❌ Could not connect to Gemini API. Using Offline Mode.")
        return

    print("\n📝 GENERATING BATCH NARRATIVE (1 Request)...")
    
    # Construct ONE giant prompt with all planets
    big_buffer = []
    for r in results:
        p = r['physics']
        s = r['scores']
        star_type = "Red Dwarf" if p['st_mass'] < 0.6 else "Sun-like"
        
        big_buffer.append(f"""
        === PLANET: {r['name']} ===
        TECHNICAL DATA:
        - Mass: {p['pl_masse_imputed']:.2f} Earths, Radius: {p['pl_rade_imputed']:.2f} Earths
        - Star: {star_type} ({p['st_mass']:.2f} Solar Mass)
        - Orbit: {p['pl_orbper']:.1f} days, Eccentricity: {p['pl_orbeccen']}
        - Surface: {p['pl_eqt']:.1f} K, Insolation: {p['pl_insol']:.2f} Earth Flux
        
        SCORES:
        - Atmosphere Model: {s['Atmos']:.2f}
        - Orbit Model: {s['Orbit']:.2f}
        - Surface Model: {s['Surface']:.2f}
        - FINAL VERDICT: {s['Final']:.3f}
        """)
        
    prompt = f"""
    Provide a neutral technical summary of the stacked model scores and physical parameters for the following exoplanets.
    
    DATA:
    {''.join(big_buffer)}
    
    INSTRUCTIONS:
    For EACH planet, write a summary in this EXACT format:
    
    [PLANET NAME]
    **Atmosphere Model:** [Analysis of gravity/atmosphere]
    **Orbit Model:** [Analysis of stability/year length]
    **Surface Model:** [Analysis of water/temp]
    **Meta-model Synthesis:** [Final verdict]
    
    (Separate planets with a dashed line)
    """
    
    try:
        response = model.generate_content(prompt)
        print("\n" + response.text + "\n")
        print("-" * 60)
    except Exception as e:
        print(f"❌ API Error: {e}")
        # Fallback offline
        print("\n⚠️ API Failed. Showing Offline Summary.")

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    API_KEY = os.environ.get("GEMINI_API_KEY")
    if not API_KEY:
        raise RuntimeError(
            "Missing GEMINI_API_KEY environment variable. "
            "Set it in your environment (see .env.example) before running celesto_main.py."
        )
    
    # 1. Load & Train
    if 'df_pscd' not in globals():
        df_pscd = dp.fetch_and_clean_data()
    
    if not df_pscd.empty:
        bundle = dp.prepare_datasets(df_pscd)
        models = {
            'atmosphere': at.train_atmosphere_model(bundle),
            'orbit': at.train_orbit_model(bundle),
            'surface': at.train_surface_model(bundle)
        }
        models['meta_model'] = at.train_meta_model(models['atmosphere'], models['orbit'], models['surface'], bundle)
        
        # 2. Define Planets
        earth = {
            'pl_name': 'Earth (Control)', 
            'pl_orbper': 365.25, 'pl_orbsmax': 1.0, 
            'pl_rade': 1.0, 'pl_masse': 1.0, 'pl_dens': 5.51, 
            'pl_insol': 1.0, 'pl_eqt': 255.0, 
            'st_teff': 5778.0, 'st_mass': 1.0, 'st_rad': 1.0
        }
        
        custom = {
            'pl_name': 'Pandora (Avatar)', 
            'pl_orbper': 11.2, 
            'pl_orbsmax': 0.05, 
            'pl_rade': 1.1, 
            'pl_masse': 0.8, 
            'pl_dens': 5.2, 
            'pl_insol': 0.65, 
            'pl_eqt': 234.0, 
            'st_teff': 3042.0, 
            'st_mass': 0.12, 
            'st_rad': 0.14
        }
        
        results = []
        # Process all planets locally first
        for p in [earth, custom]:
            is_ctrl = (p is earth)
            results.append(analyze_planet(p, models, is_earth_control=is_ctrl))
            
        # 3. Print Stats & Generate Batch Report
        print_ensemble_status(results)
        generate_gemini_report_batch(results, API_KEY)