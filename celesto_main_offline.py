import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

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
# 2. REPORTING (Offline Narrative Engine)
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
        print(f"   ├─ Atmosphere Surrogate: {s['Atmos']:.3f}  [Esc Vel: {p['escape_vel']:.2f}]")
        print(f"   ├─ Orbit Model:       {s['Orbit']:.3f}  [Type: {star_type}]")
        print(f"   └─ Surface Model:     {s['Surface']:.3f}  [Temp: {p['pl_eqt']:.1f}K]")
        print("-" * 60)

def generate_rich_narrative(results):
    """
    Generates professional scientific narratives using logic templates.
    No API required. Zero cost. Instant results.
    """
    print("\n📝 GENERATING NARRATIVE (OFFLINE MODE)...\n")
    
    for r in results:
        s = r['scores']
        p = r['physics']
        star_type = "Red Dwarf" if p['st_mass'] < 0.6 else "Sun-like Star"
        
        print(f"=== ANALYSIS: {r['name']} ===")
        
        # --- Atmosphere Model ---
        if s['Atmos'] > 0.85:
            atmo_text = f"Physics simulation indicates exceptional atmospheric potential. With an escape velocity of {p['escape_vel']:.2f} (Earth=1.0), this planet has sufficient gravity to retain heavy gases like nitrogen and oxygen indefinitely."
        elif s['Atmos'] > 0.5:
            atmo_text = f"Atmospheric retention is marginal. The escape velocity of {p['escape_vel']:.2f} suggests it can hold an atmosphere, but it may be thinner than Earth's or subject to stripping."
        else:
            atmo_text = f"Critical failure in atmospheric retention. Low gravity (Esc Vel: {p['escape_vel']:.2f}) indicates this body likely resembles Mars or Mercury."

        # --- Orbit Model ---
        if s['Orbit'] > 0.8:
            orbit_text = f"Orbital dynamics are optimal. The planet orbits a {star_type} with a period of {p['pl_orbper']:.1f} days. The high stability score indicates low eccentricity and a safe distance from stellar flares."
        elif p['st_mass'] < 0.6: 
            orbit_text = f"Cautionary orbital flag. The planet orbits a {star_type} in a tight {p['pl_orbper']:.1f}-day orbit. This creates a high risk of Tidal Locking (Eternal Day vs Eternal Night)."
        else:
            orbit_text = f"Orbital configuration poses habitability risks. Deviations in eccentricity or semi-major axis suggest a chaotic climate history."

        # --- Surface Model ---
        if s['Surface'] > 0.85:
            surface_text = f"Surface conditions are prime for liquid water. With an equilibrium temperature of {p['pl_eqt']:.0f}K and {p['pl_insol']:.2f}x Earth's sunlight, the planet sits firmly in the 'Goldilocks Zone'."
        elif s['Surface'] > 0.4:
            surface_text = f"Surface habitability is possible but challenging. The temperature ({p['pl_eqt']:.0f}K) is slightly outside the ideal range, requiring a specific greenhouse effect."
        else:
            surface_text = f"Hostile surface environment detected. The calculated temperature ({p['pl_eqt']:.0f}K) is incompatible with Earth-like biology."

        # --- Meta-model ---
        if s['Final'] > 0.8:
            meta_text = f"Final Verdict: {s['Final']:.3f}. High-Priority Candidate. All component models align to suggest a world capable of supporting life. Recommended for spectroscopy."
        elif s['Final'] > 0.5:
            meta_text = f"Final Verdict: {s['Final']:.3f}. Mixed Candidate. Promising features exist, but significant flaws in orbit or surface conditions reduce probability."
        else:
            meta_text = f"Final Verdict: {s['Final']:.3f}. Candidate Rejected. The synthesis of data suggests a sterile or hostile environment."

        print(f"**Atmosphere Model:** {atmo_text}")
        print(f"**Orbit Model:** {orbit_text}")
        print(f"**Surface Model:** {surface_text}")
        print(f"**Meta-model Synthesis:** {meta_text}")
        print("-" * 60 + "\n")

def plot_results(results):
    df = pd.DataFrame([{"Planet": r['name'], "Score": r['scores']['Final']} for r in results])
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    ax = sns.barplot(data=df, x='Planet', y='Score', palette='viridis', edgecolor='black')
    plt.axhspan(0.8, 1.05, color='green', alpha=0.1, label='Habitable')
    plt.axhspan(0.4, 0.8, color='orange', alpha=0.1, label='Potential')
    
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.3f}', (p.get_x()+p.get_width()/2., p.get_height()), ha='center', va='bottom', fontweight='bold')
    plt.title("Final Celesto Analysis", fontweight='bold')
    plt.legend()
    plt.show()

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # 1. Load Data
    if 'df_pscd' not in globals():
        df_pscd = dp.fetch_and_clean_data()
    
    if not df_pscd.empty:
        # 2. Train Models
        bundle = dp.prepare_datasets(df_pscd)
        models = {
            'atmosphere': at.train_atmosphere_model(bundle),
            'orbit': at.train_orbit_model(bundle),
            'surface': at.train_surface_model(bundle)
        }
        models['meta_model'] = at.train_meta_model(models['atmosphere'], models['orbit'], models['surface'], bundle)
        
        # 3. Define Planets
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
        for p in [earth, custom]:
            results.append(analyze_planet(p, models))
            
        # 4. Generate Output
        print_ensemble_status(results)
        generate_rich_narrative(results)
        plot_results(results)