# -*- coding: utf-8 -*-
"""
Created on Thu Jun 12 03:24:06 2025

@author: HP
"""
#############################################################################################
# SCRIPT COMPLET DE L'APPLICATION STREAMLIT - VERSION AVEC NAVIGATION CORRIGÉE
#############################################################################################
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
import copy
from collections import defaultdict
from scipy.stats import poisson

# Gestion sécurisée de Plotly pour éviter les erreurs si la librairie est absente
try:
    import plotly.graph_objects as go
except ImportError:
    go = None

# ==============================================================================
# 1. CONFIGURATION GLOBALE DE L'APPLICATION
# ==============================================================================
st.set_page_config(
    page_title="Simulateur de Football Avancé",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Constantes et Chemins d'Accès ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ==============================================================================
# 2. LOGIQUE DE SIMULATION (Le "Cerveau" de l'application - Inchangé)
# ==============================================================================
# --- Toutes les fonctions de simulation (load_model, simulate_season, etc.) restent ici ---
# --- Pour la concision, elles ne sont pas répétées, mais elles doivent être présentes ---

default_home_advantage = 0.15
default_attack = 0.5
default_defence = -0.5

@st.cache_resource
def load_model(league_name):
    preferred_filenames = [ f'model_dc_rf_reg_{league_name.replace(" ", "_")}.joblib', f'model_dc_rf_BIS_{league_name.replace(" ", "_")}.joblib', f'model_dc_rf_{league_name.replace(" ", "_")}.joblib' ]
    model_path_to_load = next((os.path.join(MODEL_DIR, fn) for fn in preferred_filenames if os.path.exists(os.path.join(MODEL_DIR, fn))), None)
    if model_path_to_load is None:
        st.error(f"Modèle introuvable pour {league_name}. Assurez-vous que les fichiers modèles sont dans le dossier '/models'.")
        return None
    return joblib.load(model_path_to_load)

def get_logo_path(team_name):
    team_logos = { "Arsenal": "https://logotyp.us/file/arsenal.svg", "Aston Villa": "https://logotyp.us/file/aston-villa.svg", "Bournemouth": "https://logotyp.us/file/afc-bournemouth.svg", "Brentford": "https://logotyp.us/file/brentford.svg", "Brighton": "https://logotyp.us/file/brighton-hove-albion.svg", "Chelsea": "https://logotyp.us/file/chelsea.svg", "Crystal Palace": "https://logotyp.us/file/crystal-palace.svg", "Everton": "https://logotyp.us/file/everton.svg", "Fulham": "https://logotyp.us/file/fulham.svg", "Ipswich": "https://logotyp.us/file/ipswich-town.svg", "Leicester": "https://logotyp.us/file/leicester-city.svg", "Liverpool": "https://logotyp.us/file/liverpool.svg", "Man City": "https://logotyp.us/file/manchester-city.svg", "Man United": "https://logotyp.us/file/manchester-united.svg", "Newcastle": "https://logotyp.us/file/newcastle-united.svg", "Nott'm Forest": "https://logotyp.us/file/nottingham-forest.svg", "Southampton": "https://logotyp.us/file/southampton.svg", "Tottenham": "https://logotyp.us/file/tottenham-hotspur.svg", "West Ham": "https://logotyp.us/file/west-ham-united.svg", "Wolves": "https://logotyp.us/file/wolverhampton-wanderers.svg", "Birmingham": "https://logotyp.us/file/birmingham-city.svg", "Blackburn": "https://logotyp.us/file/blackburn-rovers.svg", "Bristol City": "https://logotyp.us/file/bristol-city.svg", "Burnley": "https://logotyp.us/file/burnley.svg", "Cardiff": "https://logotyp.us/file/cardiff-city.svg", "Coventry": "https://logotyp.us/file/coventry-city.svg", "Derby": "https://logotyp.us/file/derby-county.svg", "Hull": "https://logotyp.us/file/hull-city.svg", "Leeds": "https://logotyp.us/file/leeds-united.svg", "Luton": "https://logotyp.us/file/luton-town.svg", "Middlesbrough": "https://logotyp.us/file/middlesbrough.svg", "Millwall": "https://upload.wikimedia.org/wikipedia/en/9/98/Millwall_FC_crest.svg", "Norwich": "https://logotyp.us/file/norwich-city.svg", "Oxford": "https://logotyp.us/file/oxford-united.svg", "Plymouth": "https://logotyp.us/file/plymouth-argyle.svg", "Portsmouth": "https://logotyp.us/file/portsmouth.svg", "Preston": "https://logotyp.us/file/preston_north_end.svg", "QPR": "https://logotyp.us/file/queens-parkrangers.svg", "Sheffield United": "https://logotyp.us/file/sheffield-united.svg", "Sheffield Weds": "https://logotyp.us/file/sheffield-wednesday.svg", "Stoke": "https://logotyp.us/file/stoke-city.svg", "Sunderland": "https://logotyp.us/file/sunderland.svg", "Swansea": "https://logotyp.us/file/swansea-city.svg", "Watford": "https://logotyp.us/file/watford.svg", "West Brom": "https://logotyp.us/file/west-bromwichalbion.svg" }
    return team_logos.get(team_name, f"https://placehold.co/40x40/eee/333?text={team_name[:2].upper()}")

def rho_correction_dc(x, y, lambda_val, mu_val, rho):
    if x == 0 and y == 0:
        return 1 - lambda_val * mu_val * rho
    elif x == 0 and y == 1:
        return 1 + lambda_val * rho
    elif x == 1 and y == 0:
        return 1 + mu_val * rho
    elif x == 1 and y == 1:
        return 1 - rho
    else:
        return 1.0  # pour tous les autres scores ≥ 2


def _get_match_params(model, home_team, away_team, home_adv_override=None):
    alphas, betas, home_advantages = model['alphas'], model['betas'], model['home_advantage']
    home_adv = home_adv_override if home_adv_override is not None else home_advantages.get(home_team, 0)
    lambda_val = np.exp(alphas.get(home_team, 0) + betas.get(away_team, 0) + home_adv)
    mu_val = np.exp(alphas.get(away_team, 0) + betas.get(home_team, 0))
    return lambda_val, mu_val, model.get('rho', 0)

def simulate_match_score(model, home_team, away_team, home_adv_override=None):
    lambda_val, mu_val, _ = _get_match_params(model, home_team, away_team, home_adv_override)
    return np.random.poisson(lambda_val), np.random.poisson(mu_val)

def predict_most_likely_outcome(model, home_team, away_team):
    lambda_val, mu_val, rho = _get_match_params(model, home_team, away_team)
    max_goals = 8
    score_matrix = np.zeros((max_goals, max_goals))
    for h in range(max_goals):
        for a in range(max_goals):
            prob = (rho_correction_dc(h, a, lambda_val, mu_val, rho) * poisson.pmf(h, lambda_val) * poisson.pmf(a, mu_val))
            score_matrix[h, a] = prob
    h_score, a_score = np.unravel_index(score_matrix.argmax(), score_matrix.shape)
    winner = home_team if h_score > a_score else "Match Nul" if h_score == a_score else away_team
    return winner, f"{h_score} - {a_score}"

def generate_generic_schedule(teams):
    return pd.DataFrame([{'HomeTeam': h, 'AwayTeam': a} for h in sorted(list(set(teams))) for a in sorted(list(set(teams))) if h != a])

def simulate_playoffs(model, teams_in_order):
    if len(teams_in_order) < 6: return "N/A"
    t3, t4, t5, t6 = teams_in_order[2:6]
    sf1_winner, _ = predict_most_likely_outcome(model, t3, t6)
    if sf1_winner == "Match Nul": sf1_winner = t3
    sf2_winner, _ = predict_most_likely_outcome(model, t4, t5)
    if sf2_winner == "Match Nul": sf2_winner = t4
    final_winner, _ = predict_most_likely_outcome(model, sf1_winner, sf2_winner)
    return final_winner if final_winner != "Match Nul" else (sf1_winner if teams_in_order.index(sf1_winner) < teams_in_order.index(sf2_winner) else sf2_winner)

def simulate_season(model, schedule, track_weekly_rankings=False):
    teams = pd.concat([schedule['HomeTeam'], schedule['AwayTeam']]).unique()
    points = {t: 0 for t in teams}
    gd = {t: 0 for t in teams}
    history = []
    shuffled = schedule.sample(frac=1).reset_index(drop=True)
    matches_per_day = len(teams) // 2
    for i, row in shuffled.iterrows():
        h, a = row.HomeTeam, row.AwayTeam
        h_g, a_g = simulate_match_score(model, h, a)
        gd[h] += h_g - a_g; gd[a] += a_g - h_g
        if h_g > a_g: points[h] += 3
        elif h_g == a_g: points[h] += 1; points[a] += 1
        else: points[a] += 3
        if track_weekly_rankings and (i + 1) % matches_per_day == 0 and i > 0:
            journee = (i + 1) // matches_per_day
            df = pd.DataFrame({'Équipe': list(points.keys()), 'Points': list(points.values()), 'Diff': list(gd.values())}).sort_values(['Points', 'Diff'], ascending=False).reset_index(drop=True)
            df['Classement'] = df.index + 1
            df['Journée'] = journee
            history.append(df)
    final = pd.DataFrame({'Équipe': list(points.keys()), 'Pts': list(points.values()), 'GD': list(gd.values())}).sort_values(['Pts', 'GD'], ascending=False).reset_index(drop=True)
    return final, pd.concat(history) if history else pd.DataFrame()

def get_next_season_teams(pl, ch, ch_model):
    relegated = pl.tail(3)['Équipe'].tolist()
    promoted_auto = ch.head(2)['Équipe'].tolist()
    playoff_winner = simulate_playoffs(ch_model, ch['Équipe'].tolist())
    promoted = promoted_auto + [playoff_winner]
    new_pl = sorted(list((set(pl['Équipe']) - set(relegated)) | set(promoted)))
    new_ch = sorted(list((set(ch['Équipe']) - set(promoted)) | set(relegated)))
    return new_pl, new_ch, promoted, relegated, playoff_winner

def adjust_model_params(pl_model, ch_model, new_pl, new_ch, promoted, relegated):
    next_pl, next_ch = ({'alphas': {}, 'betas': {}, 'home_advantage': {}} for _ in range(2))
    pl_alphas, pl_betas = list(pl_model['alphas'].values()), list(pl_model['betas'].values())
    ch_alphas, ch_betas = list(ch_model['alphas'].values()), list(ch_model['betas'].values())
    avg_alpha_b_pl, avg_beta_b_pl = np.mean(sorted(pl_alphas)[:5]), np.mean(sorted(pl_betas, reverse=True)[:5])
    avg_alpha_t_ch, avg_beta_t_ch = np.mean(sorted(ch_alphas, reverse=True)[:5]), np.mean(sorted(ch_betas)[:5])
    for team in new_pl:
        params, source_model, avg_a, avg_b = (next_pl, ch_model, avg_alpha_b_pl, avg_beta_b_pl) if team in promoted else (next_pl, pl_model, 0, 0)
        if team in promoted:
            params['alphas'][team] = (source_model['alphas'][team] + avg_a) / 2
            params['betas'][team] = (source_model['betas'][team] + avg_b) / 2
            params['home_advantage'][team] = source_model['home_advantage'][team]
        else:
            for p in params: params[p][team] = source_model[p][team]
    for team in new_ch:
        params, source_model, avg_a, avg_b = (next_ch, pl_model, avg_alpha_t_ch, avg_beta_t_ch) if team in relegated else (next_ch, ch_model, 0, 0)
        if team in relegated:
            params['alphas'][team] = (source_model['alphas'][team] + avg_a) / 2
            params['betas'][team] = (source_model['betas'][team] + avg_b) / 2
            params['home_advantage'][team] = source_model['home_advantage'][team]
        else:
            for p in params: params[p][team] = source_model[p][team]
    return {'rho': pl_model['rho'], 'trained_teams': new_pl, **next_pl}, {'rho': ch_model['rho'], 'trained_teams': new_ch, **next_ch}

def run_monte_carlo_simulation(model, schedule, num_simulations=100):
    teams = pd.concat([schedule['HomeTeam'], schedule['AwayTeam']]).unique()
    outcomes = {t: {'promoted': 0, 'relegated': 0} for t in teams}
    is_ch = len(teams) > 20
    for _ in range(num_simulations):
        table, _ = simulate_season(model, schedule)
        if is_ch:
            promoted = table.head(2)['Équipe'].tolist() + [simulate_playoffs(model, table['Équipe'].tolist())]
            for t in promoted:
                if t in outcomes: outcomes[t]['promoted'] += 1
        else:
            for t in table.tail(3)['Équipe'].tolist():
                if t in outcomes: outcomes[t]['relegated'] += 1
    df = pd.DataFrame.from_dict(outcomes, orient='index')
    df['Promotion'] = df['promoted'] / num_simulations
    df['Relégation'] = df['relegated'] / num_simulations
    return df[['Promotion', 'Relégation']]

@st.cache_data
def get_full_simulation(start_season_str, mc_simulations=100):
    pl_base, ch_base = load_model("Premier League"), load_model("Championship")
    if not pl_base or not ch_base: return {}
    data = {}
    pl_model, ch_model = copy.deepcopy(pl_base), copy.deepcopy(ch_base)
    start_year = int(start_season_str.split('-')[0])
    for year in range(start_year, 2030):
        season = f"{year}-{year+1}"
        if year == 2024:
            pl_teams = ["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea", "Crystal Palace", "Everton", "Fulham", "Ipswich", "Leicester", "Liverpool", "Man City", "Man United", "Newcastle", "Nott'm Forest", "Southampton", "Tottenham", "West Ham", "Wolves"]
            ch_teams = ["Blackburn", "Bristol City", "Burnley", "Cardiff", "Coventry", "Derby", "Hull", "Leeds", "Luton", "Middlesbrough", "Millwall", "Norwich", "Oxford", "Plymouth", "Portsmouth", "Preston", "QPR", "Sheffield United", "Sheffield Weds", "Stoke", "Sunderland", "Swansea", "Watford", "West Brom"]
            pl_model['trained_teams'], ch_model['trained_teams'] = pl_teams, ch_teams
        else:
            pl_teams, ch_teams = pl_model['trained_teams'], ch_model['trained_teams']
        for teams, model in [(pl_teams, pl_model), (ch_teams, ch_model)]:
            for t in teams:
                if t not in model['home_advantage']: model['home_advantage'][t] = default_home_advantage
                if t not in model['alphas']: model['alphas'][t] = default_attack
                if t not in model['betas']: model['betas'][t] = default_defence
        pl_table, weekly_pl = simulate_season(pl_model, generate_generic_schedule(pl_teams), track_weekly_rankings=True)
        ch_table, weekly_ch = simulate_season(ch_model, generate_generic_schedule(ch_teams), track_weekly_rankings=True)
        new_pl, new_ch, promoted, relegated, playoff_winner = get_next_season_teams(pl_table, ch_table, ch_model)
        data[season] = {"pl_table": pl_table, "ch_table": ch_table, "weekly_pl": weekly_pl, "weekly_ch": weekly_ch, "pl_teams": pl_teams, "ch_teams": ch_teams, "pl_model": pl_model, "ch_model": ch_model, "promoted": promoted, "relegated": relegated, "playoff_winner": playoff_winner}
        pl_model, ch_model = adjust_model_params(pl_model, ch_model, new_pl, new_ch, promoted, relegated)
    return data

# ==============================================================================
# 3. COMPOSANTS D'INTERFACE VISUELS (Inchangés)
# ==============================================================================
def display_prob_gauges(df, prob_col, title, color_hex):
    st.subheader(title)
    df_filtered = df.loc[df[prob_col] > 0.001].sort_values(by=prob_col, ascending=False).reset_index().rename(columns={'index': 'Équipe'})
    if df_filtered.empty:
        st.info("Aucune probabilité significative à afficher.")
        return
    with st.container(border=True):
        c1, c2, c3 = st.columns([0.1, 0.6, 0.3])
        c1.markdown("**#**"); c2.markdown("**Équipe**"); c3.markdown("**Probabilité (%)**")
        st.markdown("""<hr style="margin: 5px 0; border-color: #444;">""", unsafe_allow_html=True)
        for i, row in df_filtered.iterrows():
            c1, c2, c3 = st.columns([0.1, 0.6, 0.3])
            c1.markdown(f"**{i+1}**")
            c2.markdown(f'<div style="display: flex; align-items: center; height: 30px;"><img src="{get_logo_path(row["Équipe"])}" style="width: 25px; height: 25px; margin-right: 10px;"><span>{row["Équipe"]}</span></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<style>.stProgress > div > div > div > div {{ background-color: {color_hex}; }}</style>', unsafe_allow_html=True)
                st.progress(row[prob_col], text=f"{row[prob_col]*100:.1f}%")

def style_dataframe(df, league):
    def highlight_zones(row):
        styles = [''] * len(row)
        if league == 'pl':
            if 1 <= row['Position'] <= 4: styles = ['background-color: #dbeafe; font-weight: bold;'] * len(row)
            elif row['Position'] == 5: styles = ['background-color: #e0e7ff;'] * len(row)
            elif row['Position'] >= 18: styles = ['background-color: #fee2e2; color: #991b1b;'] * len(row)
        elif league == 'ch':
            if 1 <= row['Position'] <= 2: styles = ['background-color: #dcfce7; font-weight: bold;'] * len(row)
            elif 3 <= row['Position'] <= 6: styles = ['background-color: #fef9c3;'] * len(row)
            elif row['Position'] >= 22: styles = ['background-color: #fee2e2; color: #991b1b;'] * len(row)
        return styles
    return df.style.apply(highlight_zones, axis=1).hide(axis="index").format({'Pts': "{:.0f}", 'GD': "{:+} G"})

# ==============================================================================
# 4. STRUCTURE DES PAGES (MODIFIÉE POUR LA NOUVELLE NAVIGATION)
# ==============================================================================
def page_accueil():
    """
    Page d'accueil optimisée : Hero animé, méthodologie responsive, nouvelles sections.
    """
    HERO_IMAGE = "https://resources.premierleague.pulselive.com/photo-resources/2025/09/10/14698de4-1df7-4b29-bce8-602a2cdb81df/Garnacho-and-Isak.png?width=1440"

    # --- CSS global centralisé ---
    st.markdown(f"""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;900&display=swap" rel="stylesheet">
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap" rel="stylesheet">
        <style>
            /* BOUTONS STREAMLIT MODERNES */
            .stButton > button {{
                background: linear-gradient(135deg, #0ea5e9 0%, #3b82f6 100%) !important; /* dégradé bleu dynamique */
                color: white !important;
                border: none !important;
                padding: 1rem 2.5rem !important; /* plus de padding pour un bouton plus large */
                border-radius: 10px !important; /* style pill */
                font-weight: 800 !important; /* texte encore plus épais */
                font-size: 1.25rem !important; /* texte plus grand */
                transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important; /* transition fluide et moderne */
                box-shadow: 0 6px 20px rgba(14, 165, 233, 0.3) !important; /* ombre douce */
                text-transform: uppercase !important;
                letter-spacing: 1px !important; /* espacement lettres plus visible */
                cursor: pointer !important;
            }}

            /* Hover */
            .stButton > button:hover {{
                transform: translateY(-3px) scale(1.05) !important; /* léger zoom + montée */
                box-shadow: 0 12px 35px rgba(14, 165, 233, 0.5) !important; /* ombre plus profonde */
                background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%) !important; /* variation de bleu au hover */
            }}

            /* Active (clic) */
            .stButton > button:active {{
                transform: translateY(0px) scale(0.98) !important; /* effet pression au clic */
                box-shadow: 0 6px 20px rgba(14, 165, 233, 0.3) !important; /* ombre revient normale */
            }}
            
            /* RESET DE BASE */
            html, body, #root, .stApp, .main {{
                height: 100%;
                margin: 0;
                padding: 0;
                font-family: 'Inter', sans-serif;
            }}
            
            /* STRUCTURE FLEX GLOBALE */
            .stApp {{
                display: flex !important;
                flex-direction: column !important;
                min-height: 100vh !important;
            }}
            
            .main {{
                flex: 1 !important;
                display: flex !important;
                flex-direction: column !important;
            }}
            
            .main .block-container {{ 
                padding: 0 !important; 
                max-width: 100% !important; 
                flex: 1 !important;
                display: flex !important;
                flex-direction: column !important;
            }}
            
            /* MASQUER ÉLÉMENTS STREAMLIT */
            header, #MainMenu, footer {{visibility: hidden !important;}}

            /* HERO SECTION */
            .hero-container {{
                position: relative;
                width: 100%;
                height: 100vh;
                display: flex; 
                flex-direction: column;
                justify-content: center; 
                align-items: center;
                text-align: center; 
                color: white;
                background: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
                            url('{HERO_IMAGE}') no-repeat center center/cover;
                padding: 20px;
                margin: 0;
            }}
            .hero-content {{
                position: relative;
                z-index: 2;
                display: flex;
                flex-direction: column;
                align-items: center;
            }}
            .hero-container h1 {{
                font-size: 3.5rem; 
                font-weight: 900;
                margin-bottom: 1rem; 
                line-height: 1.2;
            }}
            .hero-container p {{
                font-size: 1.5rem; 
                max-width: 800px;
                margin: 0 auto 2.5rem auto;
                color: #e5e7eb; 
                line-height: 1.6;
            }}
            
            /* Style pour le bouton principal */
            .hero-button {{
                background: linear-gradient(135deg, #0ea5e9 0%, #3b82f6 100%);
                color: white;
                padding: 1rem 2.5rem;
                border-radius: 50px;
                font-weight: 800;
                font-size: 1.25rem;
                text-decoration: none;
                transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
                box-shadow: 0 6px 20px rgba(14, 165, 233, 0.3);
                letter-spacing: 1px;
                text-transform: uppercase;
                display: inline-block;
                margin-top: 2rem;
                cursor: pointer;
            }}
            .hero-button:hover {{
                transform: translateY(-3px) scale(1.05);
                box-shadow: 0 12px 35px rgba(14, 165, 233, 0.5);
                background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%);
            }}

            /* ANIMATIONS */
            @keyframes fadeInUp {{
                from {{ opacity: 0; transform: translateY(40px); }}
                to {{ opacity: 1; transform: translateY(0); }}
            }}
            .fade-in-1 {{ animation: fadeInUp 1s ease forwards; animation-delay: 0.3s; opacity: 0; }}
            .fade-in-2 {{ animation: fadeInUp 1.3s ease forwards; animation-delay: 0.6s; opacity: 0; }}
            .fade-in-3 {{ animation: fadeInUp 1.6s ease forwards; animation-delay: 0.9s; opacity: 0; }}
            
            /* SECTIONS GÉNÉRIQUES */
            .section {{
                padding: 4rem 1rem;
                width: 100%;
            }}
            .section-container {{
                max-width: 1200px; 
                margin: 0 auto;
                text-align: center;
            }}
            .title-block {{ text-align: center; margin-bottom: 3rem; }}
            .section-title {{
                font-size: 3.5rem; 
                font-weight: 900; 
                color: #111827;
                margin-bottom: 0.5rem;
                text-align: center;
                background: linear-gradient(135deg, #0ea5e9 0%, #3b82f6 100%);
                background-clip: text;
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                text-shadow: 0 2px 4px rgba(0,0,0,0.1);
                letter-spacing: -1px;
            }}
            /* CORRECTION POUR LE SOUS-TITRE */
            .section-subtitle {{
                margin: 0 auto 2.5rem auto; 
                font-size: 1.8rem; 
                color: #6b7280;
                text-align: center;
                line-height: 1.7;
                font-weight: 500;
            }}

            /* METHODOLOGIE */
            .method-grid {{
                margin-top: 4rem; 
                display: grid;
                grid-template-columns: repeat(3, 1fr); 
                gap: 2rem;
            }}
            .method-card {{
                text-align: center; 
                padding: 2.5rem;
                border: 1px solid #e5e7eb; 
                border-radius: 1rem;
                box-shadow: 0 8px 25px rgba(0,0,0,0.08);
                transition: all 0.4s ease;
                background: white;
            }}
            .method-card:hover {{
                box-shadow: 0 20px 40px rgba(0,0,0,0.15);
                transform: translateY(-8px);
                border-color: #0ea5e9;
            }}
            .method-icon {{
                display: flex; 
                align-items: center; 
                justify-content: center;
                height: 4.5rem; 
                width: 4.5rem;
                border-radius: 50%; 
                background: linear-gradient(135deg, #0ea5e9 0%, #3b82f6 100%);
                color: white; 
                margin: 0 auto 1.5rem auto;
                font-size: 2rem;
                box-shadow: 0 4px 12px rgba(14, 165, 233, 0.3);
            }}
            .method-card h3 {{
                margin-top: 1.5rem; 
                font-size: 1.4rem; 
                font-weight: 800; 
                color: #111827;
                text-align: center;
            }}
            .method-card p {{
                margin-top: 1rem; 
                color: #6b7280;
                text-align: center;
                line-height: 1.6;
                font-size: 1rem;
            }}

            /* Boutons de navigation - Style */
            .nav-buttons-container .stButton > button {{
                background: #f0f2f6 !important;
                color: #374151 !important;
                font-weight: 600 !important;
                border-radius: 8px !important;
                box-shadow: none !important;
                transition: all 0.3s ease !important;
                text-transform: none !important;
                letter-spacing: normal !important;
            }}
            .nav-buttons-container .stButton > button:hover {{
                background-color: #e2e8f0 !important;
                transform: translateY(-2px) !important;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important;
            }}

            /* SECTION LOGOS */
            .logos-container {{
                margin-top: 3rem; 
                display: flex; 
                justify-content: center; 
                align-items: center; 
                gap: 3rem;
                flex-wrap: wrap;
            }}
            .logo-item {{
                display: flex; 
                flex-direction: column; 
                align-items: center; 
                gap: 1rem;
                transition: transform 0.3s ease;
            }}
            .logo-item:hover {{ transform: scale(1.05); }}
            .logo-item img {{
                height: 7rem; 
                transition: transform 0.3s ease;
                filter: drop-shadow(0 4px 8px rgba(0,0,0,0.1));
            }}
            .logo-item span {{
                font-size: 1.25rem; 
                font-weight: 600; 
                color: #374151;
            }}
            .plus-separator {{
                color: #d1d5db; 
                font-size: 2.5rem; 
                font-weight: 200;
            }}

            /* CONTENU PRINCIPAL */
            .page-content {{
                flex: 1 !important;
                display: flex !important;
                flex-direction: column !important;
            }}

            /* Responsive */
            @media (max-width: 768px) {{
                .hero-container h1 {{ font-size: 2.5rem; }}
                .hero-container p {{ font-size: 1.2rem; max-width: 90%; }}
                .method-grid {{ grid-template-columns: 1fr; gap: 1.5rem; }}
                .section-title {{ font-size: 2rem; }}
                .section-subtitle {{ font-size: 1.1rem; }}
                .logos-container {{ flex-direction: column; gap: 2rem; }}
                .plus-separator {{ display: none; }}
            }}
        </style>
    """, unsafe_allow_html=True)

    # --- SCRIPT JAVASCRIPT POUR LA NAVIGATION ---
    # Cette méthode permet de déclencher une action Streamlit depuis un bouton HTML
    st.markdown("""
        <script>
        function navigateToSimulator() {
            window.location.href = window.location.origin + window.location.pathname + '?nav=simulator';
        }
        function navigateToTab(tabName) {
            window.location.href = window.location.origin + window.location.pathname + '?nav=simulator&tab=' + tabName;
        }
        </script>
    """, unsafe_allow_html=True)
    
    # --- HERO SECTION AVEC BOUTON INTÉGRÉ ---
    st.markdown(f"""
        <div class="hero-container">
            <div class="hero-content">
                <h1 class="fade-in-1">EPL <span style="color:#38bdf8;">Predictor</span></h1>
                <p class="fade-in-2">Là où la data rencontre la passion du jeu.<br>Simulez des saisons complètes et analysez les probabilités !</p>
                <div class="fade-in-3">
                    <a href="?nav=simulator" class="hero-button">Lancer le simulateur</a>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Vérification du paramètre d'URL pour la navigation
    query_params = st.query_params
    if 'nav' in query_params and query_params['nav'] == 'simulator':
        st.session_state.view = 'simulator'
        if 'tab' in query_params:
            tab_name = query_params['tab']
            if tab_name == 'analyse':
                st.session_state.active_tab = 0
            elif tab_name == 'montecarlo':
                st.session_state.active_tab = 2
            elif tab_name == 'faceaface':
                st.session_state.active_tab = 3
        st.query_params.clear() # Nettoyer les paramètres pour éviter les rechargements inutiles
        st.rerun()

    # --- METHODOLOGIE SECTION ---
    st.markdown("""
        <section class="section" style="background-color: white;">
            <div class="section-container">
                <div class="title-block">
                <h2 class="section-title">La puissance de notre modèle en 3 étapes</h2>
                <p class="section-subtitle">
                    Découvrez la méthodologie innovante qui alimente nos prédictions avec une précision remarquable et une transparence totale.
                </p>
                </div>
                <div class="method-grid">
                    <div class="method-card">
                        <div class="method-icon">📊</div>
                        <h3>Modélisation statistique</h3>
                        <p>
                            Nous analysons des milliers de matchs historiques pour évaluer avec précision la force d'attaque, de défense et l'avantage à domicile de chaque équipe.
                        </p>
                    </div>
                    <div class="method-card">
                        <div class="method-icon">🎯</div>
                        <h3>Intégration des xG</h3>
                        <p>
                            Notre algorithme intègre les <i>Expected Goals</i> (xG) les plus récents pour ajuster nos prédictions à la dynamique actuelle des équipes.
                        </p>
                    </div>
                    <div class="method-card">
                        <div class="method-icon">📈</div>
                        <h3>Calcul des probabilités</h3>
                        <p>
                            Chaque saison est simulée des milliers de fois via Monte-Carlo pour vous offrir les probabilités de classement les plus fiables.
                        </p>
                    </div>
                </div>
            </div>
        </section>
    """, unsafe_allow_html=True)
    
    # --- SECTION "PRÉSENTATION DE L'APPLICATION" ---
    st.markdown("""
        <section class="section" style="background-color: #f9fafb;">
            <div class="section-container">
                <h2 class="section-title">Simulateur relégation & promotion</h2>
                <p class="section-subtitle">
                    Prédisez en temps réel les équipes reléguées de la Premier League et promues de la Championship à la fin de la saison avec une précision statistique avancée.
                </p>
                <div class="logos-container">
                    <div class="logo-item">
                        <img src="https://logotyp.us/file/premier-league.svg" alt="Logo Premier League" />
                        <span>Premier League</span>
                    </div>
                    <div class="plus-separator">+</div>
                    <div class="logo-item">
                        <img src="https://logotyp.us/file/championship.svg" alt="Logo Championship" />
                        <span>Championship</span>
                    </div>
                </div>
            </div>
        </section>
    """, unsafe_allow_html=True)

    # --- SECTION "PRÊT À PASSER À L'ACTION" ---
    st.markdown("""
        <section class="section" style="background-color: white;">
            <div class="section-container">
                <h2 class="section-title">Prêt à passer à l'action ?</h2>
                <p class="section-subtitle">
                    Explorez toutes les fonctionnalités avancées de notre simulateur et découvrez les prédictions exclusives pour les saisons à venir.
                </p>
            </div>
        </section>
    """, unsafe_allow_html=True)
    
    # Boutons de navigation avec Streamlit natif
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Voir les classements", use_container_width=True, key="analyse_button"):
            st.session_state.view = 'simulator'
            st.session_state.active_tab = 0
            st.rerun()
    with col2:
        if st.button("Lancer une simulation", use_container_width=True, key="montecarlo_button"):
            st.session_state.view = 'simulator'
            st.session_state.active_tab = 2
            st.rerun()
    with col3:
        if st.button("Analyser un face-à-face", use_container_width=True, key="faceaface_button"):
            st.session_state.view = 'simulator'
            st.session_state.active_tab = 3
            st.rerun()

def page_header():
    st.markdown('<div style="text-align: center; margin-bottom: 20px;"><h1 style="font-weight: 800; font-size: 2.5rem;"><span style="color: #0ea5e9;">Simulateur</span> de Football Avancé</h1><p style="color: #6b7280;">Explorez les classements futurs de la Premier League et de la Championship.</p></div>', unsafe_allow_html=True)

def page_analyse_saison(results):
    st.header("Analyse de Saison")
    season = st.selectbox("Choisir une saison simulée :", list(results.keys()))
    if not season: return
    data = results[season]
    pl = data['pl_table'].copy(); pl.insert(0, 'Position', range(1, len(pl) + 1))
    ch = data['ch_table'].copy(); ch.insert(0, 'Position', range(1, len(ch) + 1))
    with st.container(border=True):
        st.subheader("Bilan des promotions et relégations")
        c1, c2 = st.columns(2)
        with c1:
            st.error("**Relégués de Premier League**", icon="⏬")
            for team in data['relegated']: st.markdown(f"- {team}")
        with c2:
            st.success("**Promus en Premier League**", icon="🏆")
            for team in data['promoted'][:2]: st.markdown(f"- {team} (Direct)")
            st.markdown(f"- **{data['playoff_winner']}** (Vainqueur des barrages)")
    st.divider()
    t1, t2 = st.columns(2)
    with t1:
        st.subheader(f"Premier League {season}")
        st.dataframe(style_dataframe(pl, 'pl'), use_container_width=True)
    with t2:
        st.subheader(f"Championship {season}")
        st.dataframe(style_dataframe(ch, 'ch'), use_container_width=True)

def page_evolution(results):
    st.header("Évolution du classement par équipe")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        season = c1.selectbox("Saison", list(results.keys()), key="ev_season")
        if not season: return
        data = results[season]
        champ = c2.selectbox("Championnat", ["Premier League", "Championship"], key="ev_champ")
        teams, weekly, total_journees = (data['pl_teams'], data['weekly_pl'], 38) if champ == "Premier League" else (data['ch_teams'], data['weekly_ch'], 46)
        team = c3.selectbox("Équipe", sorted(teams), key="ev_team")
    if team and not weekly.empty:
        evo_data = weekly[weekly['Équipe'] == team]
        if not evo_data.empty:
            fig = go.Figure(go.Scatter(x=evo_data['Journée'], y=evo_data['Classement'], mode='lines+markers', line=dict(color='#0ea5e9', width=3)))
            fig.update_layout(title=f"Évolution du classement de {team}", yaxis_autorange='reversed', xaxis_title='Journée', yaxis_title='Classement', xaxis=dict(range=[1, total_journees]), plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        else: st.warning("Aucune donnée d'évolution disponible.")

def page_monte_carlo(results):
    st.header("Simulation de Monte-Carlo")
    with st.container(border=True):
        c1, c2 = st.columns([0.6, 0.4])
        season = c1.selectbox("Saison à analyser", list(results.keys()), key='mc_season')
        mc_count = c2.slider("Nombre de simulations", 10, 100, value=st.session_state.get('mc_count', 50), step=10, key='mc_count')
    if not season: return
    data = results[season]
    if st.button(f"Lancer {mc_count} simulations", type="primary", use_container_width=True):
        progress_bar = st.progress(0, text="Lancement des simulations...")
        st.session_state['pl_probs'] = run_monte_carlo_simulation(data['pl_model'], generate_generic_schedule(data['pl_teams']), mc_count)
        progress_bar.progress(0.5, text="Simulation PL terminée. Lancement CH...")
        st.session_state['ch_probs'] = run_monte_carlo_simulation(data['ch_model'], generate_generic_schedule(data['ch_teams']), mc_count)
        progress_bar.progress(1.0, text="Simulations terminées !"); time.sleep(1); progress_bar.empty()
    if 'pl_probs' in st.session_state and 'ch_probs' in st.session_state:
        c1, c2 = st.columns(2)
        with c1: display_prob_gauges(st.session_state['pl_probs'], "Relégation", "Premier League – Relégation", "#ef4444")
        with c2: display_prob_gauges(st.session_state['ch_probs'], "Promotion", "Championship – Promotion", "#22c55e")

def page_face_a_face(results):
    st.header("Analyse d'un face-à-face")
    c1, c2 = st.columns(2)
    season = c1.selectbox("Saison", list(results.keys()), key='ff_season')
    if not season: return
    champ = c2.selectbox("Championnat", ['Premier League', 'Championship'], key='ff_champ')
    data = results[season]
    model, teams = (data['pl_model'], data['pl_teams']) if champ == 'Premier League' else (data['ch_model'], data['ch_teams'])
    with st.container(border=True):
        st.subheader("Sélection des équipes")
        col_home, col_away = st.columns(2)
        home = col_home.selectbox("Équipe à domicile", sorted(teams), key='ff_home', index=0)
        away = col_away.selectbox("Équipe à l'extérieur", sorted(teams), key='ff_away', index=1)
    if home and away and home != away:
        st.divider()
        with st.container(border=True):
            st.subheader("Prédiction du match")
            winner, score = predict_most_likely_outcome(model, home, away)
            m1, m2 = st.columns(2)
            m1.metric("Score le plus probable", score)
            m2.metric("Vainqueur probable", winner)

def page_simulateur():
    """Conteneur pour toute la logique d'affichage du simulateur avec navigation sidebar uniquement."""
    res = get_full_simulation('2024-2025')
    if not res: 
        st.error("Erreur de chargement des modèles.")
        st.stop()

    page_header()
    
    # Déterminer l'onglet actif depuis session_state
    active_tab = st.session_state.get('active_tab', 0)
    
    # Afficher directement le contenu en fonction de l'onglet actif
    if active_tab == 0:
        page_analyse_saison(res)
    elif active_tab == 1:
        page_evolution(res)
    elif active_tab == 2:
        page_monte_carlo(res)
    elif active_tab == 3:
        page_face_a_face(res)

    # Sidebar pour navigation
    st.sidebar.title("")
    if st.sidebar.button("🔙 Retour à l'accueil"):
        st.session_state.view = 'home'
        # Nettoyer les états de session spécifiques au simulateur
        st.session_state.pop('pl_probs', None)
        st.session_state.pop('ch_probs', None)
        st.session_state.pop('active_tab', None)
        st.rerun()

    # Boutons sidebar pour changer d'onglet
    st.sidebar.markdown("---")
    st.sidebar.subheader("Navigation")
    
    # Mise en évidence du bouton actif avec CSS personnalisé
    button_style = """
        <style>
        .stButton > button {
            width: 100%;
        }
        .active-section {
            background-color: #0ea5e9 !important;
            color: white !important;
        }
        </style>
    """
    st.sidebar.markdown(button_style, unsafe_allow_html=True)
    
    if st.sidebar.button("📊 Analyse par saison", 
                        use_container_width=True, 
                        type="primary" if active_tab == 0 else "secondary",
                        key="nav_analyse"):
        st.session_state.active_tab = 0
        st.rerun()
    
    if st.sidebar.button("📈 Évolution", 
                        use_container_width=True, 
                        type="primary" if active_tab == 1 else "secondary",
                        key="nav_evolution"):
        st.session_state.active_tab = 1
        st.rerun()
    
    if st.sidebar.button("🎲 Monte-Carlo", 
                        use_container_width=True, 
                        type="primary" if active_tab == 2 else "secondary",
                        key="nav_montecarlo"):
        st.session_state.active_tab = 2
        st.rerun()
    
    if st.sidebar.button("⚔️ Versus", 
                        use_container_width=True, 
                        type="primary" if active_tab == 3 else "secondary",
                        key="nav_faceaface"):
        st.session_state.active_tab = 3
        st.rerun()
        
# ==============================================================================
# 5. NAVIGATION PRINCIPALE (LOGIQUE CENTRALE)
# ==============================================================================

# Initialisation de l'état de la vue
if 'view' not in st.session_state:
    st.session_state.view = 'home'

# Affichage conditionnel basé sur l'état
if st.session_state.view == 'home':
    page_accueil()
else: # if st.session_state.view == 'simulator'
    page_simulateur()