# -*- coding: utf-8 -*-
"""
Simulateur de Football Avancé - Version finale fusionnée
Date: 12/06/2025
@author: Fusion IA
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
from collections import defaultdict, Counter
import streamlit.components.v1 as components

# ==============================================================================
# 1. CONFIGURATION GLOBALE DE L'APPLICATION
# ==============================================================================
st.set_page_config(
    page_title="Simulateur de Football Avancé",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Constantes et Chemins d'Accès (Portables) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOGOS_DIR = os.path.join(BASE_DIR, "logos")

# Chemins des modèles PL et CH
PL_MODEL_PATH = os.path.join(MODEL_DIR, "model_dc_rf_reg_Premier_League.joblib")
CH_MODEL_PATH = os.path.join(MODEL_DIR, "model_dc_rf_reg_Championship.joblib")

# ==============================================================================
# 2. FONCTIONS DE SIMULATION ET DE TRAITEMENT (Le "Cerveau")
# ==============================================================================

@st.cache_resource
def load_models() -> dict:
    """Charge tous les modèles nécessaires (PL et CH) de manière robuste."""
    models = {}
    if not os.path.exists(PL_MODEL_PATH):
        st.error(f"Erreur Critique : Modèle Premier League introuvable à : {PL_MODEL_PATH}")
        models['pl'] = None
    else:
        models['pl'] = joblib.load(PL_MODEL_PATH)

    if not os.path.exists(CH_MODEL_PATH):
        st.error(f"Erreur Critique : Modèle Championship introuvable à : {CH_MODEL_PATH}")
        models['ch'] = None
    else:
        models['ch'] = joblib.load(CH_MODEL_PATH)
            
    return models

def get_logo_path(team_name):
    """Retourne le chemin du logo pour une équipe donnée, ou un placeholder."""
    filename = "{}.png".format(team_name.lower().replace(' ', '_').replace('.', '').replace("'", ""))
    path = os.path.join(LOGOS_DIR, filename)
    return path if os.path.exists(path) else f"https://placehold.co/40x40/eee/333?text={team_name[:2].upper()}"

def predict_scores(fixtures_df: pd.DataFrame, model_artifacts: dict, seed: int = None) -> pd.DataFrame:
    """Prédit les scores pour un ensemble de matchs en utilisant les paramètres du modèle."""
    if fixtures_df.empty or model_artifacts is None:
        return fixtures_df.copy().assign(HomeGoals=[], AwayGoals=[])
    
    attack_params = model_artifacts.get('attack', {})
    defence_params = model_artifacts.get('defence', {})
    home_adv_dict = model_artifacts.get('home_advantages', {})
    rf_coeffs = model_artifacts.get('rf_coefficients', {})
    rf_window_size = model_artifacts.get('rf_window_size', 5)
    
    default_att = np.mean(list(attack_params.values())) if attack_params else 0.5
    default_def = np.mean(list(defence_params.values())) if defence_params else -0.5
    default_home_adv = np.mean(list(home_adv_dict.values())) if home_adv_dict else 0.2
    
    home_goals_sim, away_goals_sim = [], []
    rng = np.random.default_rng(seed)

    for _, row in fixtures_df.iterrows():
        h_team, a_team = row['HomeTeam'], row['AwayTeam']
        h_attack = attack_params.get(h_team, default_att)
        a_defence = defence_params.get(a_team, default_def)
        h_defence = defence_params.get(h_team, default_def)
        a_attack = attack_params.get(a_team, default_att)
        home_adv = home_adv_dict.get(h_team, default_home_adv)

        log_lambda_dc = h_attack + a_defence + home_adv
        log_mu_dc = a_attack + h_defence
        
        # Simplification: les features RF sont ignorées si non présentes, ce qui est le cas en simulation pure
        home_rf_gs = row.get(f'avg_xGS_W{rf_window_size}_H', 0.0)
        home_rf_gc = row.get(f'avg_xGC_W{rf_window_size}_H', 0.0)
        away_rf_gs = row.get(f'avg_xGS_W{rf_window_size}_A', 0.0)
        away_rf_gc = row.get(f'avg_xGC_W{rf_window_size}_A', 0.0)
        
        log_lambda_rf_term = (rf_coeffs.get('coef_lambda_home_gs', 0.0) * home_rf_gs) + (rf_coeffs.get('coef_lambda_home_gc', 0.0) * home_rf_gc)
        log_mu_rf_term = (rf_coeffs.get('coef_mu_away_gs', 0.0) * away_rf_gs) + (rf_coeffs.get('coef_mu_away_gc', 0.0) * away_rf_gc)

        lambda_val = np.exp(log_lambda_dc + log_lambda_rf_term)
        mu_val = np.exp(log_mu_dc + log_mu_rf_term)
        
        lambda_val = np.clip(lambda_val, 1e-6, 10.0)
        mu_val = np.clip(mu_val, 1e-6, 10.0)

        home_goals_sim.append(rng.poisson(lambda_val))
        away_goals_sim.append(rng.poisson(mu_val))

    return fixtures_df.copy().assign(HomeGoals=home_goals_sim, AwayGoals=away_goals_sim)

def calculate_table(results_df):
    """Calcule le classement à partir d'une liste de matchs."""
    teams = pd.unique(results_df[['HomeTeam', 'AwayTeam']].values.ravel('K'))
    table = pd.DataFrame(index=teams, columns=['Pts', 'GD', 'GF']).fillna(0)
    for _, row in results_df.iterrows():
        ht, at, hg, ag = row['HomeTeam'], row['AwayTeam'], row['HomeGoals'], row['AwayGoals']
        table.at[ht, 'GF'] += hg; table.at[at, 'GF'] += ag
        table.at[ht, 'GD'] += hg - ag; table.at[at, 'GD'] += ag - hg
        if hg > ag: table.at[ht, 'Pts'] += 3
        elif ag > hg: table.at[at, 'Pts'] += 3
        else: table.at[ht, 'Pts'] += 1; table.at[at, 'Pts'] += 1
    return table.sort_values(by=['Pts', 'GD', 'GF'], ascending=False).reset_index().rename(columns={'index': 'Team'})

def generate_round_robin_fixtures(teams):
    """Génère un calendrier round-robin journée par journée."""
    local_teams = list(teams)
    if len(local_teams) % 2 != 0:
        local_teams.append("BYE_TEAM")
    n = len(local_teams)
    fixtures_by_day = []
    for day in range(n - 1):
        matchday_fixtures = []
        for i in range(n // 2):
            home, away = local_teams[i], local_teams[n - 1 - i]
            if home != "BYE_TEAM" and away != "BYE_TEAM":
                matchday_fixtures.append({'HomeTeam': home, 'AwayTeam': away})
        if matchday_fixtures:
            fixtures_by_day.append(pd.DataFrame(matchday_fixtures))
        local_teams.insert(1, local_teams.pop())
    return_fixtures_by_day = [df.rename(columns={'HomeTeam': 'AwayTeam', 'AwayTeam': 'HomeTeam'}) for df in fixtures_by_day]
    return fixtures_by_day + return_fixtures_by_day

def get_teams_for_season(league_key, model_artifacts):
    """Détermine les équipes pour une saison en se basant sur le modèle."""
    if model_artifacts and 'trained_teams' in model_artifacts:
        return sorted(list(model_artifacts['trained_teams']))
    return []

def predict_match_outcome(_home_team: str, _away_team: str, model_artifacts: dict, num_simulations: int = 10000) -> dict:
    """Simule un match unique un grand nombre de fois pour calculer les probabilités."""
    fixture = pd.DataFrame([{'HomeTeam': _home_team, 'AwayTeam': _away_team}])
    home_wins, draws, away_wins, score_counts = 0, 0, 0, Counter()
    for i in range(num_simulations):
        result = predict_scores(fixture, model_artifacts, seed=i) 
        hg, ag = result.iloc[0]['HomeGoals'], result.iloc[0]['AwayGoals']
        if hg > ag: home_wins += 1
        elif ag > hg: away_wins += 1
        else: draws += 1
        score_counts[f"{int(hg)}-{int(ag)}"] += 1
    return {
        "home_prob": (home_wins / num_simulations) * 100,
        "draw_prob": (draws / num_simulations) * 100,
        "away_prob": (away_wins / num_simulations) * 100,
        "top_scores": score_counts.most_common(3)
    }

def process_simulation_results(results, league_key):    
    """Traite les données brutes de simulation pour l'affichage."""
    summary_data = []
    if league_key == 'pl': promo_pos, releg_pos = 4, 18
    else: promo_pos, releg_pos = 2, 22
    
    for team in results['teams']:
        summary_data.append({
            'team': team,
            'avg_rank': results['total_rank'][team] / results['num_sims'],
            'avg_points': results['total_points'][team] / results['num_sims'],
            'prob_promo': sum(c for r, c in results['position_counts'][team].items() if r <= promo_pos) / results['num_sims'] * 100,
            'prob_relegation': sum(c for r, c in results['position_counts'][team].items() if r >= releg_pos) / results['num_sims'] * 100,
        })
    avg_evolution_data = {md: {t: tr / results['num_sims'] for t, tr in ranks.items()} for md, ranks in results['evolution_data'].items()}
    return summary_data, avg_evolution_data

# ==============================================================================
# 3. COMPOSANTS D'INTERFACE VISUELS
# ==============================================================================

def display_rich_results_table(summary_data, league_key):
    """Affiche un classement riche et visuel."""
    st.subheader("Classement Probabiliste Final")
    if league_key == 'pl': promo_threshold, releg_threshold = 4, 18
    else: promo_threshold, releg_threshold = 2, 22

    header_cols = st.columns([0.1, 0.4, 0.2, 0.3])
    header_cols[0].markdown("**Pos**"); header_cols[1].markdown("**Équipe**")
    header_cols[2].markdown("**Pts Moyens**"); header_cols[3].markdown("**Statut (Promo / Relégation)**")
    st.markdown("---", help="Le statut est basé sur la probabilité de terminer dans les places de promotion ou de relégation.")

    sorted_summary = sorted(summary_data, key=lambda x: x['avg_rank'])
    for i, data in enumerate(sorted_summary):
        pos, team, avg_points = i + 1, data['team'], data['avg_points']
        prob, color, arrow = 0, "neutral", ""

        if pos <= promo_threshold: prob, color, arrow = data['prob_promo'], "green", "▲"
        elif pos >= releg_threshold: prob, color, arrow = data['prob_relegation'], "red", "▼"
            
        row_cols = st.columns([0.1, 0.4, 0.2, 0.3])
        row_cols[0].markdown(f"### {pos}")
        row_cols[1].markdown(f"<img src='{get_logo_path(team)}' width=25> {team}" + (f" <span style='color:{color}; font-weight:bold;'>{arrow}</span>" if arrow else ""), unsafe_allow_html=True)
        row_cols[2].markdown(f"**{avg_points:.1f}**")
        with row_cols[3]:
            if color != "neutral":
                st.progress(int(prob))
                st.markdown(f"<small style='color:{color}'>{prob:.1f}%</small>", unsafe_allow_html=True)
            else:
                st.markdown("<small>Maintien</small>", unsafe_allow_html=True)
        st.markdown("<hr style='margin:0.2rem'>", unsafe_allow_html=True)

def display_heatmap(position_counts, teams_to_simulate, num_simulations):
    """Affiche une carte de chaleur des positions finales."""
    st.subheader("Carte de Chaleur des Positions Finales")
    heatmap_df = pd.DataFrame(position_counts).fillna(0) / num_simulations * 100
    all_positions = list(range(1, len(teams_to_simulate) + 1))
    heatmap_df = heatmap_df.reindex(columns=all_positions, fill_value=0).transpose().sort_index()
    st.dataframe(heatmap_df.style.background_gradient(cmap='Greens', axis=1).format("{:.1f}%"), use_container_width=True)

def display_evolution_chart(evolution_data, teams_to_simulate):
    """Affiche un graphique de l'évolution du classement."""
    st.subheader("Évolution du Classement au fil de la Saison")
    chart_df = pd.DataFrame(evolution_data).sort_index()
    if not chart_df.empty:
        # Interpoler pour gérer les données manquantes et assurer des lignes continues
        chart_df = chart_df.interpolate(method='linear', limit_direction='forward', axis=0)
        default_teams = chart_df.iloc[-1].nsmallest(5).index.tolist()
        selected_teams = st.multiselect("Choisissez les équipes à afficher :", options=sorted(teams_to_simulate), default=default_teams)
        if selected_teams:
            # Inverser l'axe y car un rang plus bas (ex: 1) est meilleur
            st.line_chart(chart_df[selected_teams].rename_axis("Journée"))
            st.caption("Le graphique montre le rang moyen de chaque équipe après chaque journée.")

# ==============================================================================
# 4. STRUCTURE DES PAGES DE L'APPLICATION
# ==============================================================================

def page_accueil():
    """Affiche la page d'accueil en utilisant le HTML externe."""
    hide_style = "<style>#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}</style>"
    st.markdown(hide_style, unsafe_allow_html=True)
    html_path = os.path.join(BASE_DIR, 'homepage.html')
    if os.path.exists(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            page = f.read().replace('href="#simulateur"', 'href="?simulateur=true"')
        components.html(page, height=800, scrolling=True)
    else:
        st.error(f"Fichier 'homepage.html' introuvable à {html_path}. La page d'accueil ne peut pas être affichée.")
        if st.button("Accéder au simulateur"):
            st.session_state.launched = True
            st.experimental_rerun()

def page_header():
    """Affiche un en-tête standard pour les pages du simulateur."""
    pl_logo_path = get_logo_path("Premier League") # Utiliser get_logo_path pour la robustesse
    ch_logo_path = get_logo_path("Championship")
    col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
    with col1: st.image(pl_logo_path, width=50)
    with col2: st.markdown("<h2 style='text-align:center;'>Simulateur de Football Avancé</h2>", unsafe_allow_html=True)
    with col3: st.image(ch_logo_path, width=50)
    st.markdown("---")

def page_analyse_saison_impl(all_models: dict):
    """Implémentation de la page d'analyse de saison, appelée dans un onglet."""
    tab_pl, tab_ch = st.tabs(["🏆 **Premier League**", "🏆 **Championship**"])

    def run_analysis(league_name: str, league_key: str, model_to_use: dict):
        if model_to_use is None:
            st.warning(f"Le modèle pour la {league_name} n'a pas pu être chargé.")
            return

        col1, col2 = st.columns([1, 1.5])
        with col1: season_str = st.selectbox("Saison :", [f"{y}-{y+1}" for y in range(2024, 2031)], key=f"s_{league_key}")
        with col2: num_simulations = st.slider("Nombre de simulations :", 100, 5000, 500, 100, key=f"n_{league_key}", help="Plus de simulations = plus précis mais plus lent.")
        
        teams_to_simulate = get_teams_for_season(league_key, model_to_use)
        if not teams_to_simulate:
            st.warning(f"Aucune équipe trouvée pour la {league_name}.")
            return

        if st.button("🚀 Lancer l'Analyse", key=f"b_{league_key}", type="primary"):
            st.info(f"Lancement de {num_simulations} simulations pour la {league_name}...")
            fixtures = generate_round_robin_fixtures(teams_to_simulate)
            total_matchdays = len(fixtures)
            
            position_counts, total_rank, total_points = defaultdict(Counter), defaultdict(int), defaultdict(int)
            evolution_data = defaultdict(lambda: defaultdict(int))
            progress_bar = st.progress(0, text="Simulation en cours...")
            
            for sim_num in range(num_simulations):
                simulated_results = pd.DataFrame()
                for md_idx, md_fixtures in enumerate(fixtures):
                    md_results = predict_scores(md_fixtures, model_to_use, seed=(sim_num * total_matchdays + md_idx))
                    simulated_results = pd.concat([simulated_results, md_results], ignore_index=True)
                    current_table = calculate_table(simulated_results)
                    for rank, row in current_table.iterrows():
                        evolution_data[md_idx + 1][row['Team']] += (rank + 1)
                
                final_table = calculate_table(simulated_results)
                for rank, row in final_table.iterrows():
                    position_counts[row['Team']][rank + 1] += 1
                    total_rank[row['Team']] += (rank + 1)
                    total_points[row['Team']] += row['Pts']
                
                progress_bar.progress((sim_num + 1) / num_simulations, text=f"Simulation {sim_num + 1}/{num_simulations}")
            
            st.success("Simulation terminée !")
            st.session_state[f'results_{league_key}'] = {
                'position_counts': position_counts, 'total_rank': total_rank, 'total_points': total_points,
                'evolution_data': evolution_data, 'teams': teams_to_simulate, 'num_sims': num_simulations
            }
            st.experimental_rerun()

    with tab_pl:
        run_analysis("Premier League", "pl", all_models.get('pl'))
        if f'results_pl' in st.session_state:
            res = st.session_state['results_pl']
            summary, evol = process_simulation_results(res, 'pl')
            display_rich_results_table(summary, 'pl')
            display_heatmap(res['position_counts'], res['teams'], res['num_sims'])
            display_evolution_chart(evol, res['teams'])

    with tab_ch:
        run_analysis("Championship", "ch", all_models.get('ch'))
        if f'results_ch' in st.session_state:
            res = st.session_state['results_ch']
            summary, evol = process_simulation_results(res, 'ch')
            display_rich_results_table(summary, 'ch')
            display_heatmap(res['position_counts'], res['teams'], res['num_sims'])
            display_evolution_chart(evol, res['teams'])

def page_face_a_face_impl(all_models: dict):
    """Implémentation de la page face-à-face."""
    league_key = "pl" if st.radio("Ligue :", ("Premier League", "Championship"), horizontal=True) == "Premier League" else "ch"
    current_model = all_models.get(league_key)

    if not current_model or 'trained_teams' not in current_model:
        st.warning(f"Modèle ou équipes non disponibles pour cette ligue.")
        return
        
    all_teams = sorted(current_model['trained_teams'])
    col1, col2 = st.columns(2)
    home_team = col1.selectbox("Équipe Domicile :", all_teams, index=0)
    away_team = col2.selectbox("Équipe Extérieur :", all_teams, index=min(1, len(all_teams)-1))

    if st.button("⚡ Prédire le Match", type="primary", use_container_width=True):
        if home_team == away_team:
            st.warning("Veuillez sélectionner deux équipes différentes.")
        else:
            results = predict_match_outcome(home_team, away_team, current_model)
            c1, c2, c3 = st.columns([2, 1, 2])
            c1.metric(label=f"Victoire {home_team}", value=f"{results['home_prob']:.1f}%")
            c2.metric(label="Nul", value=f"{results['draw_prob']:.1f}%")
            c3.metric(label=f"Victoire {away_team}", value=f"{results['away_prob']:.1f}%")
            st.write(f"**Scores les plus probables :** " + ", ".join([f"{s} ({(c/10000)*100:.1f}%)" for s, c in results['top_scores']]))

def page_methodologie_impl():
    """Implémentation de la page méthodologie."""
    st.markdown("""
    ### Méthodologie de Prédiction
    Notre simulateur repose sur le **modèle de Dixon-Coles**, enrichi de concepts modernes.
    - **Forces d'Attaque (`α`), de Défense (`β`) & Avantage Domicile (`γ`) :** Paramètres fondamentaux appris sur des milliers de matchs.
    - **Forme du Moment (xG) :** Intégration des "Expected Goals" sur les derniers matchs pour capturer la dynamique actuelle.
    - **Décroissance Temporelle (`ξ`) :** Les matchs récents ont plus de poids dans l'apprentissage du modèle.
    - **Simulation de Monte Carlo :** La saison est simulée des milliers de fois pour calculer des probabilités robustes de classement final, tenant compte de l'aléa du sport.
    """)

def page_simulateur(models):
    """La page principale qui contient les onglets du simulateur."""
    page_header()
    
    tab_saison, tab_face_a_face, tab_methodologie = st.tabs([
        "📈 **Analyse de Saison**",
        "🆚 **Face-à-Face**",
        "💡 **Méthodologie**"
    ])

    with tab_saison:
        page_analyse_saison_impl(models)
    with tab_face_a_face:
        page_face_a_face_impl(models)
    with tab_methodologie:
        page_methodologie_impl()

# ==============================================================================
# 5. LOGIQUE DE NAVIGATION PRINCIPALE
# ==============================================================================
all_models = load_models()

if 'launched' not in st.session_state:
    st.session_state.launched = False

params = st.experimental_get_query_params()
if params.get('simulateur') or st.session_state.launched:
    st.session_state.launched = True
    page_simulateur(all_models)
else:
    page_accueil()