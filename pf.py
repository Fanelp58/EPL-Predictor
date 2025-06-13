# -*- coding: utf-8 -*-
"""
Created on Thu Jun 12 03:24:06 2025

@author: HP
"""
#############################################################################################

###########" AVEC PRISE EN COMPTE DE SUPPRESSION DES APOSTROPHES POUR notm_forest par exemple


##############################################################################################
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
from collections import defaultdict, Counter
from itertools import permutations
import streamlit.components.v1 as components

# ==============================================================================
# 1. CONFIGURATION GLOBALE DE L'APPLICATION
# ==============================================================================
st.set_page_config(
    page_title="Simulateur de Football Avancé",
    layout="wide", # Ceci est essentiel pour utiliser l'espace horizontal disponible
    initial_sidebar_state="expanded"
)

# --- Constantes et Chemins d'Accès ---
# Utilisation de chemins relatifs à partir du répertoire du script actuel
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
MODEL_DIR = os.path.join(BASE_DIR, "C:/Users/HP/Desktop/ISE 2/Semestre 1/Machine Learning 2/Projet/TP 2 Football/FINAL/models_dixon_coles_rf")
DATA_DIR = os.path.join(BASE_DIR, "C:/Users/HP/Desktop/ISE 2/Semestre 1/Machine Learning 2/Projet/TP 2 Football/FINAL/data")
LOGOS_DIR = os.path.join(BASE_DIR, "C:/Users/HP/Desktop/ISE 2/Semestre 1/Machine Learning 2/Projet/TP 2 Football/FINAL/logos") # Dossier pour les logos


# Chemins des modèles PL et CH
PL_MODEL_PATH = os.path.join(MODEL_DIR, "model_dc_rf_reg_Premier_League.joblib")
CH_MODEL_PATH = os.path.join(MODEL_DIR, "model_dc_rf_reg_Championship.joblib")

# ==============================================================================
# 2. FONCTIONS DE SIMULATION ET DE TRAITEMENT (Le "Cerveau")
# ==============================================================================

@st.cache_resource
def load_all_models() -> dict:
    """Charge tous les modèles nécessaires (PL et CH)."""
    models = {}
    
    # Charger le modèle Premier League
    if not os.path.exists(PL_MODEL_PATH):
        st.error(f"Erreur Critique : Le fichier modèle de Premier League est introuvable à l'emplacement attendu : {PL_MODEL_PATH}. L'application ne peut pas fonctionner sans ce fichier. Veuillez exécuter le script d'entraînement pour le générer.")
        models['pl'] = None
    else:
        try:
            models['pl'] = joblib.load(PL_MODEL_PATH)
            #st.success(f"Modèle Premier League chargé depuis : {PL_MODEL_PATH}")
        except Exception as e:
            st.error(f"Une erreur est survenue lors du chargement du modèle Premier League : {e}")
            models['pl'] = None

    # Charger le modèle Championship
    if not os.path.exists(CH_MODEL_PATH):
        st.error(f"Erreur Critique : Le fichier modèle de Championship est introuvable à l'emplacement attendu : {CH_MODEL_PATH}. L'application ne peut pas fonctionner sans ce fichier. Veuillez exécuter le script d'entraînement pour le générer.")
        models['ch'] = None
    else:
        try:
            models['ch'] = joblib.load(CH_MODEL_PATH)
            #st.success(f"Modèle Championship chargé depuis : {CH_MODEL_PATH}")
        except Exception as e:
            st.error(f"Une erreur est survenue lors du chargement du modèle Championship : {e}")
            models['ch'] = None
            
    return models

def get_logo_path(team_name):
    """Retourne le chemin du logo pour une équipe donnée, ou un placeholder."""
    # Convertit le nom de l'équipe en un nom de fichier standard et gère les cas spéciaux
    # Cela suppose que les noms de fichiers des logos sont 'nom_equipe.png' (minuscules, espaces remplacés par des underscores, pas d'apostrophes)
    filename = "{}.png".format(team_name.lower().replace(' ', '_').replace('.', '').replace("'", ""))
    path = os.path.join(LOGOS_DIR, filename)
    if os.path.exists(path):
        return path
    # Retourne un placeholder si le logo n'est pas trouvé
    return f"https://placehold.co/40x40/eee/333?text={team_name[:2].upper()}"

# Ajout de la fonction rho_correction manquante

def rho_correction(x, y, lambda_val, mu_val, rho):
    if x == 0 and y == 0: return 1 - (lambda_val * mu_val * rho)
    if x == 0 and y == 1: return 1 + (lambda_val * rho)
    if x == 1 and y == 0: return 1 + (mu_val * rho)
    if x == 1 and y == 1: return 1 - rho
    return 1.0


def predict_scores(fixtures_df: pd.DataFrame, model_artifacts: dict, seed: int = None) -> pd.DataFrame:
    """
    Prédit les scores pour un ensemble de matchs donnés en utilisant les paramètres du modèle fourni.
    
    Args:
        fixtures_df (pd.DataFrame): DataFrame contenant 'HomeTeam' et 'AwayTeam' pour les matchs.
        model_artifacts (dict): Dictionnaire contenant les paramètres du modèle spécifiques à la ligue.
        seed (int, optional): Graine pour la génération de nombres aléatoires pour la reproductibilité. Par défaut : None.
        
    Returns:
        pd.DataFrame: Une copie du fixtures_df avec les colonnes 'HomeGoals' et 'AwayGoals' ajoutées.
    """
    if fixtures_df.empty or model_artifacts is None:
        return fixtures_df.copy().assign(HomeGoals=[], AwayGoals=[])
    
    attack_params = model_artifacts.get('attack', {})
    defence_params = model_artifacts.get('defence', {})
    home_adv_dict = model_artifacts.get('home_advantages', {})
    
    rf_coeffs = model_artifacts.get('rf_coefficients', {})
    rf_window_size = model_artifacts.get('rf_window_size', 5) 
    
    coef_lambda_home_gs = rf_coeffs.get('coef_lambda_home_gs', 0.0)
    coef_lambda_home_gc = rf_coeffs.get('coef_lambda_home_gc', 0.0)
    coef_mu_away_gs = rf_coeffs.get('coef_mu_away_gs', 0.0)
    coef_mu_away_gc = rf_coeffs.get('coef_mu_away_gc', 0.0)
    
    rho_param = model_artifacts.get('rho', 0.0)

    # Calcul des valeurs par défaut basées sur les paramètres chargés ou des valeurs par défaut sensées
    default_att = np.mean(list(attack_params.values())) if attack_params else 0.5
    default_def = np.mean(list(defence_params.values())) if defence_params else -0.5
    default_home_adv = np.mean(list(home_adv_dict.values())) if home_adv_dict else 0.2

    home_goals_sim, away_goals_sim = [], []
    rng = np.random.default_rng(seed)

    # Noms des colonnes pour les features roulantes
    gs_h_col = f'avg_xGS_W{rf_window_size}_H'
    gc_h_col = f'avg_xGC_W{rf_window_size}_H'
    gs_a_col = f'avg_xGS_W{rf_window_size}_A'
    gc_a_col = f'avg_xGC_W{rf_window_size}_A'

    # Valeurs RF par défaut pour les équipes sans données historiques ou pour la prédiction d'un seul match
    # Celles-ci pourraient être améliorées en utilisant des moyennes de ligue ou une approche plus sophistiquée.
    default_rf_gs = model_artifacts.get('default_rf_gs', 0.0) 
    default_rf_gc = model_artifacts.get('default_rf_gc', 0.0)

    for _, row in fixtures_df.iterrows():
        h_team, a_team = row['HomeTeam'], row['AwayTeam']
        
        h_attack = attack_params.get(h_team, default_att)
        a_defence = defence_params.get(a_team, default_def)
        h_defence = defence_params.get(h_team, default_def)
        a_attack = attack_params.get(a_team, default_att)
        home_adv = home_adv_dict.get(h_team, default_home_adv)

        # Récupération des valeurs des features roulantes. Si non présentes (par exemple, pour de nouveaux matchs en simulation), utilisez les valeurs par défaut.
        # Pour une simulation de saison complète, celles-ci devraient être calculées dynamiquement en fonction des matchs joués.
        home_rf_gs = row.get(gs_h_col, default_rf_gs)
        home_rf_gc = row.get(gc_h_col, default_rf_gc)
        away_rf_gs = row.get(gs_a_col, default_rf_gs)
        away_rf_gc = row.get(gc_a_col, default_rf_gc)
        
        log_lambda_dc = h_attack + a_defence + home_adv
        log_mu_dc = a_attack + h_defence
        
        log_lambda_rf_term = (coef_lambda_home_gs * home_rf_gs) + (coef_lambda_home_gc * home_rf_gc)
        log_mu_rf_term = (coef_mu_away_gs * away_rf_gs) + (coef_mu_away_gc * away_rf_gc)

        lambda_val = np.exp(log_lambda_dc + log_lambda_rf_term)
        mu_val = np.exp(log_mu_dc + log_mu_rf_term)
        
        # S'assurer que les valeurs sont positives et raisonnables pour Poisson
        max_expected_goals = 10.0 
        lambda_val = np.clip(lambda_val, 1e-6, max_expected_goals)
        mu_val = np.clip(mu_val, 1e-6, max_expected_goals)

        # La correction rho_correction attend des scores réels, qui ne sont pas disponibles pendant la simulation.
        # Elle est généralement appliquée au calcul de probabilité *après* avoir simulé les tirages de Poisson,
        # ou intégrée dans une fonction de vraisemblance personnalisée pendant l'entraînement du modèle.
        # Pour une simulation simple, vous pouvez l'omettre ou la gérer différemment.
        # Pour des raisons de simplicité dans cette simulation, nous allons simplement simuler les tirages de Poisson.
        
        home_goals_sim.append(rng.poisson(lambda_val))
        away_goals_sim.append(rng.poisson(mu_val))

    fixtures_copy = fixtures_df.copy()
    return fixtures_copy.assign(HomeGoals=home_goals_sim, AwayGoals=away_goals_sim)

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
        local_teams.append("BYE_TEAM") # Utilisation d'un nom distinct pour le "bye" (équipe en repos)
    
    n = len(local_teams)
    num_matchdays = n - 1 # Chaque équipe joue n-1 matchs dans une moitié de saison
    fixtures_by_day = []

    # Première moitié de la saison (Domicile vs Extérieur)
    for day in range(num_matchdays):
        matchday_fixtures = []
        for i in range(n // 2):
            home, away = local_teams[i], local_teams[n - 1 - i]
            if home != "BYE_TEAM" and away != "BYE_TEAM":
                matchday_fixtures.append({'HomeTeam': home, 'AwayTeam': away})
        if matchday_fixtures: # N'ajouter que s'il y a des matchs réels
            fixtures_by_day.append(pd.DataFrame(matchday_fixtures))
        
        # Faire pivoter les équipes : garder la première équipe fixe, faire pivoter les autres
        local_teams.insert(1, local_teams.pop())
    
    # Deuxième moitié de la saison (Extérieur vs Domicile, inverse de la première moitié)
    return_fixtures_by_day = []
    for df in fixtures_by_day:
        return_fixtures_by_day.append(df.rename(columns={'HomeTeam': 'AwayTeam', 'AwayTeam': 'HomeTeam'}))
        
    return fixtures_by_day + return_fixtures_by_day

@st.cache_data(show_spinner="Détermination des équipes pour la saison...")
def get_teams_for_season(league_key, model_artifacts):
    """
    Détermine les équipes pour une saison donnée en fonction des équipes connues du modèle.
    Pour une vraie simulation, cela devrait inclure une logique de promotion/relégation.
    """
    if model_artifacts and 'trained_teams' in model_artifacts:
        return sorted(list(model_artifacts['trained_teams']))
    
    # Repli sur le codage en dur si le modèle ne contient pas trained_teams ou échoue au chargement
    if league_key == 'pl':
        return ['Arsenal', 'Aston Villa', 'Bournemouth', 'Brentford', 'Brighton', 'Chelsea', 'Crystal Palace', 'Everton', 'Fulham', 'Ipswich', 'Leicester', 'Liverpool', 'Man City', 'Man United', 'Newcastle', "Nott'm Forest", 'Southampton', 'Tottenham', 'West Ham', 'Wolves']
    elif league_key == 'ch':
        return ['Blackburn', 'Bristol City', 'Burnley', 'Cardiff', 'Coventry', 'Derby', 'Hull', 'Leeds', 'Luton', 'Middlesbrough', 'Millwall', 'Norwich', 'Oxford United', 'Plymouth', 'Portsmouth', 'Preston', 'QPR', 'Sheffield United', 'Sheffield Weds', 'Stoke', 'Sunderland', 'Swansea', 'Watford', 'West Brom']
    return []

@st.cache_data(show_spinner="Calcul des probabilités du match...")
def predict_match_outcome(_home_team: str, _away_team: str, model_artifacts: dict, num_simulations: int = 10000) -> dict:
    """
    Simule un match unique un grand nombre de fois en utilisant le modèle fourni.
    
    Args:
        _home_team (str): Nom de l'équipe à domicile.
        _away_team (str): Nom de l'équipe à l'extérieur.
        model_artifacts (dict): Les artefacts du modèle (attack, defence, home_advantages, rho, rf_coefficients, rf_window_size).
        num_simulations (int, optional): Nombre de simulations à effectuer. Par défaut : 10000.
        
    Returns:
        dict: Un dictionnaire contenant les probabilités de victoire à domicile, de match nul, de victoire à l'extérieur,
              et les scores les plus probables.
    """
    fixture = pd.DataFrame([{'HomeTeam': _home_team, 'AwayTeam': _away_team}])
    
    home_wins, draws, away_wins, score_counts = 0, 0, 0, Counter()
    for i in range(num_simulations):
        result = predict_scores(fixture, model_artifacts, seed=i) 
        hg, ag = result.iloc[0]['HomeGoals'], result.iloc[0]['AwayGoals']
        if hg > ag: home_wins += 1
        elif ag > hg: away_wins += 1
        else: draws += 1
        score_counts[f"{hg}-{ag}"] += 1
    return {
        "home_prob": (home_wins / num_simulations) * 100,
        "draw_prob": (draws / num_simulations) * 100,
        "away_prob": (away_wins / num_simulations) * 100,
        "top_scores": score_counts.most_common(3)
    }

# ==============================================================================
# 3. COMPOSANTS D'INTERFACE VISUELS
# ==============================================================================
def display_rich_results_table(summary_data, league_key):
    st.subheader("Classement Probabiliste Final")
    if league_key == 'pl': promo_threshold, releg_threshold = 4, 18
    else: promo_threshold, releg_threshold = 2, 22

    header_cols = st.columns([0.1, 0.4, 0.2, 0.3])
    header_cols[0].markdown("**Pos**")
    header_cols[1].markdown("**Équipe**")
    header_cols[2].markdown("**Pts Moyens**")
    header_cols[3].markdown("**Statut (Promo / Relégation)**")
    st.markdown("---")

    sorted_summary = sorted(summary_data, key=lambda x: x['avg_rank'])
    for i, data in enumerate(sorted_summary):
        pos, team, avg_points = i + 1, data['team'], data['avg_points']
        
        prob = 0
        color = "neutral"
        arrow = ""

        if pos <= promo_threshold: 
            prob = data['prob_promo']
            color = "green"
            arrow = "▲"
        elif pos >= releg_threshold: 
            prob = data['prob_relegation']
            color = "red"
            arrow = "▼"
            
        row_cols = st.columns([0.1, 0.4, 0.2, 0.3])
        row_cols[0].markdown(f"### {pos}")
        
        with row_cols[1]:
            logo_path = get_logo_path(team)
            st.image(logo_path, width=25)
            st.markdown(f"<span>{team}</span>" + (f" <span style='color:{color}; font-weight:bold;'>{arrow}</span>" if arrow else ""), unsafe_allow_html=True)

        row_cols[2].markdown(f"{avg_points:.1f}")
        with row_cols[3]:
            if color != "neutral":
                # S'assurer que prob est entre [0, 100] pour st.progress
                progress_val = int(min(100, max(0, prob))) 
                st.progress(progress_val)
                st.markdown(f"<small style='color:{color}'>{prob:.1f}%</small>", unsafe_allow_html=True)
            else:
                st.markdown("<small>Maintien</small>", unsafe_allow_html=True)

def display_heatmap(position_counts, teams_to_simulate, num_simulations):
    st.subheader("Carte de Chaleur des Positions Finales")
    heatmap_df = pd.DataFrame(position_counts).fillna(0) / num_simulations * 100
    num_teams = len(teams_to_simulate)
    all_positions = list(range(1, num_teams + 1))
    heatmap_df = heatmap_df.reindex(columns=all_positions).fillna(0).transpose().sort_index() # réindexer les colonnes pour s'assurer que toutes les positions sont là
    st.dataframe(heatmap_df.style.background_gradient(cmap='Greens', axis=1).format("{:.1f}%"), use_container_width=True)

def display_evolution_chart(evolution_data, teams_to_simulate):
    st.subheader("Évolution du Classement au fil de la Saison")
    
    # evolution_data est {journée: {équipe: somme_totale_des_rangs}}
    # Convertir en {équipe: {journée: rang_moyen}} pour le graphique linéaire
    chart_data_dict = defaultdict(dict)
    max_matchday = 0
    for matchday, team_ranks_on_day in evolution_data.items():
        max_matchday = max(max_matchday, matchday)
        for team, total_rank in team_ranks_on_day.items():
            chart_data_dict[team][matchday] = total_rank 

    # Remplir les journées manquantes pour les équipes qui n'auraient pas été dans toutes les simulations pour une raison ou une autre
    # ou simplement pour assurer un axe des x cohérent.
    all_matchdays = sorted(list(set(md for team_md_data in chart_data_dict.values() for md in team_md_data.keys())))
    
    # Créer un DataFrame pour le graphique. Les équipes comme colonnes, les journées comme index.
    chart_df_rows = []
    for matchday in all_matchdays:
        row = {'Matchday': matchday}
        for team in teams_to_simulate: # S'assurer que toutes les équipes sont prises en compte
            row[team] = chart_data_dict.get(team, {}).get(matchday, np.nan) # Utiliser NaN pour les données manquantes
        chart_df_rows.append(row)
    
    avg_rank_df = pd.DataFrame(chart_df_rows).set_index('Matchday')
    avg_rank_df.sort_index(inplace=True) # S'assurer que les journées sont triées

    default_teams = avg_rank_df.ffill().nsmallest(5, avg_rank_df.index[-1]).index.tolist() if not avg_rank_df.empty else [] # Prendre les 5 meilleures équipes en fonction de leur dernier rang connu
    selected_teams = st.multiselect("Choisissez les équipes à afficher :", options=sorted(teams_to_simulate), default=default_teams)
    
    if selected_teams and not avg_rank_df.empty:
        # Interpoler les valeurs manquantes pour tracer des lignes continues, ou simplement ffill
        chart_data = avg_rank_df[selected_teams].ffill().bfill() 
        st.line_chart(chart_data)
        st.caption("Le graphique montre le rang moyen de chaque équipe après chaque journée de match.")
    elif selected_teams:
        st.info("Aucune donnée d'évolution disponible pour les équipes sélectionnées.")

# ==============================================================================
# 4. STRUCTURE DES PAGES DE L'APPLICATION
# ==============================================================================

def page_accueil():
    """Affiche la page d'accueil en utilisant du HTML/CSS pour un design personnalisé."""
    # Créer un espace réservé homepage.html s'il n'existe pas
    homepage_html_path = os.path.join(BASE_DIR, "homepage.html")
    if not os.path.exists(homepage_html_path):
        with open(homepage_html_path, "w", encoding="utf-8") as f:
            f.write("""
            <!DOCTYPE html>
            <html>
            <head>
            <style>
            body { font-family: 'Arial', sans-serif; margin: 0; padding: 0; background-color: #f0f2f6; color: #333; }
            .container { width: 80%; margin: 50px auto; background-color: #ffffff; padding: 30px; border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); }
            h1 { color: #0056b3; text-align: center; margin-bottom: 20px; }
            h2 { color: #0056b3; border-bottom: 2px solid #0056b3; padding-bottom: 5px; margin-top: 30px; }
            p { line-height: 1.6; }
            .highlight { background-color: #e0f7fa; padding: 10px; border-left: 5px solid #007bff; margin-top: 15px; }
            .features-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-top: 20px; }
            .feature-item { background-color: #e9ecef; padding: 15px; border-radius: 8px; text-align: center; }
            .feature-item h3 { color: #0056b3; }
            .footer { text-align: center; margin-top: 40px; font-size: 0.9em; color: #666; }
            </style>
            </head>
            <body>
            <div class="container">
                <h1>Bienvenue sur le Simulateur de Football Avancé ⚽</h1>
                <p class="highlight">
                    Découvrez l'avenir du football avec notre outil de simulation de saison et de prédiction de matchs,
                    propulsé par un modèle Dixon-Coles enrichi et des méthodes de Monte Carlo.
                </p>

                <h2>🚀 Caractéristiques Principales</h2>
                <div class="features-grid">
                    <div class="feature-item">
                        <h3>Analyse de Saison Complète</h3>
                        <p>Simulez une saison entière pour obtenir des probabilités de classement, de promotion et de relégation pour chaque équipe.</p>
                    </div>
                    <div class="feature-item">
                        <h3>Prédiction Match Face-à-Face</h3>
                        <p>Obtenez des prédictions détaillées pour n'importe quelle confrontation entre deux équipes, incluant les scores les plus probables.</p>
                    </div>
                    <div class="feature-item">
                        <h3>Méthodologie Transparente</h3>
                        <p>Comprenez les fondements statistiques et algorithmiques de nos prédictions, basées sur le modèle de Dixon-Coles, les xG et la décroissance temporelle.</p>
                    </div>
                </div>

                <h2>💡 Pourquoi nous choisir ?</h2>
                <p>
                    Notre simulateur va au-delà des prédictions basiques. En intégrant des concepts comme les Expected Goals (xG)
                    et la décroissance temporelle, nous capturons non seulement la force intrinsèque des équipes, mais aussi
                    leur forme actuelle et l'importance des matchs récents. La méthode de Monte Carlo assure que nos probabilités
                    sont robustes et tiennent compte de l'incertitude inhérente au sport.
                </p>
                <p>
                    Que vous soyez un passionné de football, un analyste ou simplement curieux, notre simulateur vous offre
                    une perspective unique et approfondie sur les résultats des matchs.
                </p>

                <div class="footer">
                    <p>&copy; 2025 Simulateur de Football Avancé. Tous droits réservés.</p>
                </div>
            </div>
            </body>
            </html>
            """)

    with open(homepage_html_path, "r", encoding="utf-8") as f:
        html_code = f.read()
    components.html(html_code, height=700, scrolling=True) # Hauteur ajustée pour mieux s'adapter au contenu

def page_analyse_saison(all_models: dict):
    st.title("Analyse de Saison")
    st.markdown("Simulez une saison complète pour obtenir les probabilités de classement, de promotion et de relégation pour chaque équipe.")

    tab_pl, tab_ch = st.tabs(["🏆 Premier League", "🏆 Championship"])

    def run_analysis(league_name: str, league_key: str, model_to_use: dict):
        st.header(f"Simulation pour {league_name}")
        if model_to_use is None:
            st.warning(f"Le modèle pour la {league_name} n'a pas pu être chargé. La simulation ne peut pas être lancée.")
            return

        col1, col2 = st.columns([1, 1.5]) 
        with col1:
            season_str = st.selectbox("Saison :", [f"{y}-{y+1}" for y in range(2024, 2031)], key=f"s_{league_key}")
        with col2:
            num_simulations = st.slider("Nombre de simulations :", 100, 5000, 500, 100, key=f"n_{league_key}")

        teams_to_simulate = get_teams_for_season(league_key, model_to_use)
        
        if not teams_to_simulate:
            st.warning(f"Aucune équipe trouvée pour la {league_name}. Assurez-vous que le modèle a été entraîné avec des équipes.")
            return

        fixtures = generate_round_robin_fixtures(teams_to_simulate)
        total_matchdays = len(fixtures)

        if st.button("Lancer l'Analyse", key=f"b_{league_key}", type="primary"):
            st.info(f"Lancement de {num_simulations} simulations pour la saison {season_str} de la {league_name}...")
            
            position_counts = defaultdict(Counter)
            total_rank = defaultdict(int)
            total_points = defaultdict(int)
            evolution_data = defaultdict(lambda: defaultdict(int)) # {journée: {équipe: somme_totale_des_rangs}}

            progress_bar = st.progress(0, text="Progression de la simulation...")
            
            start_time = time.time()

            for sim_num in range(num_simulations):
                simulated_results = pd.DataFrame(columns=['HomeTeam', 'AwayTeam', 'HomeGoals', 'AwayGoals'])
                
                # Dans un scénario réel, vous passeriez les résultats passés à predict_scores pour calculer les RF.
                # Pour ce modèle à paramètres fixes, le fixtures_df ne contient pas les RF des matchs précédents,
                # donc predict_scores utilisera les valeurs par défaut pour les RF comme implémenté.
                # Ceci est une simplification pour la démonstration.
                for matchday_idx, matchday_fixtures_df in enumerate(fixtures):
                    simulated_matchday_results = predict_scores(matchday_fixtures_df, model_to_use, seed=(sim_num * total_matchdays + matchday_idx))
                    simulated_results = pd.concat([simulated_results, simulated_matchday_results], ignore_index=True)
                    
                    # Mettre à jour les données d'évolution après chaque journée de match
                    current_table = calculate_table(simulated_results)
                    for rank, row in current_table.iterrows():
                        team_name = row['Team']
                        evolution_data[matchday_idx + 1][team_name] += (rank + 1) # Stocker la somme des rangs

                final_table = calculate_table(simulated_results)
                for rank, row in final_table.iterrows():
                    team_name = row['Team']
                    position_counts[team_name][rank + 1] += 1
                    total_rank[team_name] += (rank + 1)
                    total_points[team_name] += row['Pts']

                progress_bar.progress((sim_num + 1) / num_simulations, text=f"Progression de la simulation... ({sim_num + 1}/{num_simulations})")
            
            end_time = time.time()
            st.success(f"Simulation terminée en {end_time - start_time:.2f} secondes.")
            
            # Stocker les résultats dans le session state
            st.session_state[f'results_{league_key}'] = {
                'position_counts': position_counts, 
                'total_rank': total_rank, 
                'total_points': total_points,
                'evolution_data': evolution_data, # Ceci contient maintenant la somme des rangs pour chaque journée
                'teams': teams_to_simulate, 
                'num_sims': num_simulations
            }
            st.experimental_rerun() # Re-exécuter pour afficher les résultats

    with tab_pl:
        run_analysis("Premier League", "pl", all_models.get('pl'))
        if 'results_pl' in st.session_state:
            results = st.session_state['results_pl']
            st.markdown("---")
            st.header("Résultats de la Simulation")
            summary_data, avg_evolution_data = process_results(results, 'pl')
            display_rich_results_table(summary_data, 'pl')
            st.markdown("---")
            display_heatmap(results['position_counts'], results['teams'], results['num_sims'])
            st.markdown("---")
            display_evolution_chart(avg_evolution_data, results['teams'])

    with tab_ch:
        run_analysis("Championship", "ch", all_models.get('ch')) # Correction de l'appel redondant
        if 'results_ch' in st.session_state:
            results = st.session_state['results_ch']
            st.markdown("---")
            st.header("Résultats de la Simulation")
            summary_data, avg_evolution_data = process_results(results, 'ch')
            display_rich_results_table(summary_data, 'ch')
            st.markdown("---")
            display_heatmap(results['position_counts'], results['teams'], results['num_sims'])
            st.markdown("---")
            display_evolution_chart(avg_evolution_data, results['teams'])

def process_results(results, league_key):    
    """Factorise le traitement des données de simulation."""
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
    
    # Calcul des données d'évolution moyennes
    avg_evolution_data = {}
    for matchday, team_ranks_on_day in results['evolution_data'].items():
        avg_evolution_data[matchday] = {team: total_rank / results['num_sims'] for team, total_rank in team_ranks_on_day.items()}
    
    return summary_data, avg_evolution_data

def page_face_a_face(all_models: dict):
    st.title("Prédiction de Match : Face-à-Face")
    st.markdown("Sélectionnez deux équipes pour obtenir une prédiction détaillée de leur confrontation.")

    selected_league_key = st.radio(
        "Sélectionnez la ligue :",
        ("Premier League", "Championship"),
        key="face_a_face_league",
        horizontal=True 
    )

    current_model = None
    if selected_league_key == "Premier League":
        current_model = all_models.get('pl')
    else: # Championship
        current_model = all_models.get('ch')

    if current_model is None:
        st.warning(f"Le modèle pour la {selected_league_key} n'a pas pu être chargé. Impossible de prédire les matchs.")
        return

    # S'assurer que 'trained_teams' existe dans les artefacts du modèle
    if 'trained_teams' not in current_model:
        st.error("Les informations sur les équipes entraînées sont manquantes dans le modèle chargé. Impossible de lister les équipes.")
        return
        
    all_teams = sorted(current_model['trained_teams'])

    col1, col2 = st.columns(2)
    with col1:
        # Définir l'index par défaut pour le selectbox afin d'éviter "index out of bounds" si les équipes par défaut ne sont pas dans all_teams
        default_home_index = all_teams.index("Man City") if "Man City" in all_teams else 0
        home_team = st.selectbox("Équipe à Domicile :", all_teams, index=default_home_index, key="home_team_select")
    with col2:
        default_away_index = all_teams.index("Arsenal") if "Arsenal" in all_teams else (min(1, len(all_teams)-1) if len(all_teams) > 1 else 0)
        away_team = st.selectbox("Équipe à l'Extérieur :", all_teams, index=default_away_index, key="away_team_select")

    if st.button("Prédire le Match", type="primary", use_container_width=True):
        if home_team == away_team:
            st.warning("Veuillez sélectionner deux équipes différentes.")
        else:
            results = predict_match_outcome(home_team, away_team, current_model)

            with st.container():
                st.markdown(f"### {home_team} vs {away_team}")
                c1, c2, c3 = st.columns([2,1,2]) 
                with c1:
                    st.image(get_logo_path(home_team), width=60)
                    st.metric(label=f"Victoire {home_team}", value=f"{results['home_prob']:.1f}%")
                with c2:
                    st.markdown("<h3 style='text-align: center; margin-top: 60px;'>NUL</h3>", unsafe_allow_html=True)
                    # Le label pour le match nul n'est pas réellement masqué par label_visibility="hidden" ici, 
                    # mais la valeur est affichée, ce qui est l'intention.
                    st.metric(label=" ", value=f"{results['draw_prob']:.1f}%", label_visibility="hidden") 
                with c3:
                    st.image(get_logo_path(away_team), width=60)
                    st.metric(label=f"Victoire {away_team}", value=f"{results['away_prob']:.1f}%")

            st.markdown("---")
            st.write("**Scores les plus probables :**")
            score_cols = st.columns(len(results['top_scores']))
            for i, (score, count) in enumerate(results['top_scores']):
                with score_cols[i]:
                    st.markdown(f"- **{score}** ({(count / 10000) * 100:.1f}% de chance)")

def page_methodologie():
    st.title("Méthodologie de Prédiction")
    st.markdown("""
    Notre simulateur s'appuie sur une implémentation avancée du **modèle de Dixon-Coles**, une méthode statistique reconnue pour la prédiction des matchs de football, enrichie de plusieurs concepts modernes.

    ---
    ### 1. Le Modèle de Base : Dixon-Coles
    Le principe est d'attribuer à chaque équipe trois paramètres fondamentaux, appris sur des milliers de matchs historiques :
    - **Force d'Attaque (`α`) :** La capacité intrinsèque d'une équipe à marquer des buts.
    - **Force de Défense (`β`) :** La capacité d'une équipe à empêcher l'adversaire de marquer.
    - **Avantage à Domicile (`γ`) :** Un bonus spécifique que reçoit une équipe lorsqu'elle joue devant son public.

    ---
    ### 2. La Forme du Moment : Rolling Features & Expected Goals (xG)
    Une équipe n'a pas la même force toute la saison. Pour capturer la dynamique actuelle, notre modèle intègre la notion de "forme" en analysant les **Expected Goals (xG)**, qui mesurent la qualité des occasions de but.
    - Nous calculons une **moyenne glissante des xG marqués et encaissés** sur les derniers matchs.
    - Ces valeurs sont ajoutées au modèle, permettant d'ajuster les prédictions en fonction de si une équipe sur-performe ou sous-performe récemment.

    ---
    ### 3. L'Importance du Temps : Décroissance Temporelle
    Les matchs joués la semaine dernière sont plus pertinents que ceux joués il y a deux ans. Notre modèle applique un **facteur de décroissance temporelle (`ξ`)**, donnant plus de poids aux résultats récents lors de l'entraînement.

    ---
    ### 4. La Simulation : Méthode de Monte Carlo
    Plutôt que de prédire un unique classement, nous utilisons la **méthode de Monte Carlo**.
    - La saison entière est simulée des milliers de fois (par exemple, 5000 fois).
    - Chaque simulation produit un classement final différent en raison de l'aléa des résultats des matchs.
    - Nous agrégeons ensuite les résultats de toutes ces simulations pour calculer des **probabilités robustes** : les chances pour chaque équipe de finir champion, d'être promue, ou d'être reléguée.
    """)

# ==============================================================================
# 5. LOGIQUE DE NAVIGATION PRINCIPALE
# ==============================================================================

# Chargement de tous les modèles une seule fois au démarrage
all_models = load_all_models()

# Création des onglets pour la navigation horizontale
tab_accueil, tab_saison, tab_face_a_face, tab_methodologie = st.tabs([
    "🏠 Accueil",
    "📈 Analyse de Saison",
    "🆚 Face-à-Face",
    "💡 Méthodologie"
])

# Appel des fonctions de page en fonction de l'onglet sélectionné
with tab_accueil:
    page_accueil()

with tab_saison:
    page_analyse_saison(all_models)

with tab_face_a_face:
    page_face_a_face(all_models)

with tab_methodologie:
    page_methodologie()