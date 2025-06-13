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
from streamlit.components.v1 import html as components_html
import time
from collections import defaultdict, Counter
from itertools import permutations
import streamlit.components.v1 as components
from scipy.stats import poisson
# Gestion sécurisée de Plotly
try:
    import plotly.graph_objects as go
except ImportError:
    go = None
import copy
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
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
LOGOS_DIR = os.path.join(BASE_DIR, "logos") # Dossier pour les logos


# Chemins des modèles PL et CH
PL_MODEL_PATH = os.path.join(MODEL_DIR, "model_dc_rf_reg_Premier_League.joblib")
CH_MODEL_PATH = os.path.join(MODEL_DIR, "model_dc_rf_reg_Championship.joblib")

# ==============================================================================
# 2. FONCTIONS DE SIMULATION ET DE TRAITEMENT (Le "Cerveau")
# ==============================================================================
default_home_advantage= 0.01
default_attack = -0.8
default_defence = -0.8
@st.cache_resource
def load_model(league_name):
    """Charge le modèle le plus récent et approprié pour une ligue donnée."""
    
    # Liste de noms de fichiers par ordre de préférence
    preferred_filenames = [
        f'model_dc_rf_reg_{league_name.replace(" ", "_")}.joblib',
        f'model_dc_rf_BIS_{league_name.replace(" ", "_")}.joblib',
        f'model_dc_rf_{league_name.replace(" ", "_")}.joblib'
    ]
    # Trouve le premier fichier qui existe dans la liste
    model_path_to_load = next((os.path.join(MODEL_DIR, fn) for fn in preferred_filenames if os.path.exists(os.path.join(MODEL_DIR, fn))), None)
    
    if model_path_to_load is None:
        st.error(f"Modèle introuvable pour {league_name}. Exécutez le script d'entraînement.")
        return None
        
    return joblib.load(model_path_to_load)

# Modifiez la fonction get_logo_path comme suit :
def get_logo_path(team_name):
    """
    Retourne l'URL du logo pour une équipe donnée.
    Si l'URL n'est pas trouvée dans le dictionnaire, un placeholder est retourné.
    """
    # Dictionnaire des URLs de logos. Ajoutez-y toutes vos équipes !
    # Pour trouver des URLs, vous pouvez chercher "Nom_Equipe logo PNG" sur Google Images,
    # puis faire un clic droit sur l'image et "Copier l'adresse de l'image".
    team_logos = {
        "Arsenal": "https://logotyp.us/file/blackburn-rovers.svg",
        "Aston Villa": "https://logotyp.us/file/aston-villa.svg",
        "Bournemouth": "https://logotyp.us/file/afc-bournemouth.svg",
        "Brentford": "https://logotyp.us/file/brentford.svg",
        "Brighton": "https://logotyp.us/file/brighton-hove-albion.svg",
        "Chelsea": "https://logotyp.us/file/chelsea.svg",
        "Crystal Palace": "https://logotyp.us/file/crystal-palace.svg",
        "Everton": "https://logotyp.us/file/everton.svg",
        "Fulham": "https://logotyp.us/file/fulham.svg",
        "Ipswich": "https://logotyp.us/file/ipswich-town.svg",
        "Leicester": "https://logotyp.us/file/leicester-city.svg",
        "Liverpool": "https://logotyp.us/file/liverpool.svg",
        "Man City": "https://logotyp.us/file/manchester-city.svg",
        "Man United": "https://logotyp.us/file/manchester-united.svg",
        "Newcastle": "https://logotyp.us/file/newcastle-united.svg",
        "Nott'm Forest": "https://logotyp.us/file/nottingham-forest.svg", # Correction pour l'apostrophe
        "Southampton": "https://logotyp.us/file/southampton.svg",
        "Tottenham": "https://logotyp.us/file/tottenham-hotspur.svg",
        "West Ham": "https://logotyp.us/file/west-ham-united.svg",
        "Wolves": "https://logotyp.us/file/wolverhampton-wanderers.svg",
        
        # Équipes de Championship (Exemples - Vous devrez compléter cette liste !)
        "Bolton" : "https://logotyp.us/file/bolton-wanderers.svg",
        "Birmingham" : "https://logotyp.us/file/birmingham-city.svg",
        "Blackburn": "https://logotyp.us/file/blackburn-rovers.svg",
        "Blackpool": "https://logotyp.us/file/blackpool.svg",
        "Bristol City": "https://logotyp.us/file/bristol-city.svg",
        "Burnley": "https://logotyp.us/file/burnley.svg",
        "Burton" : "https://logotyp.us/file/burton-albion.svg",
        "Cardiff": "https://logotyp.us/file/cardiff-city.svg",
        "Charlton"  : "https://logotyp.us/file/charlton-athletic.svg",
        "Coventry": "https://logotyp.us/file/coventry-city.svg",
        "Derby": "https://logotyp.us/file/derby-county.svg",
        "Doncaster" : "https://logotyp.us/file/doncaster-rovers.svg",
        "Huddersfield" : "https://logotyp.us/file/huddersfield-town.svg",
        "Hull": "https://logotyp.us/file/hull-city.svg",
        "Leeds": "https://logotyp.us/file/leeds-united.svg",
        "Luton": "https://logotyp.us/file/luton-town.svg",
        "Middlesbrough": "https://logotyp.us/file/middlesbrough.svg",
        "Millwall": "https://upload.wikimedia.org/wikipedia/en/9/98/Millwall_FC_crest.svg",
        "Norwich": "https://logotyp.us/file/norwich-city.svg",
        "Oxford": "https://logotyp.us/file/oxford-united.svg",
        "Peterboro" : "https://logotyp.us/file/peterborough-united.svg" ,
        "Plymouth": "https://logotyp.us/file/plymouth-argyle.svg",
        "Portsmouth": "https://logotyp.us/file/portsmouth.svg",
        "Preston": "https://logotyp.us/file/preston_north_end.svg",
        "QPR": "https://logotyp.us/file/queens-parkrangers.svg",
        "Reading" : "https://logotyp.us/file/reading.svg",
        "Sheffield United": "https://logotyp.us/file/sheffield-united.svg",
        "Sheffield Weds": "https://logotyp.us/file/sheffield-wednesday.svg",
        "Stoke": "https://logotyp.us/file/stoke-city.svg",
        "Sunderland": "https://logotyp.us/file/sunderland.svg",
        "Swansea": "https://logotyp.us/file/swansea-city.svg",
        "Watford": "https://logotyp.us/file/watford.svg",
        "West Brom": "https://logotyp.us/file/west-bromwichalbion.svg",
        "Wycombe" : "https://logotyp.us/file/wycombe-wanderers.svg",
        "Wigan" : "https://logotyp.us/file/wigan-athletic.svg",
        "Scunthorpe" : "https://logotyp.us/file/scunthorpe-united.svg",
        "Rotherham" : "https://logotyp.us/file/rotherham-united.svg"
    
    }
    
    # Retourne l'URL du logo si trouvé, sinon un placeholder générique
    return team_logos.get(team_name, f"https://placehold.co/40x40/eee/333?text={team_name[:2].upper()}")


# Ajout de la fonction rho_correction manquante

def rho_correction(x, y, lambda_val, mu_val, rho):
    if x == 0 and y == 0: return 1 - (lambda_val * mu_val * rho)
    if x == 0 and y == 1: return 1 + (lambda_val * rho)
    if x == 1 and y == 0: return 1 + (mu_val * rho)
    if x == 1 and y == 1: return 1 - rho
    return 1.0


def _get_match_params(model, home_team, away_team, home_adv_override=None):
    alphas, betas = model['alphas'], model['betas']
    home_advantages = model['home_advantage']
    home_adv = home_adv_override if home_adv_override is not None else home_advantages[home_team]
    lambda_val = np.exp(alphas[home_team] + betas[away_team] + home_adv)
    mu_val = np.exp(alphas[away_team] + betas[home_team])
    return lambda_val, mu_val, model['rho']

def simulate_match_score(model, home_team, away_team, home_adv_override=None):
    lambda_val, mu_val, _ = _get_match_params(model, home_team, away_team, home_adv_override)
    home_goals = np.random.poisson(lambda_val)
    away_goals = np.random.poisson(mu_val)
    return home_goals, away_goals

def predict_most_likely_outcome(model, home_team, away_team):
    lambda_val, mu_val, rho = _get_match_params(model, home_team, away_team)
    max_goals = 8
    score_matrix = np.zeros((max_goals, max_goals))
    for h_goals in range(max_goals):
        for a_goals in range(max_goals):
            prob_score = (rho_correction(h_goals, a_goals, lambda_val, mu_val, rho) *
                          poisson.pmf(h_goals, lambda_val) *
                          poisson.pmf(a_goals, mu_val))
            score_matrix[h_goals, a_goals] = prob_score
    score_idx = np.unravel_index(score_matrix.argmax(), score_matrix.shape)
    home_score, away_score = score_idx[0], score_idx[1]
    if home_score > away_score: winner = home_team
    elif away_score > home_score: winner = away_team
    else: winner = "Match Nul"
    score_str = f"{home_score} - {away_score}"
    return winner, score_str

def generate_generic_schedule(teams):
    schedule = []
    # Assurer que 'teams' est une liste unique pour éviter les doublons
    unique_teams = sorted(list(set(teams)))
    for home_team in unique_teams:
        for away_team in unique_teams:
            if home_team != away_team:
                schedule.append({'HomeTeam': home_team, 'AwayTeam': away_team})
    return pd.DataFrame(schedule)

def simulate_playoffs(model, teams_in_order):
    if len(teams_in_order) < 6: return teams_in_order[2] if len(teams_in_order) > 2 else "N/A"
    t3, t4, t5, t6 = teams_in_order[2], teams_in_order[3], teams_in_order[4], teams_in_order[5]
    sf1_winner, _ = predict_most_likely_outcome(model, t3, t6)
    if sf1_winner == "Match Nul": sf1_winner = t3
    sf2_winner, _ = predict_most_likely_outcome(model, t4, t5)
    if sf2_winner == "Match Nul": sf2_winner = t4
    final_winner, _ = predict_most_likely_outcome(model, sf1_winner, sf2_winner)
    if final_winner == "Match Nul":
        final_winner = sf1_winner if teams_in_order.index(sf1_winner) < teams_in_order.index(sf2_winner) else sf2_winner
    return final_winner

def simulate_season(model, schedule, track_weekly_rankings=False):
    teams_list = pd.concat([schedule['HomeTeam'], schedule['AwayTeam']]).unique()
    points = {team: 0 for team in teams_list}
    goal_difference = {team: 0 for team in teams_list}
    weekly_rankings_history = []
    num_teams = len(teams_list)
    matches_per_day = num_teams // 2
    shuffled_schedule = schedule.sample(frac=1).reset_index(drop=True)
    for index, match_row in enumerate(shuffled_schedule.itertuples()):
        home_team, away_team = match_row.HomeTeam, match_row.AwayTeam
        home_goals, away_goals = simulate_match_score(model, home_team, away_team)
        goal_difference[home_team] += home_goals - away_goals
        goal_difference[away_team] += away_goals - home_goals
        if home_goals > away_goals: points[home_team] += 3
        elif home_goals == away_goals: points[home_team] += 1; points[away_team] += 1
        else: points[away_team] += 3
        if track_weekly_rankings and (index + 1) % matches_per_day == 0 and index > 0:
            current_journee = (index + 1) // matches_per_day
            if not any(d['Journée'].iloc[0] == current_journee for d in weekly_rankings_history):
                temp_df = pd.DataFrame({'Équipe': list(points.keys()), 'Points': list(points.values()), 'Diff': list(goal_difference.values())})
                temp_df = temp_df.sort_values(by=['Points', 'Diff'], ascending=False).reset_index(drop=True)
                temp_df['Classement'] = temp_df.index + 1
                temp_df['Journée'] = current_journee
                weekly_rankings_history.append(temp_df)
    final_table = pd.DataFrame({'Équipe': list(points.keys()), 'Pts': list(points.values()), 'GD': list(goal_difference.values())})
    final_table = final_table.sort_values(by=['Pts', 'GD'], ascending=False).reset_index(drop=True)
    return final_table, (pd.concat(weekly_rankings_history) if weekly_rankings_history else pd.DataFrame())

def get_next_season_teams(pl_table, ch_table, ch_model):
    relegated_pl = pl_table.tail(3)['Équipe'].tolist()
    promoted_ch_auto = ch_table.head(2)['Équipe'].tolist()
    playoff_winner = simulate_playoffs(ch_model, ch_table['Équipe'].tolist())
    promoted_ch = promoted_ch_auto + [playoff_winner]
    current_pl_teams_set = set(pl_table['Équipe'])
    current_ch_teams_set = set(ch_table['Équipe'])
    new_pl_teams = sorted(list((current_pl_teams_set - set(relegated_pl)) | set(promoted_ch)))
    new_ch_teams = sorted(list((current_ch_teams_set - set(promoted_ch)) | set(relegated_pl)))
    return new_pl_teams, new_ch_teams, promoted_ch, relegated_pl, playoff_winner


# --- CORRECTION DÉFINITIVE : Reconstruction complète et propre des modèles ---
def adjust_model_params(pl_model, ch_model, new_pl_teams, new_ch_teams, promoted_ch, relegated_pl):
    """
    Construit de NOUVEAUX objets modèles pour la saison suivante en s'assurant
    qu'ils ne contiennent QUE les paramètres des équipes de la nouvelle saison.
    Ceci corrige le bug de l'augmentation du nombre d'équipes.
    """
    # Dictionnaires vierges pour les nouveaux paramètres
    next_pl_alphas, next_pl_betas, next_pl_home_adv = {}, {}, {}
    next_ch_alphas, next_ch_betas, next_ch_home_adv = {}, {}, {}

    # Calculer les moyennes de référence pour l'ajustement
    # On utilise les équipes des modèles de la saison N pour calculer ces moyennes
    pl_teams_for_avg = list(pl_model['alphas'].keys())
    ch_teams_for_avg = list(ch_model['alphas'].keys())
    
    avg_alpha_bottom_pl = np.mean([pl_model['alphas'][t] for t in sorted(pl_teams_for_avg, key=pl_model['alphas'].get)[:5]])
    avg_beta_bottom_pl = np.mean([pl_model['betas'][t] for t in sorted(pl_teams_for_avg, key=pl_model['betas'].get, reverse=True)[:5]])
    avg_alpha_top_ch = np.mean([ch_model['alphas'][t] for t in sorted(ch_teams_for_avg, key=ch_model['alphas'].get, reverse=True)[:5]])
    avg_beta_top_ch = np.mean([ch_model['betas'][t] for t in sorted(ch_teams_for_avg, key=ch_model['betas'].get)[:5]])
    
    # 1. PEUPLER LES PARAMÈTRES POUR LE NOUVEAU MODÈLE PREMIER LEAGUE
    for team in new_pl_teams:
        if team in promoted_ch:  # Équipe promue depuis le Championship
            # On prend ses stats de CH et on les ajuste
            next_pl_alphas[team] = (ch_model['alphas'][team] + avg_alpha_bottom_pl) / 2
            next_pl_betas[team] = (ch_model['betas'][team] + avg_beta_bottom_pl) / 2
            next_pl_home_adv[team] = ch_model['home_advantage'][team]
        else:  # Équipe qui se maintient en PL
            # On prend ses stats de PL
            next_pl_alphas[team] = pl_model['alphas'][team]
            next_pl_betas[team] = pl_model['betas'][team]
            next_pl_home_adv[team] = pl_model['home_advantage'][team]

    # 2. PEUPLER LES PARAMÈTRES POUR LE NOUVEAU MODÈLE CHAMPIONSHIP
    for team in new_ch_teams:
        if team in relegated_pl:  # Équipe reléguée depuis la PL
            # On prend ses stats de PL et on les ajuste
            next_ch_alphas[team] = (pl_model['alphas'][team] + avg_alpha_top_ch) / 2
            next_ch_betas[team] = (pl_model['betas'][team] + avg_beta_top_ch) / 2
            next_ch_home_adv[team] = pl_model['home_advantage'][team]
        else:  # Équipe qui se maintient en CH
            # On prend ses stats de CH
            next_ch_alphas[team] = ch_model['alphas'][team]
            next_ch_betas[team] = ch_model['betas'][team]
            next_ch_home_adv[team] = ch_model['home_advantage'][team]
            
    # 3. CRÉER LES OBJETS MODÈLES "PROPRES" POUR LA SAISON SUIVANTE
    final_pl_model = {
        'alphas': next_pl_alphas,
        'betas': next_pl_betas,
        'home_advantage': next_pl_home_adv,
        'rho': pl_model['rho'],
        'trained_teams': new_pl_teams  # La liste officielle des équipes
    }
    final_ch_model = {
        'alphas': next_ch_alphas,
        'betas': next_ch_betas,
        'home_advantage': next_ch_home_adv,
        'rho': ch_model['rho'],
        'trained_teams': new_ch_teams  # La liste officielle des équipes
    }
    
    return final_pl_model, final_ch_model

def run_monte_carlo_simulation(model, schedule, num_simulations=5):
    teams = pd.concat([schedule['HomeTeam'], schedule['AwayTeam']]).unique()
    team_outcomes = {team: {'promoted': 0, 'relegated': 0} for team in teams}
    is_championship = len(teams) > 20
    for _ in range(num_simulations):
        final_table, _ = simulate_season(model, schedule)
        if is_championship:
            promoted_auto = final_table.head(2)['Équipe'].tolist()
            playoff_winner = simulate_playoffs(model, final_table['Équipe'].tolist())
            for team in promoted_auto + [playoff_winner]:
                if team in team_outcomes: team_outcomes[team]['promoted'] += 1
        else:
            for team in final_table.tail(3)['Équipe'].tolist():
                if team in team_outcomes: team_outcomes[team]['relegated'] += 1
    prob_df = pd.DataFrame.from_dict(team_outcomes, orient='index')
    prob_df['Promotion'] = prob_df['promoted'] / num_simulations
    prob_df['Relégation'] = prob_df['relegated'] / num_simulations
    return prob_df[['Promotion', 'Relégation']]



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
            st.image(logo_path, width=50)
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
    
# --- FONCTIONS UTILITAIRES ---

def create_gauge_figure(team_name, probability, color):
    """Crée une seule figure de jauge Plotly pour afficher la probabilité d'une équipe."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,  # La jauge fonctionne en pourcentage (de 0 à 100)
        number={'suffix': '%', 'font': {'size': 24}},
        title={'text': team_name, 'font': {'size': 20}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(0,0,0,0.05)'},
                {'range': [50, 100], 'color': 'rgba(0,0,0,0.1)'}
            ],
        }
    ))
    fig.update_layout(height=250, margin={'l': 20, 'r': 20, 't': 40, 'b': 20})
    return fig

def display_prob_gauges(df, prob_col, color):
    """
    Affiche une série de barres de progression pour les probabilités,
    organisées en classement descendant, avec logo, nom d'équipe et barre de jauge.
    """
    st.markdown("---") # Séparateur pour la section
    
    # Filtrer les équipes qui ont une probabilité non-nulle et les trier
    df_filtered = df.loc[df[prob_col] > 0].sort_values(by=prob_col, ascending=False).reset_index()
    df_filtered = df_filtered.rename(columns={'index': 'Équipe'}).copy()

    if df_filtered.empty:
        st.info("Aucune probabilité significative à afficher pour le moment. Essayez d'augmenter le nombre de simulations ou les équipes n'ont pas de probabilité dans cette catégorie.")
        return

    # Style CSS pour un alignement précis et contrôle de la taille de la barre
    st.markdown(f"""
        <style>
            .prob-row-container {{
                display: flex;
                align-items: center;
                margin-bottom: 5px;
                padding: 5px 0;
                border-bottom: 1px solid #eee; /* Ligne de séparation légère */
            }}
            .prob-row-container:last-child {{
                border-bottom: none; /* Pas de ligne pour le dernier élément */
            }}
            .prob-logo {{
                width: 30px; /* Taille fixe pour le logo */
                height: 30px;
                flex-shrink: 0; /* Empêche le logo de rétrécir */
                margin-right: 10px;
            }}
            .prob-team-name {{
                font-weight: bold;
                width: 180px; /* Largeur fixe pour le nom de l'équipe pour un bon alignement vertical */
                flex-shrink: 0;
                text-align: left; /* Alignement du texte à gauche */
                margin-right: 15px; /* Espacement après le nom */
            }}
            .prob-bar-wrapper {{
                flex-grow: 1; /* Permet à la barre de prendre l'espace restant */
                max-width: 400px; /* Largeur maximale pour la barre de jauge */
                margin-right: 10px; /* Espacement avant le pourcentage */
            }}
            .prob-percentage {{
                font-weight: bold;
                color: #555;
                width: 60px; /* Largeur fixe pour le pourcentage */
                text-align: right; /* Alignement du pourcentage à droite */
                flex-shrink: 0;
            }}
            /* Styles par défaut de la barre de progression de Streamlit */
            .stProgress > div > div {{
                background-color: #e0e0e0; /* Couleur de fond de la barre (gris clair) */
                height: 12px; /* Hauteur de la barre */
                border-radius: 6px; /* Bords arrondis */
            }}
            /* Styles pour la barre intérieure, ajustés dynamiquement */
            .stProgress.prob-bar-specific-{color} > div > div > div {{
                background-color: var(--{color}-color); /* Couleur spécifique (green/red) */
                border-radius: 6px; /* Bords arrondis */
            }}
        </style>
    """, unsafe_allow_html=True)

    # Définir la couleur de la barre en fonction du paramètre 'color'
    if color == 'red':
        bar_color_class = "red" 
    elif color == 'green':
        bar_color_class = "green" 
    else:
        bar_color_class = "primary"

    # Itérer sur les équipes filtrées et afficher une barre pour chacune
    for i, row in df_filtered.iterrows():
        team = row['Équipe']
        prob = row[prob_col] # Probabilité en tant que fraction (ex: 0.75)
        prob_percent = int(prob * 100) # Convertir en entier pour st.progress (0-100)

        # Utilisation de get_logo_path (assurez-vous que cette fonction est définie dans votre script)
        logo_path = get_logo_path(team)
        
        # Utilisez st.columns pour l'alignement horizontal
        # Ajustez les ratios de colonnes pour qu'ils conviennent le mieux à votre layout
        col_logo, col_name, col_bar_and_percent = st.columns([0.07, 0.25, 0.68]) 

        with col_logo:
            st.image(logo_path, width=30)
        
        with col_name:
            st.markdown(f"<span class='prob-team-name'>{team}</span>", unsafe_allow_html=True)
        
        with col_bar_and_percent:
            # Créer un conteneur flexible pour la barre et le pourcentage à l'intérieur de cette colonne
            st.markdown(f"""
                <div class="prob-bar-wrapper">
                    <style>
                        /* Cette classe cible uniquement la barre de progression actuelle */
                        .stProgress.bar-id-{i} > div > div > div {{
                            background-color: var(--{bar_color_class}-color);
                        }}
                    </style>
                    <div class="stProgress bar-id-{i}">
            """, unsafe_allow_html=True)
            # Appeler st.progress() ici, directement, pour qu'il rende la barre
            # Le texte du pourcentage est maintenant géré par Streamlit lui-même si vous le mettez dans `text`
            st.progress(prob_percent, text=f"{prob_percent:.1f}%")
            st.markdown(f"</div></div>", unsafe_allow_html=True) # Fermer les divs du wrapper

    st.markdown("---")



@st.cache_data
def get_full_simulation(start_season_str, mc_simulations=5):
    """Exécute et met en cache la simulation complète de 2024 à 2030."""
    pl_model_base, ch_model_base = load_model("Premier League"), load_model("Championship")
    if not pl_model_base or not ch_model_base: 
        return {}

    all_seasons_data = {}
    start_year = int(start_season_str.split('-')[0])
    current_pl_model, current_ch_model = pl_model_base, ch_model_base

    for year in range(start_year, 2030):
        season_str = f"{year}-{year+1}"
        
        if year==2024:
            current_pl_teams = [
    "Arsenal",
    "Aston Villa",
    "Bournemouth",
    "Brentford",
    "Brighton",
    "Chelsea",
    "Crystal Palace",
    "Everton",
    "Fulham",
    "Ipswich",
    "Leicester",
    "Liverpool",
    "Man City",
    "Man United",
    "Newcastle",
    "Nott'm Forest",
    "Southampton",
    "Tottenham",
    "West Ham",
    "Wolves"]       
            current_ch_teams = [
    "Blackburn",
    "Bristol City",
    "Burnley",
    "Cardiff",
    "Coventry",
    "Derby",
    "Hull",
    "Leeds",
    "Luton",
    "Middlesbrough",
    "Millwall",
    "Norwich",
    "Oxford",
    "Plymouth",
    "Portsmouth",
    "Preston",
    "QPR",
    "Sheffield United",
    "Sheffield Weds",
    "Stoke",
    "Sunderland",
    "Swansea",
    "Watford",
    "West Brom"]
            temp_pl_model = copy.deepcopy(current_pl_model)
            temp_pl_model['trained_teams'] = current_pl_teams
            temp_ch_model = copy.deepcopy(current_ch_model)
            temp_ch_model['trained_teams'] = current_ch_teams
            current_pl_model = temp_pl_model
            current_ch_model = temp_ch_model
            #print(current_ch_model["trained_teams"])
        else: 
            current_pl_teams = current_pl_model['trained_teams']
            current_ch_teams = current_ch_model['trained_teams']

        pl_schedule = generate_generic_schedule(current_pl_teams)
        ch_schedule = generate_generic_schedule(current_ch_teams)
        for team in current_pl_teams:
            if team not in current_pl_model['home_advantage']:
                print(f"Ajout de '{team}' au dictionnaire home_advantages du modèle Championship.")
                current_pl_model['home_advantage'][team] = default_home_advantage
                current_pl_model['alphas'][team] = default_attack
                current_pl_model['betas'][team] = default_defence
        for team in current_ch_teams:
            if team not in current_ch_model['home_advantage']:
                print(f"Ajout de '{team}' au dictionnaire home_advantages du modèle Championship.")
                current_ch_model['home_advantage'][team] = default_home_advantage
                current_ch_model['alphas'][team] = default_attack
                current_ch_model['betas'][team] = default_defence
        pl_table, weekly_pl = simulate_season(current_pl_model, pl_schedule, track_weekly_rankings=True)
        ch_table, weekly_ch = simulate_season(current_ch_model, ch_schedule, track_weekly_rankings=True)
        
        new_pl_teams, new_ch_teams, promoted, relegated, playoff_winner = get_next_season_teams(pl_table, ch_table, current_ch_model)
        
        all_seasons_data[season_str] = {
            "pl_table": pl_table, "ch_table": ch_table, "weekly_pl": weekly_pl, "weekly_ch": weekly_ch,
            "mc_pl": run_monte_carlo_simulation(current_pl_model, pl_schedule),
            "mc_ch": run_monte_carlo_simulation(current_ch_model, ch_schedule),
            "pl_teams": current_pl_teams, "ch_teams": current_ch_teams,
            "pl_model": current_pl_model, "ch_model": current_ch_model,
            "promoted": promoted, "relegated": relegated, "playoff_winner": playoff_winner
        }
        
        current_pl_model, current_ch_model = adjust_model_params(current_pl_model, current_ch_model, new_pl_teams, new_ch_teams, promoted, relegated)
    
    return all_seasons_data
    
def style_table_text(df, promoted, relegated):
    """Applique une couleur et un style gras au texte du nom de l'équipe dans les tableaux de classement."""
    def apply_style(team_name):
        if team_name in promoted: return 'color: green; font-weight: bold;'
        if team_name in relegated: return 'color: red; font-weight: bold;'
        return ''
    return df.style.applymap(apply_style, subset=['Équipe'])

# ---------------------------------------------------------------------------
# 7bis. page_monte_carlo : ajout du slider
# ---------------------------------------------------------------------------
def page_monte_carlo(results):
    st.header("Monte Carlo")
    # Slider de 1 à 1000 simulations
    mc_count = st.slider("Nombre de simulations MC", 1, 1000, value=st.session_state.get('mc_count', 100), step=1, key='mc_count')
    season = st.selectbox("Saison MC", list(results.keys()), key='mc')
    if not season:
        return
    d = results[season]

    # Progress bar
    progress_text = st.empty()
    progress_bar = st.progress(0)
    pl_probs = {}
    ch_probs = {}
    # lancer MC avec progression
    num_sim = mc_count
    teams_pl = pd.concat([generate_generic_schedule(d['pl_teams'])['HomeTeam'], generate_generic_schedule(d['pl_teams'])['AwayTeam']]).unique() if False else None
    for i in range(num_sim):
        # Update progress
        progress_text.text(f"Simulation Monte Carlo {i+1}/{num_sim}")
        progress_bar.progress((i+1) / num_sim)
    # Après progression, générer les DataFrames réels
    pl_probs = run_monte_carlo_simulation(d['pl_model'], generate_generic_schedule(d['pl_teams']), num_simulations=num_sim)
    ch_probs = run_monte_carlo_simulation(d['ch_model'], generate_generic_schedule(d['ch_teams']), num_simulations=num_sim)
    progress_text.empty()
    progress_bar.empty()

    st.subheader(f"Probabilités après {mc_count} simulations")
    st.subheader("Premier League – Relégation")
    display_prob_gauges(pl_probs, "Relégation", "crimson")
    st.subheader("Championship – Promotion")
    display_prob_gauges(ch_probs, "Promotion", "forestgreen")

# ==============================================================================
# 4. STRUCTURE DES PAGES DE L'APPLICATION
# ==============================================================================

# ----------------------------------------------------------------------------
# 3. PAGE D'ACCUEIL (HTML EXTERNE, SANS ONGLET STREAMLIT)
# ----------------------------------------------------------------------------
def page_accueil():
    st.markdown(
        """
        <style>
            /* Cible le conteneur principal de l'application */
            .main .block-container {
                padding-top: 0rem;
                padding-right: 0rem;
                padding-left: 0rem;
                padding-bottom: 0rem;
            }
            /* Cache le header, le menu et le footer natifs de Streamlit */
            header, #MainMenu, footer {
                visibility: hidden;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

    html_path = os.path.join(BASE_DIR, 'homepage.html')
    if os.path.exists(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Rediriger toutes les ancres vers la page du simulateur
        # Important : On remplace les liens internes par le bon query param
        for anchor in ['#simulateur', '#simulateur-complet', '#classements', '#tendances']:
            content = content.replace(f'href="{anchor}"', 'href="?simulateur=true"')
            
        # --- CORRECTION 2 : Augmenter la hauteur du composant ---
        # On donne une hauteur très grande pour que ce soit le navigateur qui gère le scroll.
        # 3000px est une valeur sûre qui couvre toute la longueur de votre page.
        components_html(content, height=3000, scrolling=True)
        
    else:
        st.error(f"Fichier 'homepage.html' introuvable à {html_path}.")
        if st.button("Lancer le simulateur"):
            st.session_state.launched = True
            st.experimental_rerun()

# ----------------------------------------------------------------------------
# 4. EN-TÊTE À AFFICHER APRÈS L'ACCUEIL
# ----------------------------------------------------------------------------
def page_header():
    """Affiche le titre de l'app et les logos EPL & Championship."""
    pl_logo = os.path.join(LOGOS_DIR, 'EPL.png')
    ch_logo = os.path.join(LOGOS_DIR, 'CH.png')
    col1, col2, col3 = st.columns([0.2, 0.6, 0.1])
    with col1:
        if os.path.exists(pl_logo):
            st.image(pl_logo, width=60)
    with col2:
        st.markdown("<h2 style='text-align:center;'>Simulateur de football avancé</h2>", unsafe_allow_html=True)
    with col3:
        if os.path.exists(ch_logo):
            st.image(ch_logo, width=60)
    st.markdown("---")

# ----------------------------------------------------------------------------
# 5. PAGE 'Analyse de Saison'
# ----------------------------------------------------------------------------

def page_analyse_saison(results):
    st.header("Analyse de saison")
    season = st.selectbox("Saison", list(results.keys()))
    if season:
        data = results[season]
        # Création des DF avec position
        pl = data['pl_table'].copy()
        pl.insert(0,'Position', range(1,len(pl)+1))
        ch = data['ch_table'].copy()
        ch.insert(0,'Position', range(1,len(ch)+1))
        # Boîtes côte à côte
        c1,c2 = st.columns(2)
        rel = pl.tail(3)['Équipe'].tolist()
        pro = ch.head(2)['Équipe'].tolist()
        final = data['playoff_winner']
        with c1:
            st.error("**Relégués en Championship**:\n"+"\n".join(f"- {t}" for t in rel), icon="⚠️")
        with c2:
            st.success("**Promus en Premier League**:\n"+"\n".join([f"- {t}" for t in pro]+[f"- **{final}** : Vainqueur des barrages"]), icon="🏆")
        # Affichage tableaux sans index via to_html
        t1,t2 = st.columns(2)
        with t1:
            st.subheader(f"Premier League {season}")
            st.markdown(pl.to_html(index=False), unsafe_allow_html=True)
        with t2:
            st.subheader(f"Championship {season}")
            st.markdown(ch.to_html(index=False), unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 6. PAGE 'Évolution'
# ----------------------------------------------------------------------------
def page_evolution(results):
    st.header("Évolution par équipe")
    season = st.selectbox("Saison", list(results.keys()), key="ev_season")
    if season:
        data = results[season]
        champ = st.selectbox("Championnat", ["Premier League", "Championship"], key="ev_champ")
        if champ == "Premier League":
            teams, weekly, total = data['pl_teams'], data['weekly_pl'], 38
        else:
            teams, weekly, total = data['ch_teams'], data['weekly_ch'], 46
        team = st.selectbox("Équipe", sorted(teams), key="ev_team")
        if team:
            evo = weekly[weekly['Équipe'] == team]
            if evo is not None and not evo.empty:
                fig = go.Figure(go.Scatter(
                    x=evo['Journée'], y=evo['Classement'],
                    mode='lines+markers'
                ))
                fig.update_layout(
                    title=f"Classement de {team}", yaxis_autorange='reversed',
                    xaxis_title='Journée', yaxis_title='Classement',
                    xaxis=dict(range=[1, total])
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Données d'évolution non disponibles.")

# ----------------------------------------------------------------------------
# 7. PAGE 'Monte-Carlo'
# ----------------------------------------------------------------------------
#def page_monte_carlo(results):
    st.header("Simulation de Monte-Carlo")
    season = st.selectbox("Saison", list(results.keys()), key="mc_season")
    if season:
        data = results[season]
        st.subheader(f"Premier League {season} - Relégation")
        display_prob_gauges(data['mc_pl'], 'Relégation', 'crimson')
        st.subheader(f"Championship {season} - Promotion")
        display_prob_gauges(data['mc_ch'], 'Promotion', 'forestgreen')

# ----------------------------------------------------------------------------
# 8. PAGE 'Face-à-Face'
# ----------------------------------------------------------------------------

def page_face_a_face(results):
    st.header("Face-à-Face des équipes")
    season = st.selectbox("Saison", list(results.keys()), key='ff')
    if not season:
        return
    champ = st.selectbox("Championnat", ['Premier League', 'Championship'], key='ffc')
    data = results[season]
    model, teams = (
        (data['pl_model'], data['pl_teams'])
        if champ == 'Premier League' else
        (data['ch_model'], data['ch_teams'])
    )
    col_home, col_away = st.columns(2)
    with col_home:
        home = st.selectbox("Équipe à domicile", sorted(teams), key='ffh')
    with col_away:
        away = st.selectbox("Équipe à l'extérieur", sorted(teams), key='ffa')
    if home and away and home != away:
        # Construire DataFrame: lignes = équipes, colonnes paramètres
        df = pd.DataFrame({
            'Attaque (α)': [model['alphas'][home], model['alphas'][away]],
            'Défense (β)': [model['betas'][home], model['betas'][away]],
            'Avantage Domicile': [model['home_advantage'][home], model['home_advantage'][away]]
        }, index=[home, away])
        # Style: mettre en vert la valeur la plus élevée de chaque colonne, en rouge la plus faible
        def highlight_extremes(col):
            is_max = col == col.max()
            is_min = col == col.min()
            return ['background-color: lightgreen' if v else 'background-color: salmon' if is_min.iat[i] else ''
                    for i, v in enumerate(is_max)]
        styled = (df.style
                  .format("{:.3f}")
                  .apply(highlight_extremes, axis=0)
                  .set_properties(**{'text-align': 'center'})
                 )
        st.subheader("Paramètres comparés")
        st.dataframe(styled, use_container_width=True)

        # Prédiction du match
        st.subheader("Prédiction du match")
        winner, score = predict_most_likely_outcome(model, home, away)
        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("🏆 Vainqueur probable", winner)
        with m2:
            st.metric("⚽ Score probable", f"{home} {score} {away}")

# ---------------------------------------------------------------------------
# 9. NAVIGATION
# ---------------------------------------------------------------------------

# Center the tabs via CSS
st.markdown(
    """
    <style>
    div[data-testid="stHorizontalBlock"] > div {
        display: flex;
        justify-content: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialisation
if 'launched' not in st.session_state:
    st.session_state.launched = False
params = st.query_params
# Affichage Accueil ou Simulateur
if not st.session_state.launched and 'simulateur' not in params:
    page_accueil()
else:
    st.session_state.launched = True
    res = get_full_simulation('2024-2025', mc_simulations=st.session_state.get('mc_count', 100))
    if not res:
        st.error("Erreur chargement"); st.stop()
    page_header()

    # Bouton de retour à l'accueil
    if st.button("🔙 Retour à l'accueil"):
        st.session_state.launched = False
        st.query_params.clear()
        st.stop()

    # Onglets horizontaux centrés sans onglet Accueil
    tabs = st.tabs([
        "📊 Analyse de saison",
        "📈 Évolution par équipe",
        "🎲 Monte‑Carlo",
        "⚔️ Face‑à‑Face"
    ])

    # Lecture du paramètre 'tab' pour sélectionner l'onglet initial
    current_tab = params.get("tab", ["analyse"])[0]
    tab_index_map = {"analyse": 0, "ev": 1, "mc": 2, "ff": 3}
    selected_index = tab_index_map.get(current_tab, 0)

    # Affichage du contenu en fonction de l'onglet
    for i, tab in enumerate(tabs):
        with tab:
            if i == 0:
                page_analyse_saison(res)
            elif i == 1:
                page_evolution(res)
            elif i == 2:
                page_monte_carlo(res)
            elif i == 3:
                page_face_a_face(res)
