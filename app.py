# app.py (Version Finale avec Jauges de Progression)
import streamlit as st
import pandas as pd
import joblib
import os
import plotly.graph_objects as go
import simulation_engine as sim
import numpy as np

# Configuration de la page Streamlit
st.set_page_config(layout="wide", page_title="Simulateur Football Anglais")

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
    """Affiche une série de jauges de progression, organisées en colonnes."""
    # Filtrer les équipes qui ont une probabilité non-nulle et les trier
    df_filtered = df[df[prob_col] > 0].sort_values(by=prob_col, ascending=False)
    
    if df_filtered.empty:
        st.info("Aucune variation de résultat observée. Essayez d'augmenter le nombre de simulations.")
        return

    # Définir le nombre de colonnes pour un affichage propre (4 par ligne)
    num_cols = 4 
    cols = st.columns(num_cols)
    
    # Itérer sur les équipes filtrées et afficher une jauge pour chacune dans la bonne colonne
    for i, (team, row) in enumerate(df_filtered.iterrows()):
        prob = row[prob_col]
        with cols[i % num_cols]:
            st.plotly_chart(create_gauge_figure(team, prob, color), use_container_width=True)

@st.cache_data
def load_model(league_name):
    """Charge le modèle le plus récent et approprié pour une ligue donnée."""
    models_dir = "models_dixon_coles_rf"
    # Liste de noms de fichiers par ordre de préférence
    preferred_filenames = [
        f'model_dc_rf_reg_{league_name.replace(" ", "_")}.joblib',
        f'model_dc_rf_BIS_{league_name.replace(" ", "_")}.joblib',
        f'model_dc_rf_{league_name.replace(" ", "_")}.joblib'
    ]
    # Trouve le premier fichier qui existe dans la liste
    model_path_to_load = next((os.path.join(models_dir, fn) for fn in preferred_filenames if os.path.exists(os.path.join(models_dir, fn))), None)
    
    if model_path_to_load is None:
        st.error(f"Modèle introuvable pour {league_name}. Exécutez le script d'entraînement.")
        return None
        
    st.info(f"Chargement du modèle : {os.path.basename(model_path_to_load)}")
    return joblib.load(model_path_to_load)

@st.cache_data
def get_full_simulation(start_season_str, mc_simulations):
    """Exécute et met en cache la simulation complète de 2024 à 2030."""
    pl_model_base, ch_model_base = load_model("Premier League"), load_model("Championship")
    if not pl_model_base or not ch_model_base: 
        return {}

    all_seasons_data = {}
    start_year = int(start_season_str.split('-')[0])
    current_pl_model, current_ch_model = pl_model_base, ch_model_base

    for year in range(start_year, 2030):
        season_str = f"{year}-{year+1}"
        
        current_pl_teams = current_pl_model['trained_teams']
        current_ch_teams = current_ch_model['trained_teams']
        
        pl_schedule = sim.generate_generic_schedule(current_pl_teams)
        ch_schedule = sim.generate_generic_schedule(current_ch_teams)
        
        pl_table, weekly_pl = sim.simulate_season(current_pl_model, pl_schedule, track_weekly_rankings=True)
        ch_table, weekly_ch = sim.simulate_season(current_ch_model, ch_schedule, track_weekly_rankings=True)
        
        new_pl_teams, new_ch_teams, promoted, relegated, playoff_winner = sim.get_next_season_teams(pl_table, ch_table, current_ch_model)
        
        all_seasons_data[season_str] = {
            "pl_table": pl_table, "ch_table": ch_table, "weekly_pl": weekly_pl, "weekly_ch": weekly_ch,
            "mc_pl": sim.run_monte_carlo_simulation(current_pl_model, pl_schedule, num_simulations=mc_simulations),
            "mc_ch": sim.run_monte_carlo_simulation(current_ch_model, ch_schedule, num_simulations=mc_simulations),
            "pl_teams": current_pl_teams, "ch_teams": current_ch_teams,
            "pl_model": current_pl_model, "ch_model": current_ch_model,
            "promoted": promoted, "relegated": relegated, "playoff_winner": playoff_winner
        }
        
        current_pl_model, current_ch_model = sim.adjust_model_params(current_pl_model, current_ch_model, new_pl_teams, new_ch_teams, promoted, relegated)
    
    return all_seasons_data
    
def style_table_text(df, promoted, relegated):
    """Applique une couleur et un style gras au texte du nom de l'équipe dans les tableaux de classement."""
    def apply_style(team_name):
        if team_name in promoted: return 'color: green; font-weight: bold;'
        if team_name in relegated: return 'color: red; font-weight: bold;'
        return ''
    return df.style.applymap(apply_style, subset=['Équipe'])

# --- INTERFACE UTILISATEUR ---

# Barre latérale de navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Aller à", ["Accueil", "Prédiction", "Overview", "Simulation de Monte Carlo", "Comparaison d'Équipes"])

# Curseur pour le nombre de simulations, affiché sur toutes les pages sauf l'accueil
mc_sim_count = 100
if page != "Accueil":
    mc_sim_count = st.sidebar.slider(
        "Nombre de simulations Monte Carlo", 
        min_value=50, max_value=1000, value=200, step=50,
        help="Augmentez ce nombre pour obtenir des probabilités plus précises et nuancées, au prix d'un temps de calcul plus long lors du premier chargement."
    )

# --- Contenu des Pages ---

if page == "Accueil":
    st.title("⚽ Projet de Prédiction de Promotion et Relégation")
    st.markdown("Bienvenue dans l'application de simulation. Ce projet vise à prédire les dynamiques des championnats anglais de Premier League et de Championship pour les saisons **2024 à 2030**.")

    tab1, tab2 = st.tabs(["**Mode d'emploi**", "**Méthodologie**"])
    with tab1:
        st.header("Mode d'emploi")
        st.markdown("""
        - **Prédiction :** Choisissez une saison pour voir les classements finaux simulés pour la PL et le Championship.
        - **Overview :** Analysez la performance d'une équipe spécifique tout au long d'une saison simulée (38 journées en PL, 46 en CH).
        - **Simulation de Monte Carlo :** Évaluez les probabilités de promotion et de relégation pour chaque équipe. Utilisez le curseur dans la barre latérale pour ajuster la précision de la simulation.
        - **Comparaison d'Équipes :** Comparez les forces et faiblesses de deux équipes d'un même championnat et obtenez une prédiction pour un face-à-face.
        """)
    with tab2:
        st.header("Méthodologie")
        st.markdown("""
        Le modèle sous-jacent est une version améliorée du **modèle de Dixon-Coles**, un standard dans la modélisation des matchs de football. Il estime des paramètres de **force d'attaque**, de **force de défense** et un **avantage à domicile** pour chaque équipe.

        Pour prédire les saisons futures, le modèle utilise une approche itérative :
        1.  Une saison est simulée match par match.
        2.  Les équipes promues et reléguées sont identifiées.
        3.  Leurs paramètres sont **ajustés** pour refléter leur changement de division, créant un "juste équilibre" réaliste.
        4.  Le processus est répété pour la saison suivante.
        """)

else:
    # Exécuter la simulation une seule fois et mettre les résultats en cache
    all_seasons_results = get_full_simulation("2024-2025", mc_sim_count)
    if not all_seasons_results: 
        st.stop() # Arrête l'exécution si les modèles n'ont pas pu être chargés
    
    # --- Page de Prédiction des Classements ---
    if page == "Prédiction":
        st.header("Prédiction des Classements Finaux")
        season_choice = st.selectbox("Choisissez une saison", list(all_seasons_results.keys()))
        if season_choice:
            data = all_seasons_results[season_choice]
            col1, col2 = st.columns(2)
            with col1:
                st.subheader(f"Premier League {season_choice}")
                relegated_teams_pl = data['pl_table'].tail(3)['Équipe'].tolist()
                st.dataframe(style_table_text(data['pl_table'], [], relegated_teams_pl))
            with col2:
                st.subheader(f"Championship {season_choice}")
                promoted_teams_ch = data['ch_table'].head(2)['Équipe'].tolist() + [data['playoff_winner']]
                st.dataframe(style_table_text(data['ch_table'], promoted_teams_ch, []))
                st.success(f"🏆 **Promotion via barrages :** {data['playoff_winner']}")

    # --- Page d'Analyse de Saison par Équipe ---
    elif page == "Overview":
        st.header("Analyse de la Saison d'une Équipe")
        season_choice = st.selectbox("Choisissez une saison", list(all_seasons_results.keys()))
        if season_choice:
            data = all_seasons_results[season_choice]
            league_choice = st.selectbox("Choisissez un championnat", ["Premier League", "Championship"])
            
            if league_choice == "Premier League":
                teams, weekly_data, total_journees = data['pl_teams'], data['weekly_pl'], 38
            else:
                teams, weekly_data, total_journees = data['ch_teams'], data['weekly_ch'], 46
                
            team_choice = st.selectbox("Choisissez une équipe", sorted(teams))
            
            if team_choice:
                if weekly_data is not None and not weekly_data.empty:
                    team_evolution = weekly_data[weekly_data['Équipe'] == team_choice]
                    fig = go.Figure(go.Scatter(x=team_evolution['Journée'], y=team_evolution['Classement'], mode='lines+markers', name='Classement'))
                    fig.update_layout(
                        title_text=f"Évolution du classement de {team_choice}",
                        yaxis_autorange='reversed',
                        xaxis_title='Journée',
                        yaxis_title='Classement',
                        xaxis=dict(range=[1, total_journees]) # Forcer l'axe des x
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else: 
                    st.warning("Données d'évolution non disponibles.")

    # --- Page de Simulation de Monte Carlo avec Jauges ---
    elif page == "Simulation de Monte Carlo":
        st.header(f"Probabilités de Promotion et Relégation (via {mc_sim_count} simulations)")
        season_choice = st.selectbox("Choisissez une saison", list(all_seasons_results.keys()))
        if season_choice:
            data = all_seasons_results[season_choice]
            
            st.subheader(f"Premier League {season_choice} - Probabilités de Relégation")
            display_prob_gauges(data['mc_pl'], 'Relégation', 'crimson') # Couleur rouge pour la relégation

            st.subheader(f"Championship {season_choice} - Probabilités de Promotion")
            display_prob_gauges(data['mc_ch'], 'Promotion', 'forestgreen') # Couleur verte pour la promotion

    # --- Page de Comparaison d'Équipes ---
    elif page == "Comparaison d'Équipes":
        st.header("Face-à-Face des Équipes")
        season_choice = st.selectbox("Choisissez une saison", list(all_seasons_results.keys()))
        if season_choice:
            data = all_seasons_results[season_choice]
            league_choice = st.selectbox("Choisissez un championnat", ["Premier League", "Championship"])
            model, teams = (data['pl_model'], data['pl_teams']) if league_choice == "Premier League" else (data['ch_model'], data['ch_teams'])
            
            col1, col2 = st.columns(2)
            with col1: home_team = st.selectbox("Équipe à Domicile", sorted(teams), index=0)
            with col2: away_team = st.selectbox("Équipe à l'Extérieur", sorted(teams), index=1)
            
            if home_team and away_team and home_team != away_team:
                params_df = pd.DataFrame({
                    'Paramètre': ['Attaque (alpha)', 'Défense (beta)', 'Avantage Domicile'],
                    home_team: [model['alphas'][home_team], model['betas'][home_team], model['home_advantage'][home_team]],
                    away_team: [model['alphas'][away_team], model['betas'][away_team], np.nan]
                }).set_index('Paramètre')
                st.subheader("Comparaison des Paramètres")
                st.dataframe(params_df.style.format("{:.3f}", na_rep="N/A"))

                st.subheader("Prédiction du Match")
                winner, score = sim.predict_most_likely_outcome(model, home_team, away_team)
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.metric(label="🏆 Vainqueur Probable", value=winner)
                with col2:
                    st.metric(label="⚽ Score le plus Probable", value=f"{home_team} {score} {away_team}")