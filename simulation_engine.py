# simulation_engine.py (Version Finale et Robuste)
import pandas as pd
import numpy as np
from scipy.stats import poisson

# ... (les fonctions rho_correction, _get_match_params, simulate_match_score, predict_most_likely_outcome, generate_generic_schedule, simulate_playoffs restent identiques) ...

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

def run_monte_carlo_simulation(model, schedule, num_simulations=50):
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