import pandas as pd
import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint
from scipy.stats import poisson
import joblib
import os

# Constantes
ROLLING_WINDOW_SIZE_TRAIN = 5
TRAINING_YEARS = 4
XI_DECAY_CONSTANT = 0.0019
# --- NOUVEAU : Constante pour la force de la régularisation L2 ---
# C'est un hyperparamètre à ajuster. Une petite valeur est un bon début.
L2_REGULARIZATION_STRENGTH = 0.001

def rho_correction(x, y, lambda_val, mu_val, rho):
    if x == 0 and y == 0:
        return 1 - (lambda_val * mu_val * rho)
    elif x == 0 and y == 1:
        return 1 + (lambda_val * rho)
    elif x == 1 and y == 0:
        return 1 + (mu_val * rho)
    elif x == 1 and y == 1:
        return 1 - rho
    return 1.0

def create_xg_rolling_features_for_training(df_input: pd.DataFrame, window_size: int = 5) -> pd.DataFrame:
    df_copy = df_input.copy()
    if 'xG_Home' not in df_copy.columns: df_copy['xG_Home'] = 0
    if 'xG_Away' not in df_copy.columns: df_copy['xG_Away'] = 0
    df_home = df_copy.rename(columns={'HomeTeam': 'team', 'AwayTeam': 'opponent', 'xG_Home': 'xGS', 'xG_Away': 'xGC'})
    df_away = df_copy.rename(columns={'AwayTeam': 'team', 'HomeTeam': 'opponent', 'xG_Away': 'xGS', 'xG_Home': 'xGC'})
    df_all_matches = pd.concat([df_home, df_away]).sort_values('Date')
    grouped = df_all_matches.groupby('team')[['xGS', 'xGC']]
    rolling_stats = grouped.transform(lambda x: x.shift(1).rolling(window=window_size, min_periods=1).mean())
    df_all_matches[f'avg_xGS_W{window_size}'] = rolling_stats['xGS']
    df_all_matches[f'avg_xGC_W{window_size}'] = rolling_stats['xGC']
    stats_to_merge = df_all_matches[['Date', 'team', f'avg_xGS_W{window_size}', f'avg_xGC_W{window_size}']]
    df_final = pd.merge(df_input, stats_to_merge, left_on=['Date', 'HomeTeam'], right_on=['Date', 'team'], how='left')
    df_final = df_final.rename(columns={f'avg_xGS_W{window_size}': f'avg_xGS_W{window_size}_H', f'avg_xGC_W{window_size}': f'avg_xGC_W{window_size}_H'}).drop(columns='team')
    df_final = pd.merge(df_final, stats_to_merge, left_on=['Date', 'AwayTeam'], right_on=['Date', 'team'], how='left')
    df_final = df_final.rename(columns={f'avg_xGS_W{window_size}': f'avg_xGS_W{window_size}_A', f'avg_xGC_W{window_size}': f'avg_xGC_W{window_size}_A'}).drop(columns='team')
    return df_final.fillna(0)

def negative_log_likelihood(params, df, teams, rf_feature_names):
    params = np.clip(params, -10, 10)
    num_teams = len(teams)
    alphas = params[0:num_teams]
    betas = params[num_teams:2 * num_teams]
    home_advs = params[2 * num_teams:3 * num_teams]
    rho = params[3 * num_teams]
    rf_coefficients = params[3 * num_teams + 1:]
    
    team_map = {team: i for i, team in enumerate(teams)}
    alpha_map_h = df['HomeTeam'].map(team_map)
    alpha_map_a = df['AwayTeam'].map(team_map)
    beta_map_h = df['HomeTeam'].map(team_map)
    beta_map_a = df['AwayTeam'].map(team_map)
    home_adv_map_h = df['HomeTeam'].map(team_map)

    lambda_base = np.exp(alphas[alpha_map_h] + betas[beta_map_a] + home_advs[home_adv_map_h])
    mu_base = np.exp(alphas[alpha_map_a] + betas[beta_map_h])
    
    lambda_rf_effect = (rf_coefficients[0] * df[rf_feature_names['gs_suffix'] + '_H'] + rf_coefficients[1] * df[rf_feature_names['gc_suffix'] + '_H'])
    mu_rf_effect = (rf_coefficients[0] * df[rf_feature_names['gs_suffix'] + '_A'] + rf_coefficients[1] * df[rf_feature_names['gc_suffix'] + '_A'])
    
    lambda_final = np.exp(np.log(lambda_base) + lambda_rf_effect)
    mu_final = np.exp(np.log(mu_base) + mu_rf_effect)
    
    days_since_match = (df['Date'].max() - df['Date']).dt.days
    xi_decay = np.exp(-XI_DECAY_CONSTANT * days_since_match)
    
    tau_values = np.array([rho_correction(h, a, l, m, rho) for h, a, l, m in zip(df['FTHG'], df['FTAG'], lambda_final, mu_final)])
    tau_values[tau_values <= 0] = 1e-9

    log_likelihood_terms = (np.log(tau_values) + poisson.logpmf(df['FTHG'], lambda_final) + poisson.logpmf(df['FTAG'], mu_final))
    log_likelihood_terms = np.nan_to_num(log_likelihood_terms, nan=-1e6, posinf=-1e6, neginf=-1e6)
    
    total_log_likelihood = np.sum(xi_decay * log_likelihood_terms)
    
    # --- MODIFICATION : Ajout de la pénalité de régularisation L2 ---
    # On pénalise la magnitude des paramètres spécifiques aux équipes (attaque, défense, avantage domicile)
    l2_penalty = L2_REGULARIZATION_STRENGTH * (np.sum(alphas**2) + np.sum(betas**2) + np.sum(home_advs**2))
    
    # On ajoute la pénalité à la fonction de coût que l'on cherche à minimiser
    return -total_log_likelihood + l2_penalty


def train_model_for_league(league, csv_path, model_path):
    print(f"--- Entraînement du modèle pour : {league} ---")
    df_full = pd.read_csv(csv_path, delimiter=',')
    try:
        df_full['Date'] = pd.to_datetime(df_full['Date'], format="%d/%m/%Y")
    except ValueError:
        df_full['Date'] = pd.to_datetime(df_full['Date'], format="%Y-%m-%d")

    latest_date = df_full['Date'].max()
    cutoff_date = latest_date - pd.DateOffset(years=TRAINING_YEARS)
    df_train = df_full[df_full['Date'] >= cutoff_date].copy()
    df_train = create_xg_rolling_features_for_training(df_train, ROLLING_WINDOW_SIZE_TRAIN)
    teams_in_league_train = sorted(
        set(df_train['HomeTeam'].unique()).union(set(df_train['AwayTeam'].unique()))
    )
    num_teams = len(teams_in_league_train)

    initial_alphas = np.full(num_teams, 0.0)
    initial_betas = np.full(num_teams, 0.0)
    initial_home_advs = np.full(num_teams, 0.3)
    initial_rho = -0.1
    initial_rf_coefficients = np.full(2, 0.05)
    
    initial_params = np.concatenate((initial_alphas, initial_betas, initial_home_advs, [initial_rho], initial_rf_coefficients))

    alphas_bounds = [(-5.0, 5.0)] * num_teams
    betas_bounds = [(-5.0, 5.0)] * num_teams
    home_advs_bounds = [(-0.5, 1.5)] * num_teams
    rho_bounds = (-0.9, 0.9)
    rf_coeffs_bounds = [(-2.0, 2.0)] * 2
    
    lower_bounds = [b[0] for b in alphas_bounds] + [b[0] for b in betas_bounds] + [b[0] for b in home_advs_bounds] + [rho_bounds[0]] + [b[0] for b in rf_coeffs_bounds]
    upper_bounds = [b[1] for b in alphas_bounds] + [b[1] for b in betas_bounds] + [b[1] for b in home_advs_bounds] + [rho_bounds[1]] + [b[1] for b in rf_coeffs_bounds]
    bounds = Bounds(lower_bounds, upper_bounds)

    constraint_matrix = np.zeros(len(initial_params))
    constraint_matrix[0:num_teams] = 1.0
    constraints = LinearConstraint(constraint_matrix, lb=0, ub=0)
    
    rf_feature_names_for_opt = {'gs_suffix': f'avg_xGS_W{ROLLING_WINDOW_SIZE_TRAIN}', 'gc_suffix': f'avg_xGC_W{ROLLING_WINDOW_SIZE_TRAIN}'}
    
    opt_result = minimize(
        negative_log_likelihood,
        initial_params,
        args=(df_train, teams_in_league_train, rf_feature_names_for_opt),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'disp': True, 'maxiter': 1000}
    )

    if opt_result.success:
        print("Optimisation réussie.")
        params = opt_result.x
        df_sorted = df_train.sort_values('Date')
        xg_form = {}
        for team in teams_in_league_train:
            h_rows = df_sorted[df_sorted['HomeTeam'] == team][['Date', 'xG_Home', 'xG_Away']].rename(
                columns={'xG_Home': 'xGS', 'xG_Away': 'xGC'}
            )
            a_rows = df_sorted[df_sorted['AwayTeam'] == team][['Date', 'xG_Away', 'xG_Home']].rename(
                columns={'xG_Away': 'xGS', 'xG_Home': 'xGC'}
            )
            recent = pd.concat([h_rows, a_rows]).sort_values('Date').tail(ROLLING_WINDOW_SIZE_TRAIN)
            if not recent.empty:
                xg_form[team] = (float(recent['xGS'].mean()), float(recent['xGC'].mean()))
        model_artifacts = {
            'alphas': dict(zip(teams_in_league_train, params[0:num_teams])),
            'betas': dict(zip(teams_in_league_train, params[num_teams:2 * num_teams])),
            'home_advantage': dict(zip(teams_in_league_train, params[2 * num_teams:3 * num_teams])),
            'rho': params[3 * num_teams],
            'rf_coefficients': params[3 * num_teams + 1:],
            'rf_window_size': ROLLING_WINDOW_SIZE_TRAIN,
            'trained_teams': teams_in_league_train,
            'feature_names': rf_feature_names_for_opt,
            'l2_strength': L2_REGULARIZATION_STRENGTH,
            'xg_form': xg_form,
        }
        joblib.dump(model_artifacts, model_path)
        print(f"Modèle sauvegardé dans : {model_path}")
    else:
        print("L'optimisation a échoué.")
        print(opt_result.message)

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODELS_DIR_REL = os.path.join(BASE_DIR, "models")
    DATA_DIR_REL = os.path.join(BASE_DIR, "data")
    os.makedirs(MODELS_DIR_REL, exist_ok=True)
    leagues_to_train = {"Premier League": "combined_data_pl.csv", "Championship": "combined_data_ch.csv"}
    for league, filename in leagues_to_train.items():
        csv_path = os.path.join(DATA_DIR_REL, filename)
        model_path = os.path.join(MODELS_DIR_REL, f'model_dc_rf_reg_{league.replace(" ", "_")}.joblib')
        train_model_for_league(league, csv_path, model_path)