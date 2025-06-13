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
    """Crée des rolling features basées sur les Expected Goals (xG). (Version corrigée et stable)"""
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
    home_adv = params[0]
    rho = params[1]
    num_teams = len(teams)
    alphas = params[2:2 + num_teams]
    betas = params[2 + num_teams:2 + 2 * num_teams]
    rf_coefficients = params[2 + 2 * num_teams:]
    
    team_map = {team: i for i, team in enumerate(teams)}
    alpha_map_h = df['HomeTeam'].map(team_map)
    alpha_map_a = df['AwayTeam'].map(team_map)
    beta_map_h = df['HomeTeam'].map(team_map)
    beta_map_a = df['AwayTeam'].map(team_map)
    
    lambda_base = np.exp(alphas[alpha_map_h] + betas[beta_map_a] + home_adv)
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
    
    return -total_log_likelihood

def train_model_for_league(league, csv_path, model_path):
    print(f"--- Entraînement du modèle pour : {league} ---")
    
    # === CORRECTION CRUCIALE POUR LIRE LE FICHIER ===
    df_full = pd.read_csv(csv_path, delimiter=';')

    try:
        df_full['Date'] = pd.to_datetime(df_full['Date'], format="%d/%m/%Y")
    except ValueError:
        df_full['Date'] = pd.to_datetime(df_full['Date'], format="%Y-%m-%d")

    latest_date = df_full['Date'].max()
    cutoff_date = latest_date - pd.DateOffset(years=TRAINING_YEARS)
    df_train = df_full[df_full['Date'] >= cutoff_date].copy()
    df_train = create_xg_rolling_features_for_training(df_train, ROLLING_WINDOW_SIZE_TRAIN)
    teams_in_league_train = sorted(df_train['HomeTeam'].unique())
    num_teams = len(teams_in_league_train)

    initial_home_adv = 0.1
    initial_rho = -0.1
    initial_alphas = np.full(num_teams, 0.0)
    initial_betas = np.full(num_teams, 0.0)
    num_rf_features = 2 
    initial_rf_coefficients = np.full(num_rf_features, 0.01)
    initial_params = np.concatenate(([initial_home_adv, initial_rho], initial_alphas, initial_betas, initial_rf_coefficients))

    home_adv_bounds = (0.0, 1.0)
    rho_bounds = (-0.5, 0.5)
    alphas_bounds = [(-3.0, 3.0)] * num_teams
    betas_bounds = [(-3.0, 3.0)] * num_teams
    rf_coeffs_bounds = [(-1.0, 1.0)] * num_rf_features
    bounds = Bounds([home_adv_bounds[0], rho_bounds[0]] + [b[0] for b in alphas_bounds] + [b[0] for b in betas_bounds] + [b[0] for b in rf_coeffs_bounds],
                    [home_adv_bounds[1], rho_bounds[1]] + [b[1] for b in alphas_bounds] + [b[1] for b in betas_bounds] + [b[1] for b in rf_coeffs_bounds])

    constraint_matrix = np.zeros(len(initial_params))
    constraint_matrix[2:2 + num_teams] = 1.0
    constraints = LinearConstraint(constraint_matrix, lb=0, ub=0)
    
    rf_feature_names_for_opt = {'gs_suffix': f'avg_xGS_W{ROLLING_WINDOW_SIZE_TRAIN}', 'gc_suffix': f'avg_xGC_W{ROLLING_WINDOW_SIZE_TRAIN}'}
    
    opt_result = minimize(
        negative_log_likelihood,
        initial_params,
        args=(df_train, teams_in_league_train, rf_feature_names_for_opt),
        method='L-BFGS-B',
        bounds=bounds,
        constraints=constraints,
        options={'disp': True, 'maxiter': 1000}
    )

    if opt_result.success:
        print("Optimisation réussie.")
        learned_params = opt_result.x
        home_adv_learned = learned_params[0]
        rho_learned = learned_params[1]
        alphas_learned = learned_params[2:2 + num_teams]
        betas_learned = learned_params[2 + num_teams:2 + 2 * num_teams]
        rf_coefficients_learned = learned_params[2 + 2 * num_teams:]

        model_artifacts_to_save = {
            'alphas': dict(zip(teams_in_league_train, alphas_learned)),
            'betas': dict(zip(teams_in_league_train, betas_learned)),
            'home_advantage': home_adv_learned,
            'rho': rho_learned,
            'rf_coefficients': rf_coefficients_learned,
            'rf_window_size': ROLLING_WINDOW_SIZE_TRAIN,
            'trained_teams': teams_in_league_train,
            'feature_names': {'gs_suffix': f'avg_xGS_W{ROLLING_WINDOW_SIZE_TRAIN}', 'gc_suffix': f'avg_xGC_W{ROLLING_WINDOW_SIZE_TRAIN}'}
        }
        joblib.dump(model_artifacts_to_save, model_path)
        print(f"Modèle sauvegardé dans : {model_path}")
    else:
        print("L'optimisation a échoué.")
        print(opt_result.message)

if __name__ == "__main__":
    MODELS_DIR_REL = "models_dixon_coles_rf"
    DATA_DIR_REL = "data"
    if not os.path.exists(MODELS_DIR_REL): os.makedirs(MODELS_DIR_REL)
    leagues_to_train = {"Premier League": "combined_data_pl.csv", "Championship": "combined_data_ch.csv"}
    for league, filename in leagues_to_train.items():
        csv_full_path = os.path.join(DATA_DIR_REL, filename)
        model_full_path = os.path.join(MODELS_DIR_REL, f'model_dc_rf_{league.replace(" ", "_")}.joblib')
        train_model_for_league(league, csv_full_path, model_full_path)