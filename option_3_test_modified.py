import os
import pandas as pd
import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint
from scipy.stats import poisson
import joblib

# Constants
ROLLING_WINDOW_SIZE_TRAIN = 5        # window size for rolling xG features
TRAINING_YEARS = 4                   # years of data to train on
XI_DECAY_CONSTANT = 0.0019           # time-decay constant


def rho_correction(x, y, lam, mu, rho):
    if x == 0 and y == 0:
        return 1 - (lam * mu * rho)
    elif x == 0 and y == 1:
        return 1 + (lam * rho)
    elif x == 1 and y == 0:
        return 1 + (mu * rho)
    elif x == 1 and y == 1:
        return 1 - rho
    return 1.0


def create_xg_rolling_features_for_training(df, window_size):
    # Prepare data for rolling averages
    home = df[['Date', 'HomeTeam', 'xG_Home', 'xG_Away']].copy()
    away = df[['Date', 'AwayTeam', 'xG_Home', 'xG_Away']].copy()
    home.columns = ['Date', 'Team', 'xGS', 'xGC']
    away.columns = ['Date', 'Team', 'xGS', 'xGC']

    combined = pd.concat([home, away], ignore_index=True)
    combined.sort_values(['Team', 'Date'], inplace=True)

    # Compute rolling means shifted by one match per team
    combined[['avg_xGS', 'avg_xGC']] = (
        combined.groupby('Team')[['xGS', 'xGC']]
                .apply(lambda grp: grp.shift(1).rolling(window=window_size, min_periods=1).mean())
                .reset_index(level=0, drop=True)
    )

    # Merge rolling features back to original df
    # Home team features
    home_feats = (combined[['Date', 'Team', 'avg_xGS', 'avg_xGC']]
                      .rename(columns={'Team': 'HomeTeam',
                                       'avg_xGS': 'home_avg_xGS',
                                       'avg_xGC': 'home_avg_xGC'}))
    # Away team features
    away_feats = (combined[['Date', 'Team', 'avg_xGS', 'avg_xGC']]
                      .rename(columns={'Team': 'AwayTeam',
                                       'avg_xGS': 'away_avg_xGS',
                                       'avg_xGC': 'away_avg_xGC'}))

    # Perform merges
    df = df.merge(home_feats, on=['Date', 'HomeTeam'], how='left')
    df = df.merge(away_feats, on=['Date', 'AwayTeam'], how='left')

    return df.fillna(0)


def negative_log_likelihood(params, df, teams, rf_names):
    # Clip for stability
    params = np.clip(params, -10, 10)

    N = len(teams)
    idx = 0
    rho = params[idx]; idx += 1

    alphas = params[idx:idx+N]; idx += N
    betas  = params[idx:idx+N]; idx += N
    home_advs = params[idx:idx+N]; idx += N  # per-team home advantage
    rf_coeff = params[idx:]

    # Map team to index
    team_index = {team: i for i, team in enumerate(teams)}

    # Compute baseline Poisson rates
    lambda_base = np.exp([alphas[team_index[row['HomeTeam']]] + 
                           betas[team_index[row['AwayTeam']]] + 
                           home_advs[team_index[row['HomeTeam']]]
                           for _, row in df.iterrows()])
    mu_base = np.exp([alphas[team_index[row['AwayTeam']]] + 
                       betas[team_index[row['HomeTeam']]]
                       for _, row in df.iterrows()])

    # RF features effect
    X_rf = df[rf_names].values
    half = len(rf_coeff)//2
    rf_effects_home = X_rf.dot(rf_coeff[:half])
    rf_effects_away = X_rf.dot(rf_coeff[half:])

    lam_final = lambda_base * np.exp(rf_effects_home)
    mu_final  = mu_base * np.exp(rf_effects_away)

    # Time decay weights
    days = (pd.to_datetime(df['Date']) - pd.to_datetime(df['Date']).min()).dt.days
    weights = np.exp(-XI_DECAY_CONSTANT * days)

    # Dixon-Coles correction and Poisson log-likelihood
    log_lik = 0.0
    for k, row in df.iterrows():
        x, y = int(row['FTHG']), int(row['FTAG'])
        tc = rho_correction(x, y, lam_final[k], mu_final[k], rho)
        log_lik += weights[k] * (
            np.log(tc) + 
            poisson.logpmf(x, lam_final[k]) + 
            poisson.logpmf(y, mu_final[k])
        )

    return -log_lik


def train_model_for_league(league_name, csv_path, model_save_path):
    df = pd.read_csv(csv_path, sep=';')
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=TRAINING_YEARS)
    df = df[df['Date'] >= cutoff].sort_values('Date')

    df = create_xg_rolling_features_for_training(df, ROLLING_WINDOW_SIZE_TRAIN)

    teams = sorted(df['HomeTeam'].unique())
    N = len(teams)
    rf_features = ['home_avg_xGS', 'home_avg_xGC', 'away_avg_xGS', 'away_avg_xGC']

    # Initial params
    init = np.concatenate([
        [0.01],                 # rho
        np.zeros(N),            # alphas
        np.zeros(N),            # betas
        np.zeros(N),            # home_advs per team
        np.zeros(len(rf_features)) # rf_coeffs
    ])

    # Bounds setup
    lows = np.concatenate([
        [-0.99],                # rho
        [-5]*N,                 # alphas
        [-5]*N,                 # betas
        [-1]*N,                 # home_advs
        [-1]*len(rf_features)   # rf_coeffs
    ])
    highs = np.concatenate([
        [0.99],
        [5]*N,
        [5]*N,
        [1]*N,
        [1]*len(rf_features)
    ])
    bounds = Bounds(lows, highs)

    # Constraints: sum(alphas)=0, sum(home_advs)=0
    A = np.zeros((2, len(init)))
    A[0, 1:1+N] = 1      # alphas
    A[1, 1+2*N:1+3*N] = 1  # home_advs
    constraint = LinearConstraint(A, [0, 0], [0, 0])

    res = minimize(
        negative_log_likelihood, init,
        args=(df, teams, rf_features),
        method='SLSQP', bounds=bounds,
        constraints=[constraint], options={'maxiter': 1000}
    )

    if not res.success:
        raise RuntimeError(f"Optimization failed for {league_name}: {res.message}")

    # Extract learned params
    learned = res.x
    model = {
        'rho': learned[0],
        'alphas': dict(zip(teams, learned[1:1+N])),  
        'betas': dict(zip(teams, learned[1+N:1+2*N])),  
        'home_advs': dict(zip(teams, learned[1+2*N:1+3*N])),  
        'rf_coeffs': dict(zip(rf_features, learned[1+3*N:]))
    }
    joblib.dump(model, model_save_path)


if __name__ == "__main__":
    os.makedirs("models_dixon_coles_rf", exist_ok=True)
    leagues = {"Premier League": "data/combined_data_pl.csv",
               "Championship":   "data/combined_data_ch.csv"}
    for league, file in leagues.items():
        out = f"models_dixon_coles_rf/dc_rf_params_{league.replace(' ', '_')}.joblib"
        train_model_for_league(league, file, out)
