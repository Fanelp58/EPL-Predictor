# -*- coding: utf-8 -*-
"""Simulation engine for EPL & Championship Dixon-Coles + rolling xG models."""

from collections import deque
import copy
import os
import joblib
import numpy as np
import pandas as pd

_MAX_GOALS_DEFAULT = 8
_FACTORIALS = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800], dtype=np.float64)


def _fast_poisson_pmf(k: np.ndarray, lam: float) -> np.ndarray:
    """Fast vectorized Poisson PMF using precomputed factorials."""
    facts = _FACTORIALS[k] if k[-1] < len(_FACTORIALS) else np.array([np.math.factorial(int(i)) for i in k], dtype=np.float64)
    return np.exp(-lam) * (np.power(lam, k) / facts)

DEFAULT_HOME_ADVANTAGE = 0.15
DEFAULT_ATTACK = 0.0
DEFAULT_DEFENCE = 0.0
DEFAULT_XG_WINDOW = 5

INITIAL_PL_TEAMS_2024 = [
    "Arsenal",
    "Aston Villa",
    "Bournemouth",
    "Brentford",
    "Brighton",
    "Chelsea",
    "Crystal Palace",
    "Everton",
    "Fulham",
    "Ipswich Town",
    "Leicester City",
    "Liverpool",
    "Man United",
    "Manchester City",
    "Newcastle",
    "Nott'ham Forest",
    "Southampton",
    "Tottenham",
    "West Ham",
    "Wolves",
]

INITIAL_CH_TEAMS_2024 = [
    "Blackburn",
    "Bristol City",
    "Burnley",
    "Cardiff City",
    "Coventry",
    "Derby County",
    "Hull City",
    "Leeds United",
    "Luton",
    "Middlesbrough",
    "Millwall",
    "Norwich City",
    "Oxford",
    "Plymouth",
    "Portsmouth",
    "Preston",
    "QPR",
    "Sheffield United",
    "Sheffield Weds",
    "Stoke City",
    "Sunderland",
    "Swansea City",
    "Watford",
    "West Brom",
]


def load_model(league_name: str, model_dir: str):
    """Load the trained Dixon-Coles joblib artifact for a league."""
    slug = league_name.replace(" ", "_")
    preferred_filenames = [
        f"model_dc_rf_reg_{slug}.joblib",
        f"model_dc_rf_BIS_{slug}.joblib",
        f"model_dc_rf_{slug}.joblib",
    ]
    for fn in preferred_filenames:
        path = os.path.join(model_dir, fn)
        if os.path.exists(path):
            return joblib.load(path)
    return None


def seed_initial_xg_form(csv_path: str, window_size: int = DEFAULT_XG_WINDOW) -> dict:
    """Compute each team's most recent rolling (avg_xGS, avg_xGC) from a match CSV."""
    if not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path, delimiter=",")
    if df.empty or "xG_Home" not in df.columns or "xG_Away" not in df.columns:
        return {}
    try:
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    except ValueError:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")

    home_rows = df[["Date", "HomeTeam", "xG_Home", "xG_Away"]].rename(
        columns={"HomeTeam": "team", "xG_Home": "xGS", "xG_Away": "xGC"}
    )
    away_rows = df[["Date", "AwayTeam", "xG_Away", "xG_Home"]].rename(
        columns={"AwayTeam": "team", "xG_Away": "xGS", "xG_Home": "xGC"}
    )
    all_matches = pd.concat([home_rows, away_rows], ignore_index=True).sort_values("Date")

    xg_form = {}
    for team, group in all_matches.groupby("team"):
        recent = group.tail(window_size)
        xg_form[team] = (
            float(recent["xGS"].mean()),
            float(recent["xGC"].mean()),
        )
    return xg_form


def prepare_league_model(
    primary_model: dict,
    secondary_model: dict | None,
    teams: list[str],
    initial_xg_form: dict | None = None,
) -> dict:
    """Ensure every team in `teams` has parameters, borrowing from secondary_model if needed."""
    model = copy.deepcopy(primary_model)
    model.setdefault("alphas", {})
    model.setdefault("betas", {})
    model.setdefault("home_advantage", {})
    model.setdefault("xg_form", {})
    model["trained_teams"] = list(teams)

    sec = secondary_model or {}
    sec_alphas = sec.get("alphas", {})
    sec_betas = sec.get("betas", {})
    sec_ha = sec.get("home_advantage", {})

    for team in teams:
        if team not in model["alphas"]:
            model["alphas"][team] = sec_alphas.get(team, DEFAULT_ATTACK)
        if team not in model["betas"]:
            model["betas"][team] = sec_betas.get(team, DEFAULT_DEFENCE)
        if team not in model["home_advantage"]:
            model["home_advantage"][team] = sec_ha.get(team, DEFAULT_HOME_ADVANTAGE)
        if initial_xg_form and team in initial_xg_form and team not in model["xg_form"]:
            model["xg_form"][team] = initial_xg_form[team]
        elif team not in model["xg_form"]:
            model["xg_form"][team] = (0.0, 0.0)
    return model


def rho_correction_dc(x: int, y: int, lambda_val: float, mu_val: float, rho: float) -> float:
    """Dixon-Coles low-score dependence correction factor tau(x, y)."""
    if x == 0 and y == 0:
        return 1.0 - (lambda_val * mu_val * rho)
    if x == 0 and y == 1:
        return 1.0 + (lambda_val * rho)
    if x == 1 and y == 0:
        return 1.0 + (mu_val * rho)
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def get_match_params(
    model: dict,
    home_team: str,
    away_team: str,
    home_adv_override: float | None = None,
    xg_form: dict | None = None,
) -> tuple[float, float, float]:
    """Compute expected goals (lambda, mu) and rho for a fixture, including rolling xG."""
    alphas = model["alphas"]
    betas = model["betas"]
    home_advantages = model["home_advantage"]

    home_adv = (
        home_adv_override
        if home_adv_override is not None
        else home_advantages.get(home_team, DEFAULT_HOME_ADVANTAGE)
    )
    log_lambda = alphas.get(home_team, DEFAULT_ATTACK) + betas.get(away_team, DEFAULT_DEFENCE) + home_adv
    log_mu = alphas.get(away_team, DEFAULT_ATTACK) + betas.get(home_team, DEFAULT_DEFENCE)

    rf_coeffs = model.get("rf_coefficients")
    active_xg = xg_form if xg_form is not None else model.get("xg_form", {})
    if rf_coeffs is not None and len(rf_coeffs) == 2 and active_xg:
        h_xgs, h_xgc = active_xg.get(home_team, (0.0, 0.0))
        a_xgs, a_xgc = active_xg.get(away_team, (0.0, 0.0))
        log_lambda += float(rf_coeffs[0]) * h_xgs + float(rf_coeffs[1]) * h_xgc
        log_mu += float(rf_coeffs[0]) * a_xgs + float(rf_coeffs[1]) * a_xgc

    lambda_val = float(np.exp(np.clip(log_lambda, -5.0, 5.0)))
    mu_val = float(np.exp(np.clip(log_mu, -5.0, 5.0)))
    return lambda_val, mu_val, float(model.get("rho", 0.0))


def compute_score_matrix(
    model: dict,
    home_team: str,
    away_team: str,
    max_goals: int = _MAX_GOALS_DEFAULT,
    home_adv_override: float | None = None,
    xg_form: dict | None = None,
) -> tuple[np.ndarray, float, float]:
    """Return normalized (max_goals x max_goals) Dixon-Coles score probability matrix."""
    lambda_val, mu_val, rho = get_match_params(
        model, home_team, away_team, home_adv_override=home_adv_override, xg_form=xg_form
    )
    goals = np.arange(max_goals)
    home_pmf = _fast_poisson_pmf(goals, lambda_val)
    away_pmf = _fast_poisson_pmf(goals, mu_val)
    matrix = np.outer(home_pmf, away_pmf)

    for h in (0, 1):
        for a in (0, 1):
            tau = max(0.0, rho_correction_dc(h, a, lambda_val, mu_val, rho))
            matrix[h, a] *= tau

    total = matrix.sum()
    if total > 0:
        matrix /= total
    return matrix, lambda_val, mu_val


def simulate_match_score(
    model: dict,
    home_team: str,
    away_team: str,
    rng: np.random.Generator | None = None,
    max_goals: int = 8,
    home_adv_override: float | None = None,
    xg_form: dict | None = None,
) -> tuple[int, int, float, float]:
    """Sample a match score (h_goals, a_goals) from the full Dixon-Coles matrix."""
    rng = rng or np.random.default_rng()
    matrix, lambda_val, mu_val = compute_score_matrix(
        model,
        home_team,
        away_team,
        max_goals=max_goals,
        home_adv_override=home_adv_override,
        xg_form=xg_form,
    )
    flat_probs = matrix.ravel()
    idx = int(rng.choice(len(flat_probs), p=flat_probs))
    h_goals, a_goals = divmod(idx, max_goals)
    return int(h_goals), int(a_goals), lambda_val, mu_val


def predict_match_probabilities(
    model: dict,
    home_team: str,
    away_team: str,
    max_goals: int = 8,
    xg_form: dict | None = None,
) -> dict:
    """Compute W/D/L probabilities, expected goals, most likely score, and team strengths."""
    matrix, lambda_val, mu_val = compute_score_matrix(
        model, home_team, away_team, max_goals=max_goals, xg_form=xg_form
    )
    home_win_prob = float(np.tril(matrix, k=-1).sum())
    draw_prob = float(np.trace(matrix))
    away_win_prob = float(np.triu(matrix, k=1).sum())

    h_score, a_score = np.unravel_index(matrix.argmax(), matrix.shape)
    winner = home_team if h_score > a_score else "Match Nul" if h_score == a_score else away_team

    return {
        "home_win_prob": home_win_prob,
        "draw_prob": draw_prob,
        "away_win_prob": away_win_prob,
        "expected_goals_home": lambda_val,
        "expected_goals_away": mu_val,
        "most_likely_score": f"{h_score} - {a_score}",
        "most_likely_winner": winner,
        "score_matrix": matrix,
        "home_strength": {
            "alpha": float(model["alphas"].get(home_team, DEFAULT_ATTACK)),
            "beta": float(model["betas"].get(home_team, DEFAULT_DEFENCE)),
            "home_adv": float(model["home_advantage"].get(home_team, DEFAULT_HOME_ADVANTAGE)),
        },
        "away_strength": {
            "alpha": float(model["alphas"].get(away_team, DEFAULT_ATTACK)),
            "beta": float(model["betas"].get(away_team, DEFAULT_DEFENCE)),
        },
    }


def generate_round_robin_schedule(
    teams: list[str], rng: np.random.Generator | None = None
) -> pd.DataFrame:
    """Generate a balanced double round-robin schedule with explicit Matchday numbers."""
    team_list = sorted(set(teams))
    if rng is not None:
        rng.shuffle(team_list)
    if len(team_list) % 2 != 0:
        team_list.append("__BYE__")

    n = len(team_list)
    half = n // 2
    first_leg = []
    rotating = list(team_list)

    for day in range(1, n):
        day_matches = []
        for i in range(half):
            t1, t2 = rotating[i], rotating[n - 1 - i]
            if t1 == "__BYE__" or t2 == "__BYE__":
                continue
            home, away = (t1, t2) if (day + i) % 2 == 0 else (t2, t1)
            day_matches.append({"Matchday": day, "HomeTeam": home, "AwayTeam": away})
        first_leg.extend(day_matches)
        rotating = [rotating[0]] + [rotating[-1]] + rotating[1:-1]

    second_leg = [
        {"Matchday": m["Matchday"] + (n - 1), "HomeTeam": m["AwayTeam"], "AwayTeam": m["HomeTeam"]}
        for m in first_leg
    ]
    return pd.DataFrame(first_leg + second_leg)


def simulate_season(
    model: dict,
    schedule: pd.DataFrame,
    track_weekly_rankings: bool = False,
    rng: np.random.Generator | None = None,
    update_xg: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate a full season matchday-by-matchday with optional rolling xG updates."""
    rng = rng or np.random.default_rng()
    teams = sorted(pd.concat([schedule["HomeTeam"], schedule["AwayTeam"]]).unique())
    points = {t: 0 for t in teams}
    gd = {t: 0 for t in teams}
    gf = {t: 0 for t in teams}
    history = []

    window_size = int(model.get("rf_window_size", DEFAULT_XG_WINDOW))
    base_xg = model.get("xg_form", {})
    xg_windows = {}
    for t in teams:
        init_xgs, init_xgc = base_xg.get(t, (0.0, 0.0))
        xg_windows[t] = deque([(init_xgs, init_xgc)] * window_size, maxlen=window_size)

    has_matchday = "Matchday" in schedule.columns
    if has_matchday:
        grouped_days = schedule.groupby("Matchday", sort=True)
    else:
        shuffled = schedule.sample(frac=1, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
        matches_per_day = max(1, len(teams) // 2)
        shuffled["Matchday"] = (shuffled.index // matches_per_day) + 1
        grouped_days = shuffled.groupby("Matchday", sort=True)

    for journee, day_df in grouped_days:
        current_xg = (
            {
                t: (
                    float(np.mean([x[0] for x in xg_windows[t]])),
                    float(np.mean([x[1] for x in xg_windows[t]])),
                )
                for t in teams
            }
            if update_xg
            else base_xg
        )
        for row in day_df.itertuples(index=False):
            h, a = row.HomeTeam, row.AwayTeam
            h_g, a_g, lam, mu = simulate_match_score(model, h, a, rng=rng, xg_form=current_xg)
            gd[h] += h_g - a_g
            gd[a] += a_g - h_g
            gf[h] += h_g
            gf[a] += a_g
            if h_g > a_g:
                points[h] += 3
            elif h_g == a_g:
                points[h] += 1
                points[a] += 1
            else:
                points[a] += 3
            if update_xg:
                xg_windows[h].append((lam, mu))
                xg_windows[a].append((mu, lam))

        if track_weekly_rankings:
            df_day = (
                pd.DataFrame(
                    {
                        "Équipe": teams,
                        "Points": [points[t] for t in teams],
                        "Diff": [gd[t] for t in teams],
                        "BP": [gf[t] for t in teams],
                    }
                )
                .sort_values(["Points", "Diff", "BP"], ascending=False)
                .reset_index(drop=True)
            )
            df_day["Classement"] = df_day.index + 1
            df_day["Journée"] = int(journee)
            history.append(df_day)

    final = (
        pd.DataFrame(
            {
                "Équipe": teams,
                "Pts": [points[t] for t in teams],
                "GD": [gd[t] for t in teams],
            }
        )
        .sort_values(["Pts", "GD"], ascending=False)
        .reset_index(drop=True)
    )
    return final, pd.concat(history, ignore_index=True) if history else pd.DataFrame()


def _simulate_two_legged_tie(
    model: dict,
    higher_seed: str,
    lower_seed: str,
    rng: np.random.Generator,
) -> str:
    """Simulate a 2-legged playoff semi-final (higher seed hosts second leg)."""
    h1, a1, _, _ = simulate_match_score(model, lower_seed, higher_seed, rng=rng)
    h2, a2, _, _ = simulate_match_score(model, higher_seed, lower_seed, rng=rng)
    higher_agg = a1 + h2
    lower_agg = h1 + a2
    if higher_agg > lower_agg:
        return higher_seed
    if lower_agg > higher_agg:
        return lower_seed
    return higher_seed if rng.random() < 0.5 else lower_seed


def simulate_playoffs(
    model: dict,
    teams_in_order: list[str],
    rng: np.random.Generator | None = None,
) -> str:
    """Probabilistically simulate Championship playoffs (2-legged semis + neutral final)."""
    if len(teams_in_order) < 6:
        return "N/A"
    rng = rng or np.random.default_rng()
    t3, t4, t5, t6 = teams_in_order[2:6]
    sf1_winner = _simulate_two_legged_tie(model, t3, t6, rng)
    sf2_winner = _simulate_two_legged_tie(model, t4, t5, rng)
    fh, fa, _, _ = simulate_match_score(
        model, sf1_winner, sf2_winner, rng=rng, home_adv_override=0.0
    )
    if fh > fa:
        return sf1_winner
    if fa > fh:
        return sf2_winner
    return sf1_winner if rng.random() < 0.5 else sf2_winner


def get_next_season_teams(
    pl: pd.DataFrame,
    ch: pd.DataFrame,
    ch_model: dict,
    rng: np.random.Generator | None = None,
):
    """Determine promoted/relegated clubs and next season's league rosters."""
    relegated = pl.tail(3)["Équipe"].tolist()
    promoted_auto = ch.head(2)["Équipe"].tolist()
    playoff_winner = simulate_playoffs(ch_model, ch["Équipe"].tolist(), rng=rng)
    promoted = promoted_auto + [playoff_winner]
    new_pl = sorted((set(pl["Équipe"]) - set(relegated)) | set(promoted))
    new_ch = sorted((set(ch["Équipe"]) - set(promoted)) | set(relegated))
    return new_pl, new_ch, promoted, relegated, playoff_winner


def adjust_model_params(
    pl_model: dict,
    ch_model: dict,
    new_pl: list[str],
    new_ch: list[str],
    promoted: list[str],
    relegated: list[str],
) -> tuple[dict, dict]:
    """Adapt team ratings when clubs move between leagues, preserving rho and xG coefficients."""
    next_pl = {"alphas": {}, "betas": {}, "home_advantage": {}, "xg_form": {}}
    next_ch = {"alphas": {}, "betas": {}, "home_advantage": {}, "xg_form": {}}

    pl_alphas = list(pl_model["alphas"].values())
    pl_betas = list(pl_model["betas"].values())
    ch_alphas = list(ch_model["alphas"].values())
    ch_betas = list(ch_model["betas"].values())

    avg_alpha_b_pl = float(np.mean(sorted(pl_alphas)[:5]))
    avg_beta_b_pl = float(np.mean(sorted(pl_betas, reverse=True)[:5]))
    avg_alpha_t_ch = float(np.mean(sorted(ch_alphas, reverse=True)[:5]))
    avg_beta_t_ch = float(np.mean(sorted(ch_betas)[:5]))

    for team in new_pl:
        if team in promoted:
            next_pl["alphas"][team] = (ch_model["alphas"][team] + avg_alpha_b_pl) / 2.0
            next_pl["betas"][team] = (ch_model["betas"][team] + avg_beta_b_pl) / 2.0
            next_pl["home_advantage"][team] = ch_model["home_advantage"][team]
            next_pl["xg_form"][team] = ch_model.get("xg_form", {}).get(team, (0.0, 0.0))
        else:
            next_pl["alphas"][team] = pl_model["alphas"][team]
            next_pl["betas"][team] = pl_model["betas"][team]
            next_pl["home_advantage"][team] = pl_model["home_advantage"][team]
            next_pl["xg_form"][team] = pl_model.get("xg_form", {}).get(team, (0.0, 0.0))

    for team in new_ch:
        if team in relegated:
            next_ch["alphas"][team] = (pl_model["alphas"][team] + avg_alpha_t_ch) / 2.0
            next_ch["betas"][team] = (pl_model["betas"][team] + avg_beta_t_ch) / 2.0
            next_ch["home_advantage"][team] = pl_model["home_advantage"][team]
            next_ch["xg_form"][team] = pl_model.get("xg_form", {}).get(team, (0.0, 0.0))
        else:
            next_ch["alphas"][team] = ch_model["alphas"][team]
            next_ch["betas"][team] = ch_model["betas"][team]
            next_ch["home_advantage"][team] = ch_model["home_advantage"][team]
            next_ch["xg_form"][team] = ch_model.get("xg_form", {}).get(team, (0.0, 0.0))

    out_pl = {
        "rho": pl_model.get("rho", 0.0),
        "rf_coefficients": pl_model.get("rf_coefficients"),
        "rf_window_size": pl_model.get("rf_window_size", DEFAULT_XG_WINDOW),
        "trained_teams": new_pl,
        **next_pl,
    }
    out_ch = {
        "rho": ch_model.get("rho", 0.0),
        "rf_coefficients": ch_model.get("rf_coefficients"),
        "rf_window_size": ch_model.get("rf_window_size", DEFAULT_XG_WINDOW),
        "trained_teams": new_ch,
        **next_ch,
    }
    return out_pl, out_ch


def run_monte_carlo_simulation(
    model: dict,
    teams: list[str],
    num_simulations: int = 200,
    seed: int | None = None,
    progress_callback=None,
) -> pd.DataFrame:
    """Run Monte Carlo season simulations and return Title/Top-4/Playoff/Promotion/Relegation probs."""
    rng = np.random.default_rng(seed)
    team_list = sorted(set(teams))
    is_ch = len(team_list) > 20
    outcomes = {
        t: {
            "title": 0,
            "top4": 0,
            "auto_promo": 0,
            "playoffs": 0,
            "promoted": 0,
            "relegated": 0,
            "points_sum": 0,
        }
        for t in team_list
    }

    for i in range(num_simulations):
        schedule = generate_round_robin_schedule(team_list, rng=rng)
        table, _ = simulate_season(model, schedule, track_weekly_rankings=False, rng=rng)
        ordered = table["Équipe"].tolist()
        for row in table.itertuples(index=False):
            outcomes[row.Équipe]["points_sum"] += row.Pts

        if ordered:
            outcomes[ordered[0]]["title"] += 1

        if is_ch:
            for t in ordered[:2]:
                outcomes[t]["auto_promo"] += 1
            for t in ordered[2:6]:
                outcomes[t]["playoffs"] += 1
            po_winner = simulate_playoffs(model, ordered, rng=rng)
            for t in ordered[:2] + [po_winner]:
                if t in outcomes:
                    outcomes[t]["promoted"] += 1
            for t in ordered[-3:]:
                outcomes[t]["relegated"] += 1
        else:
            for t in ordered[:4]:
                outcomes[t]["top4"] += 1
            for t in ordered[-3:]:
                outcomes[t]["relegated"] += 1

        if progress_callback is not None and (i + 1) % max(1, num_simulations // 20) == 0:
            progress_callback((i + 1) / num_simulations)

    df = pd.DataFrame.from_dict(outcomes, orient="index")
    df["Titre"] = df["title"] / num_simulations
    df["Top 4"] = df["top4"] / num_simulations
    df["Promotion directe"] = df["auto_promo"] / num_simulations
    df["Barrages"] = df["playoffs"] / num_simulations
    df["Promotion"] = df["promoted"] / num_simulations
    df["Relégation"] = df["relegated"] / num_simulations
    df["Pts moyens"] = df["points_sum"] / num_simulations
    return df[
        ["Titre", "Top 4", "Promotion directe", "Barrages", "Promotion", "Relégation", "Pts moyens"]
    ]


def simulate_multi_season(
    pl_base: dict,
    ch_base: dict,
    start_year: int = 2024,
    end_year: int = 2030,
    pl_xg: dict | None = None,
    ch_xg: dict | None = None,
    seed: int | None = None,
) -> dict:
    """Simulate consecutive seasons from `start_year` to `end_year - 1` with promotion/relegation."""
    rng = np.random.default_rng(seed)
    pl_model = prepare_league_model(pl_base, ch_base, INITIAL_PL_TEAMS_2024, initial_xg_form=pl_xg)
    ch_model = prepare_league_model(ch_base, pl_base, INITIAL_CH_TEAMS_2024, initial_xg_form=ch_xg)

    results = {}
    for year in range(start_year, end_year):
        season = f"{year}-{year + 1}"
        pl_teams = list(pl_model["trained_teams"])
        ch_teams = list(ch_model["trained_teams"])

        pl_sched = generate_round_robin_schedule(pl_teams, rng=rng)
        ch_sched = generate_round_robin_schedule(ch_teams, rng=rng)

        pl_table, weekly_pl = simulate_season(
            pl_model, pl_sched, track_weekly_rankings=True, rng=rng
        )
        ch_table, weekly_ch = simulate_season(
            ch_model, ch_sched, track_weekly_rankings=True, rng=rng
        )

        new_pl, new_ch, promoted, relegated, playoff_winner = get_next_season_teams(
            pl_table, ch_table, ch_model, rng=rng
        )
        results[season] = {
            "pl_table": pl_table,
            "ch_table": ch_table,
            "weekly_pl": weekly_pl,
            "weekly_ch": weekly_ch,
            "pl_teams": pl_teams,
            "ch_teams": ch_teams,
            "pl_model": copy.deepcopy(pl_model),
            "ch_model": copy.deepcopy(ch_model),
            "promoted": promoted,
            "relegated": relegated,
            "playoff_winner": playoff_winner,
        }
        pl_model, ch_model = adjust_model_params(
            pl_model, ch_model, new_pl, new_ch, promoted, relegated
        )
    return results
